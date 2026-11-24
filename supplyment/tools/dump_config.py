#!/usr/bin/env python3
"""L6: dump the fixed parameters of evaluated runs into supp_handoff/config/ (anonymised).

For each batch (a set of runs that share one served configuration) this writes
  <name>.json : {"batch", "runs", "server_flags", "client_flags_example", "resolved"}
and checks that every run of the batch was served with the same flags (run directory, port and
constraint-record paths excluded). Internal paths, host names, pids and ports are removed.

usage: python3 supplyment/tools/dump_config.py
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

STORAGE = "/mnt/dev/AG3S_VLA-storage"
REPO = "/mnt/dev/AG3S_VLA"
BENCH = f"{STORAGE}/results/benchmark"
OUT = f"{REPO}/supplyment/supp_handoff/config"

# batch name -> (run-id glob inside results/benchmark, description)
BATCHES = {
    "libero_panda_ag3s": ("*_tab1sdm-ag3s-*", "AG3S on SafeLIBERO (Level I/II) and obstacle-free LIBERO, Panda"),
    "libero_safety_ag3s": ("*_tab2sdm-ag3s-*", "AG3S on LIBERO-Safety, Panda"),
}

DROP_FLAGS = {"--port", "--record-constraints", "--run-dir", "--host"}
PATH_SUBS = [
    (re.compile(re.escape(BENCH) + r"/[^/\s\"']+"), "<run_dir>"),
    (re.compile(re.escape(STORAGE)), "<storage>"),
    (re.compile(re.escape(REPO) + r"(-[A-Za-z0-9]+)?"), "<repo>"),
    (re.compile(r"/(home|root|mnt|tmp)/[^\s\"']*"), "<path>"),
]


def scrub(text: str) -> str:
    for pat, rep in PATH_SUBS:
        text = pat.sub(rep, text)
    return text

def neutral_run_id(rid: str) -> str:
    """Run id without the server tag (anonymity): tab1sdm- -> tab1-, tab2sdm- -> tab2-, latsdm- -> lat-."""
    return re.sub(r"\b(tab[12]|lat)sdm-", r"\1-", rid)



def scrub_obj(obj):
    if isinstance(obj, str):
        return scrub(obj)
    if isinstance(obj, list):
        return [scrub_obj(v) for v in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items() if k not in ("port", "pid", "record_constraints")}
    return obj


def flags(argv: list) -> list[str]:
    """argv -> ["--flag value ...", ...] in served order (later flags override earlier ones)."""
    out, cur = [], None
    for tok in argv:
        tok = str(tok)
        if tok.startswith("--"):
            if cur is not None:
                out.append(cur)
            cur = tok
        elif cur is not None:
            cur = f"{cur} {tok}"
    if cur is not None:
        out.append(cur)
    return [scrub(f) for f in out if f.split()[0] not in DROP_FLAGS]


def effective(flag_list: list[str]) -> dict:
    """Last occurrence wins (argparse semantics for store actions)."""
    eff = {}
    for f in flag_list:
        name, _, value = f.partition(" ")
        eff[name] = value if value else True
    return eff


def run_short(path: str) -> str:
    base = os.path.basename(path)
    m = re.match(r"(\d{8}T\d{6})_[0-9a-f]+_(.+?)(-vla_v11ab|-pi05_libero_safety|$)", base)
    return neutral_run_id(f"{m.group(2)} ({m.group(1)})" if m else base)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    rc = 0
    for name, (pattern, desc) in BATCHES.items():
        runs = sorted(p for p in glob.glob(f"{BENCH}/{pattern}") if not os.path.exists(f"{p}/INTERRUPTED.txt"))
        if not runs:
            print(f"{name}: no runs match {pattern}")
            rc = 1
            continue
        server_sets, client_ex, resolved, versions, commits = {}, None, None, set(), set()
        for run in runs:
            man = json.load(open(f"{run}/run_manifest.json"))
            commits.add(man.get("commit", "")[:8])
            for ex in man["executions"]:
                st = ex.get("settings", {})
                if st.get("role") == "server":
                    server_sets.setdefault(json.dumps(flags(st["argv"])), []).append(run_short(run))
                elif st.get("role") == "client" and client_ex is None:
                    client_ex = flags(st["argv"])
            cfg_path = f"{run}/logs/panda_server_config.json"
            if os.path.exists(cfg_path):
                cfg = json.load(open(cfg_path))
                versions.add(cfg.get("final_config", {}).get("version", ""))
                if resolved is None:
                    resolved = scrub_obj(cfg)
        if len(server_sets) != 1:
            print(f"{name}: {len(server_sets)} distinct server flag sets across {len(runs)} runs")
            keys = list(server_sets)
            base = set(json.loads(keys[0]))
            for k in keys[1:]:
                other = set(json.loads(k))
                print("   differs:", sorted(base ^ other), "runs:", server_sets[k][:3])
        server_flags = json.loads(max(server_sets, key=lambda k: len(server_sets[k])))
        doc = {
            "batch": name,
            "description": desc,
            "n_runs": len(runs),
            "runs": [run_short(r) for r in runs],
            "code_commits": sorted(commits),
            "ag3s_version": sorted(versions),
            "distinct_server_flag_sets": len(server_sets),
            "server_flags_in_served_order": server_flags,
            "server_flags_effective": effective(server_flags),
            "client_flags_example": client_ex,
            "resolved_server_config": resolved,
        }
        with open(f"{OUT}/{name}.json", "w") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False)
        print(f"{name}: {len(runs)} runs, flag sets {len(server_sets)}, versions {len(versions)}, "
              f"commits {sorted(commits)} -> config/{name}.json")
    return rc


if __name__ == "__main__":
    sys.exit(main())
