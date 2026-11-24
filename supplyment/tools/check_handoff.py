#!/usr/bin/env python3
"""Checks before handing supp_handoff/ to the paper side, and the links of the plan table.

1. anonymity: no internal path, host, user, run id, IP, repository address in any text file or file name of
   supp_handoff/ (binary files: strings scan); videos: no audio stream, no format tags beyond the mp4 brand / handler.
2. size: videos <= 150 MB, total <= 200 MB.
3. plan table: every relative link in SUPP_PLAN_KO.md and work/*.md resolves to an existing file or folder.

usage: python3 supplyment/tools/check_handoff.py
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys

ROOT = "/mnt/dev/AG3S_VLA/supplyment"
HO = f"{ROOT}/supp_handoff"
PATTERNS = [r"/mnt/", r"/home/", r"/root/", r"/tmp/", r"AG3S_VLA", r"tab[12]sdm", r"latsdm", r"sdm-", r"rby1real",
            r"192\.168\.", r"github\.com", r"gitlab", r"kmingi", r"@gmail", re.escape(socket.gethostname())]
RX = re.compile("|".join(PATTERNS))
TEXT = {".md", ".csv", ".json", ".txt", ".yaml", ".yml"}


def strings(path: str) -> str:
    return subprocess.run(["strings", "-n", "6", path], capture_output=True, text=True).stdout


def main() -> int:
    bad = []
    vid_bytes = total = 0
    for d, _, files in os.walk(HO):
        for f in files:
            p = os.path.join(d, f)
            total += os.path.getsize(p)
            if RX.search(f) or not f.isascii():
                bad.append(f"file name: {os.path.relpath(p, HO)}")
            ext = os.path.splitext(f)[1].lower()
            body = open(p, errors="ignore").read() if ext in TEXT else strings(p)
            for m in RX.finditer(body):
                bad.append(f"{os.path.relpath(p, HO)}: ...{body[max(0, m.start() - 30):m.end() + 30]!r}")
                break
            if ext == ".mp4":
                vid_bytes += os.path.getsize(p)
                info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", p],
                                                 capture_output=True, text=True).stdout)
                if any(s["codec_type"] == "audio" for s in info["streams"]):
                    bad.append(f"{f}: audio stream")
                tags = set((info["format"].get("tags") or {}).keys()) - {"major_brand", "minor_version", "compatible_brands"}
                if tags:
                    bad.append(f"{f}: format tags {sorted(tags)}")
    links_bad = []
    for md in [f"{ROOT}/SUPP_PLAN_KO.md"] + [os.path.join(f"{ROOT}/work", x) for x in os.listdir(f"{ROOT}/work") if x.endswith(".md")]:
        for target in re.findall(r"\]\(([^)#\s]+)\)", open(md).read()):
            if target.startswith("http"):
                continue
            if not os.path.exists(os.path.normpath(os.path.join(os.path.dirname(md), target))):
                links_bad.append(f"{os.path.relpath(md, ROOT)} -> {target}")
    print(f"handoff total {total / 1e6:.1f} MB, videos {vid_bytes / 1e6:.1f} MB")
    print(f"anonymity findings: {len(bad)}")
    for b in bad:
        print("  ", b)
    print(f"broken links: {len(links_bad)}")
    for b in links_bad:
        print("  ", b)
    ok = not bad and not links_bad and vid_bytes <= 150e6 and total <= 200e6
    print("OK" if ok else "NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
