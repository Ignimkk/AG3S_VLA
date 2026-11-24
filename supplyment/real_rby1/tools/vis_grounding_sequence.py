"""V5 (CPU, 2026-11-23): the target through the approach -- for consecutive requests of one real trial, head image with the VLA attention
to 'cup', the left wrist image with its attention.
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I vis_grounding_sequence.py first_seq last_seq"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vis_common as V   # noqa: E402
V.style(plt)
a0, a1 = int(sys.argv[1]), int(sys.argv[2]); seqs = list(range(a0, a1 + 1))
br = lambda a: np.clip(a.astype(np.float32) * 1.35 + 8, 0, 255).astype(np.uint8)
up = lambda a: np.asarray(Image.fromarray(np.asarray(a, np.float32)).resize((640, 640), Image.BICUBIC))
fig, ax = plt.subplots(2, len(seqs), figsize=(2.9 * len(seqs), 5.0))
for j, seq in enumerate(seqs):
    z, s = V.rec(seq); rq = V.request(seq)
    H = br(np.asarray(Image.fromarray(V.img(rq)).resize((640, 640), Image.BICUBIC))); W = br(np.asarray(Image.fromarray(V.img(rq, "cam_left_wrist")).resize((640, 640), Image.BICUBIC)))
    ah = up(z["attention_head"].astype(np.float32)); aw = up(z["attention_left_wrist"].astype(np.float32))
    ax[0, j].imshow(H); ax[0, j].imshow(ah, cmap="magma", alpha=0.6, vmin=0, vmax=np.percentile(ah, 99.7)); ax[0, j].set_ylim(560, 80)
    ax[1, j].imshow(W); ax[1, j].imshow(aw, cmap="magma", alpha=0.6, vmin=0, vmax=np.percentile(aw, 99.7)); ax[1, j].set_ylim(560, 80)
    for i in range(2):
        ax[i, j].axis("off")
fig.tight_layout(); out = os.path.join(V.FIG, f"v5_grounding_sequence_{a0}_{a1}.png"); fig.savefig(out, dpi=130); plt.close(fig); print(out)
