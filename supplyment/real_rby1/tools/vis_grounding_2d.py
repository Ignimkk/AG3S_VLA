"""V1 (CPU, 2026-11-23): target among similar objects, in the image. Per request: head image (policy input, 224 px) | VLA attention of
the target noun ('cup', layer 10 head 7, 16x16 tokens) over it | AG3S surface segmentation on the same view (code image: target
surface / other static surfaces / none) | left wrist image with its attention. Server record of the real RB-Y1 run, 2026-11-21.
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I vis_grounding_2d.py seq [seq ...]"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vis_common as V   # noqa: E402
V.style(plt)


def up(a, n=640):
    return np.asarray(Image.fromarray(np.asarray(a, np.float32)).resize((n, n), Image.BICUBIC))


for s_ in sys.argv[1:]:
    seq = int(s_); z, s = V.rec(seq); rq = V.request(seq)
    br = lambda a: np.clip(a.astype(np.float32) * 1.35 + 8, 0, 255).astype(np.uint8)       # display brightness only
    H = br(np.asarray(Image.fromarray(V.img(rq)).resize((640, 640), Image.BICUBIC))); W = br(np.asarray(Image.fromarray(V.img(rq, "cam_left_wrist")).resize((640, 640), Image.BICUBIC)))
    ah = up(z["attention_head"].astype(np.float32)); aw = up(z["attention_left_wrist"].astype(np.float32))
    codes = z["attention_surface_codes_head"] if "attention_surface_codes_head" in z.files else np.zeros((640, 640), np.uint8)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
    ax[0].imshow(H)
    ax[1].imshow(H); ax[1].imshow(ah, cmap="magma", alpha=0.6, vmin=0, vmax=np.percentile(ah, 99.7))
    ov = np.zeros((640, 640, 4)); ov[codes == 2] = (0.6, 0.6, 0.57, 0.45); ov[codes == 1] = (0.106, 0.686, 0.478, 0.9)
    ax[2].imshow(H); ax[2].imshow(ov)
    ax[3].imshow(W); ax[3].imshow(aw, cmap="magma", alpha=0.6, vmin=0, vmax=np.percentile(aw, 99.7))
    for a in ax:
        a.axis("off"); a.set_ylim(560, 80)      # drop the letterbox bars
    g = s.get("grasp") or {}
    fig.tight_layout(); out = os.path.join(V.FIG, f"v1_grounding_2d_{seq}.png"); fig.savefig(out, dpi=140); plt.close(fig); print(out)
