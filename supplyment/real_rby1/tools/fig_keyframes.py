"""Keyframes (CPU, 2026-11-23): head camera of one pi0.5-alone trial (carried cup hits the bottle, operator note) and one AG3S-VLA
trial (lifts over the bottle, operator note) on the same layout, 2026-11-21. Frames = the camera at chosen requests.
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I fig_keyframes.py"""
import os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); RO = "/mnt/dev/AG3S_VLA-rby1real/rollout"
ROWS = [("pi0.5 alone (trial 071602): carried cup hits the bottle", "basket_left_full_off_e13/20261121_071602", [3, 7, 8, 14]),
        ("AG3S-VLA (trial 072751): lifts the cup over the bottle", "basket_left_full_on_fix_e8/20261121_072751", [7, 14, 16, 26])]
from PIL import ImageDraw, ImageFont
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20); f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
W, H, G = 420, 289, 8
M = Image.new("RGB", (4 * W + 3 * G, 2 * H + G), (252, 252, 251)); d = ImageDraw.Draw(M)
for i, (title, dd, ks) in enumerate(ROWS):
    y0 = i * (H + G)
    for j, k in enumerate(ks):
        im = Image.open(f"{RO}/{dd}/frames_full/{k:04d}_cam_high.jpg").crop((0, 70, 480, 400)).resize((W, H))
        M.paste(im, (j * (W + G), y0))
M.save(os.path.join(HERE, "..", "figures", "fig_real_keyframes_pi05_vs_ag3s.png"))
