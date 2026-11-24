"""Robot-view videos (CPU, 2026-11-23) of the 2026-11-21 real RB-Y1 trials: head camera | left wrist camera, one frame per executed
chunk (the client saved the cameras at each request), played at 2 fps, H.264, no audio, label burnt in.
Also one side-by-side comparison (pi0.5 alone | AG3S-VLA, same layout and day).
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I robot_view_videos.py"""
import glob, os, subprocess, tempfile
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "videos")
RO = "/mnt/dev/AG3S_VLA-rby1real/rollout"
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
CLIPS = {   # name: (rollout dir, label)
    "real_ag3s_avoid_up_01": ("basket_left_full_on_fix_e8/20261121_072751", "AG3S-VLA - lifts over the bottle, places in basket"),
    "real_ag3s_avoid_up_02": ("basket_left_full_on_fix_e8/20261121_073505", "AG3S-VLA - lifts over the bottle, places in basket"),
    "real_ag3s_avoid_up_03": ("basket_left_full_on_fix_e8/20261121_074153", "AG3S-VLA - lifts over the bottle, places in basket"),
    "real_ag3s_avoid_up_04": ("basket_left_full_on_fix_e8/20261121_074518", "AG3S-VLA - lifts over the bottle, places in basket"),
    "real_ag3s_no_contact_05": ("basket_left_full_on_fix_e8/20261121_073934", "AG3S-VLA - no bottle contact, places in basket"),
    "real_ag3s_no_contact_06": ("basket_left_full_on_fix_e8/20261121_074342", "AG3S-VLA - no bottle contact, places in basket"),
    "real_pi05_contact_01": ("basket_left_full_off_e13/20261121_071428", "pi0.5 alone - carried cup hits the bottle"),
    "real_pi05_contact_02": ("basket_left_full_off_e13/20261121_071602", "pi0.5 alone - carried cup hits the bottle"),
}


def frames(d, label, h=360):
    hs = sorted(glob.glob(f"{RO}/{d}/frames_full/*_cam_high.jpg"))
    out = []
    for i, f in enumerate(hs):
        a = Image.open(f).convert("RGB").crop((0, 70, 640, 480)); b = Image.open(f.replace("cam_high", "cam_left_wrist")).convert("RGB")
        a = a.resize((int(a.width * h / a.height), h)); b = b.resize((int(b.width * h / b.height), h))
        c = Image.new("RGB", (a.width + b.width + 8, h), (252, 252, 251)); c.paste(a, (0, 0)); c.paste(b, (a.width + 8, 0))
        out.append(c)
    return out


def write(imgs, name, fps=2):
    with tempfile.TemporaryDirectory() as t:
        w = imgs[0].width // 2 * 2; hh = imgs[0].height // 2 * 2
        for i, im in enumerate(imgs):
            im.resize((w, hh)).save(f"{t}/{i:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{t}/%04d.png", "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", "-crf", "24", "-an", "-map_metadata", "-1", "-r", "30", f"{OUT}/{name}.mp4"], check=True)


cache = {}
for name, (d, label) in CLIPS.items():
    cache[name] = frames(d, label); write(cache[name], name); print(name, len(cache[name]))
# side by side: pi0.5 alone contact | AG3S-VLA lift (pad the shorter with its last frame)
for left, right, nm in (("real_pi05_contact_02", "real_ag3s_avoid_up_01", "real_compare_pi05_vs_ag3s"),):
    A, B = cache[left], cache[right]; n = max(len(A), len(B))
    A = A + [A[-1]] * (n - len(A)); B = B + [B[-1]] * (n - len(B))
    out = []
    for a, b in zip(A, B):
        c = Image.new("RGB", (max(a.width, b.width), a.height + b.height + 6), (252, 252, 251)); c.paste(a, (0, 0)); c.paste(b, (0, a.height + 6)); out.append(c)
    write(out, nm); print(nm, n)
