#!/usr/bin/env python3
"""Regenerate the two v4.3-affected card visuals from registry numbers.

- assets/math_slice.png : L3 math composition (all-ODC-BY ladder, 2026-12-27)
- assets/banner.png     : hero banner (version + source count updated)

Style matches the original v4.2 visuals (charts-skill compliant: no overlap,
low-saturation colorblind-safe palette, direct labels, constrained_layout).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

ASSETS = Path(__file__).resolve().parent.parent / "assets"

for fp in ["/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf"]:
    try:
        fm.fontManager.addfont(fp)
    except Exception:
        pass
plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------- math slice
# (label, exposure B, pool note, color)
SEGMENTS = [
    ("InfiWebMath-4plus (8.5B x 1.2)", 10.2, "#EE3377"),
    ("FineMath-4plus (9.6B x 1.2)", 11.5, "#EE7733"),
    ("InfiWebMath-3plus band (12.0B x 1.0)", 12.0, "#CC3311"),
    ("OpenWebMath (14.7B x 1.0)", 14.7, "#33BBEE"),
    ("FineMath-3plus score==3 band (24.4B x 1.0)", 24.4, "#009988"),
    ("MegaMath megamath-web (IFM/MegaMath, 279B pool)", 227.2, "#0077BB"),
]
total = sum(v for _, v, _ in SEGMENTS)
assert abs(total - 300.0) < 0.05, total

fig, ax = plt.subplots(figsize=(14, 9), constrained_layout=True, dpi=200)
left = 0.0
BAR_Y, BAR_H = 0.52, 0.16
for label, val, color in SEGMENTS:
    ax.barh(BAR_Y, val, left=left, height=BAR_H, color=color,
            edgecolor="white", linewidth=2, label=label)
    if val >= 20:
        ax.text(left + val / 2, BAR_Y, f"{val:g}", ha="center", va="center",
                fontsize=17, fontweight="bold", color="white")
    else:
        ax.text(left + val / 2, BAR_Y + BAR_H / 2 + 0.06, f"{val:g}",
                ha="center", va="bottom", fontsize=13, color="#374151")
    left += val
ax.set_xlim(0, 300)
ax.set_ylim(0.30, 0.85)
ax.set_yticks([])
ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
ax.tick_params(axis="x", labelsize=13, colors="#374151", length=0)
for spine in ("top", "right", "left"):
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#D1D5DB")
ax.set_xlabel("B tokens (exposure) — total exactly 300B at L3", fontsize=14, color="#374151")
ax.set_title("Math slice = the license-clean all-ODC-BY ladder (10% share, all levels)",
             fontsize=23, fontweight="bold", color="#111827", loc="left", pad=22)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2,
          frameon=False, fontsize=12.5, handlelength=1.4, handleheight=1.1)
fig.savefig(ASSETS / "math_slice.png", facecolor="white")
plt.close(fig)
print("math_slice.png regenerated (300.0B exact)")

# ---------------------------------------------------------------- banner
from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 631
img = Image.new("RGB", (W, H), (243, 246, 250))
d = ImageDraw.Draw(img)
CX0, CY0, CX1, CY1 = 40, 40, W - 40, H - 40
d.rounded_rectangle([CX0, CY0, CX1, CY1], radius=28, fill=(15, 23, 42))

FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
f_badge = ImageFont.truetype(FB, 14)
f_title = ImageFont.truetype(FB, 62)
f_sub = ImageFont.truetype(FR, 23)
f_card_h = ImageFont.truetype(FB, 25)
f_card_c = ImageFont.truetype(FR, 14)
f_foot_b = ImageFont.truetype(FB, 15)
f_foot = ImageFont.truetype(FR, 15)

def text_w(draw, s, font):
    return draw.textlength(s, font=font)

# badge pill
badge = "OPEN PRETRAINING DATASET · V4.3 · POINTER INDEX"
bw = text_w(d, badge, f_badge)
bx, by = 100, 100
d.rounded_rectangle([bx, by, bx + bw + 36, by + 30], radius=15, fill=(23, 42, 74))
d.text((bx + 18, by + 8), badge, font=f_badge, fill=(110, 168, 254))

# title (two-color, auto-fit to card width)
t1 = "PointerMix. Three tokens of advice: "
t2 = "train on it."
tx, ty = 100, 148
max_w = W - 200
size = 62
while size > 30:
    f_try = ImageFont.truetype(FB, size)
    if text_w(d, t1, f_try) + text_w(d, t2, f_try) <= max_w:
        break
    size -= 2
f_title = ImageFont.truetype(FB, size)
d.text((tx, ty), t1, font=f_title, fill=(241, 245, 249))
d.text((tx + text_w(d, t1, f_title), ty), t2, font=f_title, fill=(76, 141, 255))

# subtitle (3 lines)
sub_lines = [
    "A 3T-token pretraining mixture composed from the best open corpora of 2025-2026 — shipped as a 2.5 GB",
    "machine-readable pointer index you rehydrate at any scale. Deterministic, license-clean, deduplicated,",
    "decontaminated, and rebuilt for free on GitHub Actions.",
]
sy = 252
for line in sub_lines:
    d.text((100, sy), line, font=f_sub, fill=(148, 163, 184))
    sy += 34

# stat cards
cards = [
    ("L1 → L3", ["500B / 1.5T / 3T nested views", "one keep-set, bitwise nesting"]),
    ("6 slices · 14 sources", ["FineWeb-Edu · FinePDFs · Stack v3 · DCLM", "MegaMath · FineMath · OWM"]),
    ("2.5 GB", ["bitmaps + weights + scores", "instead of ~30 TB of parquet"]),
    ("$0 · 6-8 h", ["one-click GitHub Actions rebuild", "metadata-only — text is never read"]),
]
cw, ch, gap, cx, cy = 330, 96, 17, 100, 368
for head, caps in cards:
    d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=14, fill=(20, 32, 55),
                        outline=(38, 52, 77), width=1)
    d.text((cx + 22, cy + 14), head, font=f_card_h, fill=(241, 245, 249))
    yy = cy + 52
    for cap in caps:
        d.text((cx + 22, yy), cap, font=f_card_c, fill=(140, 163, 191))
        yy += 20
    cx += cw + gap

# footer mixture line
fy = CY1 - 62
d.text((100, fy), "Mixture:", font=f_foot_b, fill=(213, 222, 234))
rest = "  Web-quality 25% · PDFs 20% · Code 20% · Web-diversity 20% · Math 10% · Synthetic reasoning 5%  —  identical shares at every level"
d.text((100 + text_w(d, "Mixture:", f_foot_b), fy), rest, font=f_foot, fill=(140, 163, 191))
# thin divider
d.line([(100, fy - 26), (W - 100, fy - 26)], fill=(30, 41, 59), width=1)

img.save(ASSETS / "banner.png")
print("banner.png regenerated (v4.3 · 14 sources)")
