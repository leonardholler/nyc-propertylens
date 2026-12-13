"""Pipeline diagram for the report."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
FIG = Path(__file__).resolve().parents[1] / "figures"
INK, INK2, BLUE, PALE, NAVY = "#13233A", "#4A5568", "#2F7BE0", "#E3EDFB", "#13233A"
fig, ax = plt.subplots(figsize=(6.9, 2.35)); ax.set_xlim(0, 118); ax.set_ylim(0, 36); ax.axis("off")
def box(x, y, w, h, title, body, fc="#FBFBF8", ec="#C9D1DC", tc=INK, bc=INK2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=1))
    ax.text(x + 1.2, y + h - 2.2, title, fontsize=7.2, fontweight="bold", color=tc, va="top", family="DejaVu Sans")
    ax.text(x + 1.2, y + h - 5.6, body, fontsize=6.1, color=bc, va="top", family="DejaVu Sans", linespacing=1.25)
def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#7A8597", lw=1, shrinkA=0, shrinkB=0))
box(0, 24.5, 24, 11, "DOF recorded sales", "24,616 condo deeds\n(price, date, unit lot)")
box(0, 12.25, 24, 11, "DOF assessment roll", "unit sq ft, apartment,\nbuilding height, units")
box(0, 0, 24, 11, "NYS orthoimagery", "12-inch, 2022-2025\n80 m + 256 m views", ec=BLUE)
box(31, 12.25, 22, 23.25, "Join + exclusions", "17,014 sales\n3,616 buildings\n2,184 tax blocks\n\nsplit 70/15/15\nby tax block")
box(31, 0, 22, 11, "Frozen encoder", "CLIP ViT-B/32 or\nResNet-18, 4 rotations", ec=BLUE)
box(60, 19.5, 29, 16, "Structured model", "gradient-boosted trees\non layout + location\n(ridge and fusion net\ncompared)")
box(60, 0, 29, 16, "Photo pathway", "PCA on training buildings,\nthen tree features,\nresidual head or\nfusion net", ec=BLUE)
box(95, 9.5, 23, 17, "Estimate", "log sale price,\nscored on unseen\nblocks: test, 5-fold\nCV, later sales", fc=PALE, ec=PALE, tc="#1757AC")
arrow(24.4, 30, 30.6, 27); arrow(24.4, 17.7, 30.6, 20); arrow(24.4, 5.5, 30.6, 5.5)
arrow(53.4, 27.5, 59.6, 27.5); arrow(53.4, 5.5, 59.6, 7.5); arrow(89.4, 27.5, 94.6, 21); arrow(89.4, 8, 94.6, 14)
fig.savefig(FIG / "pipeline.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(FIG / "pipeline.png", dpi=200, bbox_inches="tight")
