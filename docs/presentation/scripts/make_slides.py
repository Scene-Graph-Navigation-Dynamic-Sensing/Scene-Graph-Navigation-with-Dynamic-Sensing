"""The four relation slides (7. Object Relations) of the group deck, one PDF page
each, in the deck's style; imported into Canva with `canva api design-imports`.
Reads the figures from A (the HDD copy of this folder); --only16 writes the
"Are They Right?" slide alone. Run on the server: python make_slides.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyBboxPatch
import matplotlib.image as mpimg

A = "/mnt/ravindu/rvk_HDD/Ravindu/presentation_assets/"
BLUE, BAR, DARK, GREY = "#1f5fa6", "#4f86c0", "#2d3748", "#718096"
plt.rcParams["font.family"] = "DejaVu Sans"


def page(title, num):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patches.append(Rectangle((0, 0), 0.018, 1, transform=fig.transFigure, color=BAR))
    fig.text(0.045, 0.915, title, fontsize=34, color=BLUE, weight="bold", va="center")
    fig.text(0.975, 0.03, str(num), fontsize=14, color=GREY, ha="right")
    return fig


def img(fig, path, box):
    ax = fig.add_axes(box)
    ax.imshow(mpimg.imread(A + path))
    ax.axis("off")
    return ax


def chip(fig, x, y, w, text, color, size=19):
    fig.patches.append(FancyBboxPatch((x, y), w, 0.06, boxstyle="round,pad=0.006,rounding_size=0.02",
                                      transform=fig.transFigure, color=color))
    fig.text(x + w / 2, y + 0.03, text, fontsize=size, color="white", weight="bold", ha="center", va="center")


def big(fig, x, y, num, label, color=BLUE):
    fig.text(x, y, num, fontsize=42, color=color, weight="bold", ha="center")
    fig.text(x, y - 0.045, label, fontsize=17, color=DARK, ha="center")


import sys
ONLY = "--only16" in sys.argv
N = [0]


def save(pdf, f):
    N[0] += 1
    if ONLY and N[0] != 3:
        plt.close(f)
        return
    pdf.savefig(f)
    f.savefig(A + f"draft_{N[0]}.png", dpi=50)
    plt.close(f)


with PdfPages(A + ("relations_slide16.pdf" if ONLY else "relations_slides_draft.pdf")) as pdf:
    # 1 ─ hierarchy + mesh
    f = page("7. Object Relations : Hierarchy + Mesh", 14)
    img(f, "graph_overlay.jpg", [0.04, 0.17, 0.48, 0.68])
    f.text(0.28, 0.135, "Our scene graph on a room frame", fontsize=16, color=GREY, ha="center")
    img(f, "diagram_hierarchy_mesh.png", [0.54, 0.3, 0.44, 0.52])
    chip(f, 0.545, 0.19, 0.135, "Hierarchy", "#38a169", 20)
    chip(f, 0.69, 0.19, 0.135, "Mesh", "#dd6b20", 20)
    chip(f, 0.835, 0.19, 0.135, "Walls", "#3182ce", 20)
    for x, t in ((0.6125, "on · inside · belong"), (0.7575, "next to · above"), (0.9025, "attached to")):
        f.text(x, 0.165, t, fontsize=14, color=DARK, ha="center")
    f.text(0.76, 0.1, "Pure 3D geometry · no training · read by the LLM planner", fontsize=17, color=DARK, ha="center")
    save(pdf, f)

    # 2 ─ updates between visits
    f = page("7. Object Relations : Updates Between Visits", 15)
    img(f, "diagram_update.png", [0.05, 0.62, 0.9, 0.24])
    img(f, "infinigen_group_remove.jpg", [0.04, 0.12, 0.5, 0.45])
    f.text(0.29, 0.1, "Side table taken away with its lamp (Infinigen, exact ground truth)", fontsize=15, color=GREY, ha="center")
    img(f, "infinigen_outcomes.png", [0.56, 0.14, 0.42, 0.42])
    f.text(0.77, 0.09, "Lamp moved with its table, id kept  ·  77% of changes never detected", fontsize=15,
           color=DARK, ha="center", weight="bold")
    save(pdf, f)

    # 3 ─ accuracy
    f = page("7. Object Relations : Are They Right?", 16)
    img(f, "support_accuracy.png", [0.03, 0.36, 0.46, 0.5])
    f.text(0.26, 0.335, "3RScan: 539 objects, human labels", fontsize=15, color=GREY, ha="center")
    img(f, "diagram_local_top.png", [0.5, 0.4, 0.48, 0.44])
    f.text(0.74, 0.37, "Fix: measure the sofa's top under the cushion only", fontsize=15, color=GREY, ha="center")
    f.add_artist(Rectangle((0.04, 0.035), 0.93, 0.255, transform=f.transFigure, color="#ebf4ff", zorder=0))
    big(f, 0.16, 0.18, "84.4%", "right support parent")
    big(f, 0.39, 0.18, "27 vs 1", "objects fixed vs broken")
    big(f, 0.62, 0.18, "p = 2e-7", "significant gain")
    big(f, 0.85, 0.18, "64%", "objects found (Replica)", color="#dd6b20")
    f.text(0.505, 0.06, "Infinigen (6 episodes): 1 object fixed, 0 broken", fontsize=17, color=GREY, ha="center",
           style="italic")
    save(pdf, f)

    # 4 ─ navigation
    f = page("7. Object Relations : Helping Navigation", 17)
    img(f, "grounding.png", [0.03, 0.15, 0.56, 0.68])
    f.text(0.31, 0.12, '"Go to the pillow on the bed": LLM picks the object id', fontsize=15, color=GREY, ha="center")
    big(f, 0.79, 0.68, "53% → 71%", "right goal object with relations", color="#2b6cb0")
    for i, t in enumerate(["Relations are right", "Survive real perception", "Survive scene changes",
                           "Help navigation"]):
        y = 0.52 - i * 0.075
        f.text(0.66, y, "✔", fontsize=26, color="#38a169", va="center")
        f.text(0.69, y, t, fontsize=21, color=DARK, va="center")
    f.text(0.66, 0.17, "Next: Go2 demo · small-object detection", fontsize=18, color=BLUE, weight="bold")
    save(pdf, f)
print("ok")
