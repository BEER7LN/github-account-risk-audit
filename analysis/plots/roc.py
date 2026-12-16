import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d2"

HALO = [pe.withStroke(linewidth=2.2, foreground="white")]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Charis SIL", "Latin Modern Roman", "DejaVu Serif"],
        "font.size": 7.2,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Charis SIL",
        "mathtext.it": "Charis SIL:italic",
        "mathtext.bf": "Charis SIL:bold",
    }
)


STYLE = {
    "W": ("$W$ profile-only", BLUE, "o", 1.00),
    "A1": ("$S$ source count", BLUE, "s", 0.92),
    "C2": ("$W_J$ edited profile", BLUE, "^", 1.08),
    "P": ("$P$ enriched", ORANGE, "D", 0.86),
    "C4": ("$P_J$ edited enriched", ORANGE, "v", 1.08),
    "C5": ("$C_5$ matched edit", ORANGE, "X", 1.10),
}
ORDER = ["W", "A1", "C2", "P", "C4", "C5"]


def polyline(m):
    pts = [(0.0, 0.0)] + [(p["fpr"], p["tpr"]) for p in m["threshold_roc"]]
    return pts, pts[-1]


def draw(ax, conds, frame, corner):
    for c in conds:
        m = frame["conditions"][c]
        _, colour, marker, scale = STYLE[c]
        pts, last = polyline(m)
        xs, ys = zip(*pts)
        ax.plot(
            xs,
            ys,
            color=colour,
            linewidth=1.25 if corner else 1.1,
            solid_joinstyle="round",
            zorder=3,
        )

        ax.plot(
            [last[0], 1.0],
            [last[1], 1.0],
            color=colour,
            linewidth=0.7,
            alpha=0.45,
            zorder=2,
        )
        if corner:
            ax.scatter(
                xs[1:],
                ys[1:],
                s=15 * scale,
                marker=marker,
                facecolor="white",
                edgecolor=colour,
                linewidth=0.8,
                zorder=4,
            )
        op = m["aggregate_operating_point"]
        ax.scatter(
            [op["fpr"]],
            [op["tpr"]],
            s=(40 if corner else 30) * scale,
            marker=marker,
            color=colour,
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
        )


def frame_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def render(out, frame):
    cond = frame["conditions"]
    fig, (full, zoom) = plt.subplots(
        1, 2, figsize=(6.2, 3.05), gridspec_kw={"width_ratios": [1.0, 1.0]}
    )

    full.plot([0, 1], [0, 1], color=MUTED, linewidth=0.7, zorder=1)
    full.annotate(
        "chance", xy=(0.60, 0.60), xytext=(0.64, 0.535), fontsize=6.6, color=MUTED
    )
    draw(full, ORDER, frame, corner=False)
    for c, (dx, dy, ha) in {"W": (8, -8, "left"), "A1": (-8, 5, "right")}.items():
        op = cond[c]["aggregate_operating_point"]
        full.annotate(
            STYLE[c][0].split()[0],
            xy=(op["fpr"], op["tpr"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            color=INK,
            ha=ha,
            zorder=6,
            path_effects=HALO,
        )
    full.annotate(
        "$W_J$, $P$, $P_J$, $C_5$: panel (b)",
        xy=(0.035, 0.095),
        xytext=(0.20, 0.045),
        fontsize=6.8,
        color=INK,
        va="center",
        arrowprops={
            "arrowstyle": "-",
            "color": MUTED,
            "linewidth": 0.6,
            "shrinkA": 2,
            "shrinkB": 6,
        },
    )
    full.set_xlabel("Reference-Benign accounts flagged (FPR)")
    full.set_ylabel("Reference non-Benign accounts flagged (TPR)")
    full.set_xlim(-0.03, 1.03)
    full.set_ylim(-0.03, 1.03)
    full.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    full.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    full.set_aspect("equal")
    frame_axes(full)
    full.set_title("(a) All thresholds", fontsize=7.2, loc="left", color=INK, pad=4)

    xmax, ymax = 0.125, 0.30
    zoom.plot([0, xmax], [0, xmax], color=MUTED, linewidth=0.7, zorder=1)
    draw(zoom, ["W", "C2", "P", "C4", "C5"], frame, corner=True)
    labels = {
        "W": (0, (-6, 5), "right"),
        "C2": (4, (3, -4), "left"),
        "P": (4, (-7, 3), "right"),
        "C5": (4, (7, 1), "left"),
        "C4": (4, (-4, -10), "right"),
    }
    for c, (index, offset, ha) in labels.items():
        point = cond[c]["threshold_roc"][index]
        anchor = (point["fpr"], point["tpr"])
        zoom.annotate(
            STYLE[c][0].split()[0],
            xy=anchor,
            xytext=offset,
            textcoords="offset points",
            fontsize=7.6,
            color=INK,
            ha=ha,
            zorder=6,
            path_effects=HALO,
        )
    zoom.set_xlabel("Reference-Benign accounts flagged (FPR)")
    zoom.set_ylabel("TPR")
    zoom.set_xlim(-0.004, xmax)
    zoom.set_ylim(-0.008, ymax)
    zoom.set_xticks([0, 0.05, 0.10])
    zoom.set_yticks([0, 0.10, 0.20, 0.30])
    frame_axes(zoom)
    zoom.set_title(
        "(b) Low false-positive corner", fontsize=7.2, loc="left", color=INK, pad=4
    )

    handles = [
        Line2D(
            [0],
            [0],
            color=STYLE[c][1],
            linewidth=1.1,
            marker=STYLE[c][2],
            markersize=4.6,
            markerfacecolor=STYLE[c][1],
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=f"{STYLE[c][0]}, AUC {cond[c]['auc']:.3f}",
        )
        for c in ("W", "P", "A1", "C4", "C2", "C5")
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="upper center",
        ncol=3,
        fontsize=7.0,
        handlelength=1.8,
        columnspacing=2.2,
        labelspacing=0.35,
        bbox_to_anchor=(0.5, 1.10),
    )
    fig.tight_layout(w_pad=1.6)
    fig.savefig(out / "vote_threshold_roc.pdf", bbox_inches="tight")
    plt.close(fig)
