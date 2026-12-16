import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d2"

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


def draw(out, result):
    model, moves = result["model_distributions"], result["protocol_transitions"]
    share = {k: 100 * v["flagged"] / v["n"] for k, v in model.items()}
    share["W enriched"] = 100 * moves["W->P"]["flagged_before"] / moves["W->P"]["n"]
    rank = {
        (v["frame"], v["condition"]): (
            v["auc"],
            v["archived_low95"],
            v["archived_high95"],
        )
        for v in result["table_6_vote_ranking"]
    }
    runs = {
        v["run"]: (v["archived_auc"], v["archived_auc_low"], v["archived_auc_high"])
        for v in result["table_7"]
    }
    base, enriched = "base_296", "enriched_base_147"
    points = [
        ("$W$", share["W"], rank[base, "W"], BLUE, True, (-6, -1, "right")),
        ("$S$", share["A1"], rank[base, "S"], BLUE, True, (6, 3, "left")),
        ("$W_J$", share["C2"], rank[base, "W_J"], BLUE, True, (6, 2, "left")),
        (
            "two labels exchanged",
            share["swapped"],
            runs["v10.1"],
            BLUE,
            True,
            (-4, -11, "right"),
        ),
        ("GPT-5.4", share["R05"], runs["R05"], BLUE, True, (5, 6, "left")),
        ("MiniMax-M2.7", share["R08"], runs["R08"], BLUE, True, (6, -7, "left")),
        ("GLM-5.3-Flash", share["R06"], runs["R06"], BLUE, True, (-6, 7, "right")),
        ("GLM-5.3", share["R07"], runs["R07"], BLUE, True, (6, -7, "left")),
        (
            "GLM-5.3 with count",
            share["R10"],
            runs["R10"],
            BLUE,
            True,
            (-7, 8, "right"),
        ),
        ("$W$", share["W enriched"], rank[enriched, "W"], BLUE, False, (6, 3, "left")),
        ("$P$", share["P"], rank[enriched, "P"], ORANGE, False, (-6, 2, "right")),
        ("$C_5$", share["C5"], rank[enriched, "C_5"], ORANGE, False, (6, 1, "left")),
        (
            "$P_J$",
            share["C4"],
            rank[enriched, "P_J"],
            ORANGE,
            False,
            (-5, -9, "right"),
        ),
    ]

    fig, ax = plt.subplots(figsize=(6.46, 2.9))
    ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.text(52, 0.503, "chance", ha="center", va="bottom", fontsize=6.6, color=MUTED)
    for label, x, (auc, lo, hi), colour, filled, (dx, dy, ha) in points:
        ax.plot([x, x], [lo, hi], color=colour, linewidth=1.0, alpha=0.55, zorder=2)
        ax.scatter(
            [x],
            [auc],
            s=30,
            color=colour if filled else "white",
            edgecolor=colour,
            linewidth=1.1,
            zorder=4,
            marker="o",
        )
        if label == "two labels exchanged":
            ax.annotate(
                label,
                (x, lo),
                xytext=(0, -9),
                textcoords="offset points",
                fontsize=6.8,
                color=INK,
                va="top",
                ha="center",
                arrowprops=dict(
                    arrowstyle="-",
                    color=MUTED,
                    linewidth=0.5,
                    shrinkA=0.5,
                    shrinkB=0.5,
                ),
            )
            continue
        ax.annotate(
            label,
            (x, auc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.8,
            color=INK,
            va="center",
            ha=ha,
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(0.46, 0.78)
    ax.set_xlabel("Accounts flagged (%)")
    ax.set_ylabel("Vote-count AUC against the human reference")
    ax.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(
        [
            plt.Line2D([], [], marker="o", color=BLUE, linestyle="", markersize=4.5),
            plt.Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=BLUE,
                linestyle="",
                markersize=4.5,
            ),
            plt.Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=ORANGE,
                linestyle="",
                markersize=4.5,
            ),
        ],
        [
            "Profile-only protocols, 13,020 accounts, 296-account reference",
            "Profile-only protocol, 5,000 accounts, 147-account reference",
            "Enriched protocols, 5,000 accounts, 147-account reference",
        ],
        loc="upper right",
        frameon=False,
        fontsize=6.5,
        handletextpad=0.3,
        borderaxespad=0.2,
    )
    fig.savefig(out / "flag_auc_map.pdf", bbox_inches="tight")
    plt.close(fig)
