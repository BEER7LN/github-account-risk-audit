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
    }
)


def draw(out, d):
    v = d["vote_stratified"]
    groups = [
        ("All flagged accounts", "all"),
        ("Flagged by all five votes", "pre_edit_unanimous"),
        ("Flagged with a Benign vote", "pre_edit_split_vote"),
    ]
    series = [
        ("Profile-only  $W\\rightarrow W_J$", "C2_profile_only", BLUE, None),
        ("Enriched  $P\\rightarrow P_J$", "C4_enriched", ORANGE, "///"),
    ]
    fig, ax = plt.subplots(figsize=(5.94, 2.85))
    width, gap = 0.34, 0.04
    for si, (label, key, colour, hatch) in enumerate(series):
        xs, ys, notes = [], [], []
        for gi, (_, sub) in enumerate(groups):
            cell = v[key][sub]
            xs.append(gi + (si - 0.5) * (width + gap))
            ys.append(100 * cell["fraction"])
            notes.append(f"{cell['becomes_Benign']}/{cell['flagged']}")
        bars = ax.bar(
            xs,
            ys,
            width,
            label=label,
            color=colour,
            hatch=hatch,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        for bar, y, note in zip(bars, ys, notes):
            cx = bar.get_x() + bar.get_width() / 2
            ax.text(
                cx,
                y + 6.4,
                f"{y:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=INK,
                zorder=4,
            )
            ax.text(
                cx,
                y + 1.4,
                note,
                ha="center",
                va="bottom",
                fontsize=6.6,
                color=MUTED,
                zorder=4,
            )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], color=INK)
    ax.set_ylabel("Own flagged set relabelled Benign (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(
        frameon=False,
        loc="upper left",
        ncol=2,
        fontsize=7.2,
        bbox_to_anchor=(0.0, 1.14),
        handlelength=1.4,
    )
    fig.tight_layout()
    fig.savefig(out / "manipulability_strata.pdf", bbox_inches="tight")
    plt.close(fig)
