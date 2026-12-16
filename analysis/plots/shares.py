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


def share(entry):
    return 100 * entry["flagged"] / entry["n"]


def moved(t, kind):
    if kind == "flag":
        return t["new_flags_pct"], t["n"] - t["flagged_before"]
    return t["released_pct"], t["flagged_before"]


def draw(out, result):
    model, moves = result["model_distributions"], result["protocol_transitions"]
    before_P = moves["W->P"]
    enriched_W = {"flagged": before_P["flagged_before"], "n": before_P["n"]}
    panels = [
        (
            "(a) Profile-only protocol, 13,020 accounts",
            [
                (
                    "$S$  profile and source count",
                    model["A1"],
                    BLUE,
                    (moves["W->A1"], "flag"),
                    "flags {:.1f}% of the {:,} accounts $W$ labels Benign",
                ),
                ("$W$  profile only", model["W"], BLUE, None, None),
                (
                    "$W_J$  edited profile",
                    model["C2"],
                    BLUE,
                    (moves["W->C2"], "release"),
                    "releases {:.1f}% of the {:,} accounts $W$ flags",
                ),
            ],
        ),
        (
            "(b) Enriched frame, the same 5,000 accounts",
            [
                ("$W$  profile only", enriched_W, BLUE, None, None),
                (
                    "$P$  profile and 12 statistics",
                    model["P"],
                    ORANGE,
                    (before_P, "release"),
                    "no longer flags {:.1f}% of the {:,} accounts $W$ flags",
                ),
                (
                    "$C_5$  edited, statistics kept",
                    model["C5"],
                    ORANGE,
                    (moves["P->C5"], "release"),
                    "releases {:.1f}% of the {:,} accounts $P$ flags",
                ),
                (
                    "$P_J$  edited, activity simulated",
                    model["C4"],
                    ORANGE,
                    (moves["P->C4"], "release"),
                    "releases {:.1f}% of the {:,} accounts $P$ flags",
                ),
            ],
        ),
    ]

    fig, axes = plt.subplots(
        2, 1, figsize=(6.46, 3.1), gridspec_kw={"height_ratios": [3, 4], "hspace": 0.55}
    )
    for ax, (heading, rows) in zip(axes, panels):
        ys = list(range(len(rows)))[::-1]
        for y, (label, entry, colour, move, wording) in zip(ys, rows):
            total = share(entry)
            ax.barh(y, total, height=0.5, color=colour, zorder=3)
            ax.text(
                total + 1.6,
                y,
                f"{total:.1f}%",
                va="center",
                ha="left",
                fontsize=7.2,
                zorder=4,
            )
            if move:
                note = wording.format(*moved(*move))
                if total > 50:
                    ax.text(
                        total - 1.6,
                        y,
                        note,
                        va="center",
                        ha="right",
                        fontsize=6.5,
                        color="white",
                        zorder=4,
                    )
                else:
                    ax.text(
                        total + 8.6,
                        y,
                        note,
                        va="center",
                        ha="left",
                        fontsize=6.5,
                        color=MUTED,
                        zorder=4,
                    )
        ax.set_yticks(ys, [r[0] for r in rows], fontsize=7.2)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(heading, loc="left", fontsize=7.4, pad=4)
        ax.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[-1].set_xlabel("Accounts flagged Likely Malicious or Malicious (%)")
    axes[0].set_xticklabels([])
    axes[0].legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)],
        ["Profile-only protocols", "Enriched protocols"],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.24),
        ncol=2,
        frameon=False,
        fontsize=7.2,
        handlelength=1.1,
        handleheight=0.9,
        columnspacing=1.4,
    )
    fig.savefig(out / "flagged_shares.pdf", bbox_inches="tight")
    plt.close(fig)
