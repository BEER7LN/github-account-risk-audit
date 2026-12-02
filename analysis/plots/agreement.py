import matplotlib.pyplot as plt


def draw(out, agreement):
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7))
    for ax, g, title in zip(
        axes,
        ("all", "base"),
        ("(a) All selected references", "(b) Random base references"),
    ):
        values = agreement[g]
        for offset, key, color, label in [
            (-0.18, "gain", "#0072B2", "Agreement gained"),
            (0.18, "loss", "#D55E00", "Agreement lost"),
        ]:
            bars = ax.bar(
                [i + offset for i in range(4)],
                [v[key] for v in values.values()],
                width=0.36,
                color=color,
                label=label,
            )
            ax.bar_label(bars, padding=3, fontsize=9)
        ax.set_xticks(range(4), [f"{c}\n$n={v['n']}$" for c, v in values.items()])
        ax.set_ylim(0, max(v["loss"] for v in values.values()) * 1.2 + 8)
        ax.set_title(title, pad=12)
    axes[0].set_ylabel("Determinate accounts")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "human_agreement_changes.pdf", bbox_inches="tight")
    plt.close(fig)
