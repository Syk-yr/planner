from pathlib import Path
import matplotlib.pyplot as plt


def fig5_efficiency(out_dir="figures", show_error=True):
    # 名称、Model Latency 均值/±项、Full Planner Latency 均值/±项
    # 单位：ms；直接使用新版表Ⅳ，不依赖旧版 D['planners']
    data = [
        ("PLUTO (w/o refine)", 9.650, 1.813, 274.13, 54.21),
        ("Diffusion Planner", 25.895, 2.159, 186.44, 96.22),
        ("Flow Planner",      32.632, 1.214, 197.12, 99.84),
        ("Drift Planner",      5.293, 0.898, 165.17, 97.96),
    ]

    colors = ["#8873A7", "#4477AA", "#C87538", "#087F8C"]
    markers = ["D", "s", "^", "o"]

    # 标签相对散点的偏移量，单位为 points
    offsets = [(13, 17), (-13, -35), (11, 17), (13, -28)]
    aligns = ["left", "right", "left", "left"]

    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.edgecolor": "#9AA6B1",
        "axes.labelcolor": "#26374A",
        "text.color": "#26374A",
        "xtick.color": "#26374A",
        "ytick.color": "#26374A",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }

    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(4.8, 4.8))
        fig.subplots_adjust(
            left=0.13, right=0.97, top=0.91, bottom=0.18
        )

        for row, color, marker, offset, align in zip(
            data, colors, markers, offsets, aligns
        ):
            name, model, model_pm, full, full_pm = row

            if show_error:
                # 直接绘制原表 ± 项，不额外假定其统计定义
                ax.errorbar(
                    x = full, 
                    y=model,
                    # xerr=full_pm,
                    yerr=model_pm,
                    fmt="none",
                    ecolor=color,
                    elinewidth=1.25,
                    capsize=4,
                    capthick=1.1,
                    alpha=0.48,
                    zorder=2,
                )

            ax.scatter(
                x=full,
                y=model,
                s=50 ,
                marker=marker,
                color=color,
                edgecolors="white",
                linewidths=0.8,
                zorder=4,
            )

            # ax.annotate(
            #     f"{name}\n({full:.2f}, {model:.3f})",
            #     xy=(full, model),
            #     xytext=offset,
            #     textcoords="offset points",
            #     ha=align,
            #     va="center",
            #     fontsize=9.1,
            #     color=color,
            #     arrowprops=dict(
            #         arrowstyle="-", color=color, lw=0.7
            #     ),
            #     zorder=5,
            # )

        ax.set(
            xlabel="Full Planner Latency (ms)",
            ylabel="Model Latency (ms)",
            xlim=(40, 355) if False else (150, 300),
            ylim=(0, 40),
        )
        ax.set_xticks(
            range(50, 351, 50)
            if False else range(150, 301, 25)
        )
        ax.set_yticks(range(0, 41, 5))

        ax.set_title(
            "Model latency vs. full planner latency",
            loc="left",
            pad=12,
        )
        ax.text(
            0.025, 0.045,
            "Better: lower left",
            transform=ax.transAxes,
            fontsize=9,
            color="#69798A",
        )

        ax.grid(color="#E1E7EC", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

        note = "Table IV. Markers show means."
        if show_error:
            note += " Error bars reproduce the reported ± values."
        fig.text(
            0.13, 0.045, note,
            fontsize=8.5, color="#69798A",
        )

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        for ext in ("png", "pdf", "svg"):
            fig.savefig(
                out_dir / f"fig05_latency_comparison.{ext}",
                dpi=600,
                bbox_inches="tight",
                pad_inches=0.08,
                facecolor="white",
            )

        plt.close(fig)


if __name__ == "__main__":
    fig5_efficiency(show_error=True)