"""Build analysis/REPORT.md (and a couple of figures) from results/*.csv.

Usage: python analyze.py [--results-dir results] [--output-dir analysis]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _speedup_table(df, group_cols, key_col):
    """Pivot implementation into columns and add speedup = original/grouped
    for fit_time and transform_time."""
    pivot = df.pivot_table(
        index=group_cols,
        columns="implementation",
        values=["fit_time", "transform_time"],
    )
    pivot.columns = [f"{a}_{b}" for a, b in pivot.columns]
    pivot["fit_speedup"] = pivot["fit_time_original"] / pivot["fit_time_grouped"]
    pivot["transform_speedup"] = (
        pivot["transform_time_original"] / pivot["transform_time_grouped"]
    )
    return pivot.reset_index()


def _bar_chart(table, label_col, value_col, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(table[label_col].astype(str), table[value_col], color="#4C72B0")
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _parallel_chart(df, path):
    configs = list(dict.fromkeys(df["config"]))
    fig, axes = plt.subplots(1, len(configs), figsize=(4 * len(configs), 3.6))
    if len(configs) == 1:
        axes = [axes]
    styles = {"original": ("#8C8C8C", "o"), "grouped": ("#4C72B0", "s")}
    for ax, config in zip(axes, configs):
        sub = df[df["config"] == config]
        for impl, (color, marker) in styles.items():
            d = sub[sub["implementation"] == impl].sort_values("n_jobs")
            ax.plot(d["n_jobs"], d["fit_time"], marker=marker, color=color, label=impl)
        ax.set_title(config)
        ax.set_xlabel("n_jobs")
        ax.set_xticks(sorted(sub["n_jobs"].unique()))
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("fit_transform time (s)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="analysis")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sections = []
    sections.append("# WEASEL 2.0 ensemble-sharing: speed and memory report\n")
    sections.append(
        "Correctness (bit-identical output) is checked separately via "
        "`make test`, not here -- this report is about speed and memory "
        "only.\n"
    )

    speed_path = results_dir / "speed.csv"
    if speed_path.exists():
        speed = pd.read_csv(speed_path)
        speed_table = _speedup_table(
            speed, ["dataset", "n_cases_train", "n_timepoints"], "dataset"
        )
        _bar_chart(
            speed_table,
            "dataset",
            "fit_speedup",
            "fit_transform speedup on real datasets (original / grouped)",
            "speedup (x)",
            output_dir / "speed_fit_speedup.png",
        )
        sections.append("## Real datasets (`make speed`)\n")
        sections.append(speed_table.round(3).to_markdown(index=False) + "\n")
        sections.append(
            "![fit_transform speedup, real datasets](speed_fit_speedup.png)\n"
        )

    scaling_path = results_dir / "scaling.csv"
    if scaling_path.exists():
        scaling = pd.read_csv(scaling_path)
        scaling_table = _speedup_table(
            scaling, ["config", "n_cases", "n_timepoints", "n_classes"], "config"
        )
        _bar_chart(
            scaling_table,
            "config",
            "fit_speedup",
            "fit_transform speedup on synthetic data (original / grouped)",
            "speedup (x)",
            output_dir / "scaling_fit_speedup.png",
        )
        sections.append("## Synthetic data, growing size (`make scaling`)\n")
        sections.append(scaling_table.round(3).to_markdown(index=False) + "\n")
        sections.append(
            "![fit_transform speedup, synthetic data](scaling_fit_speedup.png)\n"
        )

    memory_path = results_dir / "memory.csv"
    if memory_path.exists():
        memory = pd.read_csv(memory_path)
        mem_table = memory.pivot_table(
            index=["config", "n_cases", "n_timepoints", "n_classes"],
            columns="implementation",
            values="peak_rss_kb",
        ).reset_index()
        mem_table["peak_rss_ratio"] = mem_table["grouped"] / mem_table["original"]
        mem_table["original_mib"] = mem_table["original"] / 1024
        mem_table["grouped_mib"] = mem_table["grouped"] / 1024
        _bar_chart(
            mem_table,
            "config",
            "peak_rss_ratio",
            "Peak RSS ratio, grouped / original (1.0 = no change)",
            "ratio",
            output_dir / "memory_ratio.png",
        )
        sections.append("## Peak memory (`make memory`)\n")
        sections.append(
            mem_table[
                [
                    "config",
                    "n_cases",
                    "n_timepoints",
                    "n_classes",
                    "original_mib",
                    "grouped_mib",
                    "peak_rss_ratio",
                ]
            ]
            .round(3)
            .to_markdown(index=False)
            + "\n"
        )
        sections.append("![peak RSS ratio](memory_ratio.png)\n")

    par_path = results_dir / "parallel.csv"
    if par_path.exists():
        par = pd.read_csv(par_path)
        base = par[(par["implementation"] == "original") & (par["n_jobs"] == 1)]
        base = base.set_index("config")["fit_time"]
        par["fit_speedup_vs_original_n_jobs_1"] = (
            par["config"].map(base) / par["fit_time"]
        )
        par["peak_rss_mib"] = par["peak_rss_kb"] / 1024
        _parallel_chart(par, output_dir / "parallel_fit_time.png")
        sections.append("## Parallelism (`make parallel`)\n")
        sections.append(
            par[
                [
                    "config",
                    "n_jobs",
                    "implementation",
                    "fit_time",
                    "transform_time",
                    "fit_speedup_vs_original_n_jobs_1",
                    "peak_rss_mib",
                ]
            ]
            .round(3)
            .to_markdown(index=False)
            + "\n"
        )
        sections.append("![fit_transform time against n_jobs](parallel_fit_time.png)\n")

    report_path = output_dir / "REPORT.md"
    report_path.write_text("\n".join(sections))
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
