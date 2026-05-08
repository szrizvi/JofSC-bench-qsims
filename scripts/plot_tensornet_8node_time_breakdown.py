#!/usr/bin/env python3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FONT_SIZE = 25

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
ROOT = REPO_ROOT / "data" / "cutensornet_data"
OUT_DIR = REPO_ROOT / "figures" / "tensornet"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    bench_files = {
        "qft": ROOT / "qft" / "qft_8n_tn.csv",
        "ghz": ROOT / "ghz" / "ghz_8n_tn.csv",
        "lr": ROOT / "lr" / "long_range_8n_tn.csv",
        "vqe": ROOT / "vqe" / "vqe_8n_tn.csv",
        "max_ent": ROOT / "max_ent" / "maxent_circuit_8n_tn.csv",
        "shor": ROOT / "shor" / "shor_8n_tn.csv",
        "grover": ROOT / "grover" / "grover_8n_tn.csv",
    }

    required = ["nqubits", "circuit to einsum time", "contract path time", "gpu_time"]

    rows = []
    for bench, path in bench_files.items():
        if not path.exists():
            print(f"Skipping {bench}: missing {path}")
            continue

        df = pd.read_csv(path)
        df.columns = df.columns.str.strip().str.lower()
        missing = [column for column in required if column not in df.columns]
        if missing:
            print(f"Skipping {bench}: missing columns {missing}")
            continue

        for column in required:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        df = df.dropna(subset=required)
        if df.empty:
            print(f"Skipping {bench}: no valid rows")
            continue

        max_q = int(df["nqubits"].max())
        df_q = df[df["nqubits"] == max_q].copy()
        idx = df_q["gpu_time"].idxmax()
        row = df_q.loc[idx]
        total = row["circuit to einsum time"] + row["contract path time"] + row["gpu_time"]
        if total <= 0:
            print(f"Skipping {bench}: non-positive total time")
            continue

        rows.append(
            {
                "benchmark": bench,
                "nqubits": max_q,
                "einsum_pct": 100.0 * row["circuit to einsum time"] / total,
                "path_pct": 100.0 * row["contract path time"] / total,
                "gpu_pct": 100.0 * row["gpu_time"] / total,
            }
        )

    plot_df = pd.DataFrame(rows)
    if plot_df.empty:
        raise RuntimeError("No benchmark data to plot.")

    order = ["qft", "ghz", "vqe", "max_ent", "lr", "shor", "grover"]
    plot_df["benchmark"] = pd.Categorical(plot_df["benchmark"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("benchmark")

    label_map = {
        "qft": "QFT",
        "ghz": "GHZ",
        "vqe": "VQE",
        "max_ent": "Max Ent",
        "lr": "LR Ent",
        "shor": "Shor",
        "grover": "Grover",
    }
    labels = [f"{label_map.get(bench, bench)}" for bench in plot_df["benchmark"]]
    x = np.arange(len(plot_df))
    bar_width = 0.70

    c_einsum = "#847996"
    c_path = "#F4B942"
    c_gpu = "#69C2C4"

    fig_cutn_all, ax = plt.subplots(figsize=(12, 6), dpi=800)
    v_einsum = plot_df["einsum_pct"].to_numpy()
    v_path = plot_df["path_pct"].to_numpy()
    v_gpu = plot_df["gpu_pct"].to_numpy()

    ax.bar(x, v_einsum, width=bar_width, color=c_einsum, edgecolor="white", linewidth=0.5, label="circuit to einsum")
    ax.bar(x, v_path, width=bar_width, bottom=v_einsum, color=c_path, edgecolor="white", linewidth=0.5, label="path-finding")
    ax.bar(x, v_gpu, width=bar_width, bottom=v_einsum + v_path, color=c_gpu, edgecolor="white", linewidth=0.5, label="contraction")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_SIZE, rotation=0)
    ax.set_ylabel("Percent of total time (%)", fontsize=FONT_SIZE)
    ax.set_xlabel("Benchmark", fontsize=FONT_SIZE)
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="y", labelsize=FONT_SIZE)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.0, 1.15, 1.0, 0.1),
        mode="expand",
        ncol=3,
        fontsize=FONT_SIZE,
        title_fontsize=FONT_SIZE,
        borderaxespad=0.0,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = OUT_DIR / "tensornet_8node_time_breakdown_percent.png"
    fig_cutn_all.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.close(fig_cutn_all)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
