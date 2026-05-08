#!/usr/bin/env python3
from pathlib import Path
import csv
import math

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator, NullFormatter, NullLocator


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
FULL_STATEVECTOR_DIR = REPO_ROOT / "data" / "full_statevector_data"
CUTENSORNET_DIR = REPO_ROOT / "data" / "cutensornet_data"
FIGURES_DIR = REPO_ROOT / "figures"

NODE_COUNTS = [1, 2, 4, 8]
COLORS = {1: "#090446", 2: "#847996", 4: "#69C2C4", 8: "#F4B942"}
LABELS = {1: "1 node", 2: "2 nodes", 4: "4 nodes", 8: "8 nodes"}
FONT_SIZE = 16

CUSVAER_BENCH_ORDER = [
    "shor",
    "grover",
    "simple_conditional",
    "teleportation",
]
UNFILTERED_BENCHMARKS = {"shor", "max_ent", "grover"}
MIN_QUBITS = 30
TENSORNET_BENCHMARKS = ["shor", "grover"]


def to_float(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def read_csv_rows(path: Path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield {key.strip(): value for key, value in row.items()}


def configure_log_runtime_axis(ax, runtime_values):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())

    all_vals = [value for value in runtime_values if value is not None and value > 0]
    if not all_vals:
        return

    ymin_pow = math.floor(math.log10(min(all_vals)))
    ymax_pow = math.ceil(math.log10(max(all_vals)))
    ymin = 10 ** ymin_pow
    ymax = 10 ** ymax_pow
    if ymin == ymax:
        ymin /= 10
        ymax *= 10
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_locator(FixedLocator([10 ** power for power in range(ymin_pow, ymax_pow + 1)]))


def load_cusvaer_benchmark_data():
    benchmark_names = set()
    for node_count in NODE_COUNTS:
        node_dir = FULL_STATEVECTOR_DIR / f"{node_count}node_cusvaer"
        if not node_dir.exists():
            continue
        benchmark_names.update(path.stem for path in node_dir.glob("*.csv"))

    all_data = {}
    for bench in sorted(benchmark_names):
        all_data[bench] = {}
        for node_count in NODE_COUNTS:
            csv_path = FULL_STATEVECTOR_DIR / f"{node_count}node_cusvaer" / f"{bench}.csv"
            if not csv_path.exists():
                continue

            points = []
            for row in read_csv_rows(csv_path):
                nqubits = to_float(row.get("nqubits"))
                runtime = to_float(row.get("avg_simulation"))
                if nqubits is None or runtime is None:
                    continue
                points.append((int(nqubits), runtime))

            if points:
                all_data[bench][node_count] = sorted(points, key=lambda point: point[0])

    return all_data


def plot_cusvaer_benchmarks():
    all_bench_data = load_cusvaer_benchmark_data()
    missing = [bench for bench in CUSVAER_BENCH_ORDER if bench not in all_bench_data]
    if missing:
        raise FileNotFoundError(
            f"Missing benchmark file(s): {missing}. "
            f"Found: {sorted(all_bench_data.keys())}"
        )

    out_dir = FIGURES_DIR / "statevector" / "irregular_benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    legend_elements = [
        Line2D(
            [0],
            [0],
            color=COLORS[node],
            marker="o",
            markersize=4,
            linewidth=3,
            label=LABELS[node],
        )
        for node in NODE_COUNTS
    ]

    for bench in CUSVAER_BENCH_ORDER:
        fig, ax = plt.subplots(figsize=(5, 3))
        data_by_node = all_bench_data.get(bench, {})

        runtime_values = []
        for node_count in NODE_COUNTS:
            points = list(data_by_node.get(node_count, []))
            if bench == "grover":
                points = [point for point in points if point[0] != 5]
            if bench in {"simple_conditional", "teleportation"}:
                points = [point for point in points if point[0] >= 30]
            if not points:
                continue

            nqubits = [point[0] for point in points]
            runtime = [point[1] for point in points]
            runtime_values.extend(runtime)
            ax.plot(nqubits, runtime, marker="o", color=COLORS[node_count], linewidth=3)

        ax.set_xlabel("# Qubits", fontsize=FONT_SIZE)
        ax.set_ylabel("Runtime (s)", fontsize=FONT_SIZE)
        ax.set_title("", fontsize=FONT_SIZE)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
        ax.grid(True, alpha=0.3)
        configure_log_runtime_axis(ax, runtime_values)

        plt.tight_layout()
        out_path = out_dir / f"{bench}.png"
        fig.savefig(out_path, dpi=800, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

    fig_leg, ax_leg = plt.subplots(figsize=(8, 1.6))
    ax_leg.axis("off")
    fig_leg.legend(
        handles=legend_elements,
        loc="center",
        ncol=len(legend_elements),
        fontsize=FONT_SIZE,
    )
    legend_path = out_dir / "legend.png"
    fig_leg.savefig(legend_path, dpi=800, bbox_inches="tight", transparent=True)
    plt.close(fig_leg)
    print(f"Saved: {legend_path}")


def load_tensornet_benchmark_data():
    benchmark_files = {
        "shor": {node: CUTENSORNET_DIR / "shor" / f"shor_{node}n_tn.csv" for node in NODE_COUNTS},
        "grover": {node: CUTENSORNET_DIR / "grover" / f"grover_{node}n_tn.csv" for node in NODE_COUNTS},
    }

    all_data = {bench: {} for bench in TENSORNET_BENCHMARKS}
    for bench in TENSORNET_BENCHMARKS:
        for node_count in NODE_COUNTS:
            csv_path = benchmark_files[bench][node_count]
            if not csv_path.exists():
                continue

            best_by_qubit = {}
            for row in read_csv_rows(csv_path):
                nqubits = to_float(row.get("nqubits"))
                runtime = to_float(row.get("gpu_time"))
                if nqubits is None or runtime is None:
                    continue
                qubits = int(nqubits)
                current = best_by_qubit.get(qubits)
                if current is None or runtime > current:
                    best_by_qubit[qubits] = runtime

            if best_by_qubit:
                all_data[bench][node_count] = sorted(best_by_qubit.items(), key=lambda point: point[0])

    return all_data


def plot_tensornet_benchmarks():
    all_bench_data = load_tensornet_benchmark_data()
    out_dir = FIGURES_DIR / "tensornet" / "irregular_benchmarks_gpu_time"
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dirs = TENSORNET_BENCHMARKS
    for bench in benchmark_dirs:
        fig, ax = plt.subplots(figsize=(4, 4), constrained_layout=False)
        data_by_nodes = all_bench_data.get(bench, {})
        all_runtime = []
        print(bench, data_by_nodes)

        for nodes in NODE_COUNTS:
            if nodes not in data_by_nodes or not data_by_nodes[nodes]:
                continue

            points = sorted(data_by_nodes[nodes], key=lambda point: point[0])
            if bench not in UNFILTERED_BENCHMARKS:
                points = [point for point in points if point[0] >= MIN_QUBITS]
            if not points:
                continue

            nqubits = [point[0] for point in points]
            runtime = [point[1] for point in points]
            all_runtime.extend(runtime)
            ax.plot(nqubits, runtime, marker="o", color=COLORS[nodes], linewidth=3)

        ax.set_xlabel("# Qubits", fontsize=16)
        ax.set_ylabel("Runtime (s)", fontsize=16)
        ax.set_title("", fontsize=16)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(axis="both", labelsize=16)
        all_vals = [value for value in all_runtime if value is not None and value > 0]
        if all_vals:
            ymin_pow = math.floor(math.log10(min(all_vals)))
            ymax_pow = math.ceil(math.log10(max(all_vals)))
            ymin = 10 ** ymin_pow
            ymax = 10 ** ymax_pow
            if ymin == ymax:
                ymin /= 10
                ymax *= 10
            ax.set_ylim(ymin, ymax)
            ax.yaxis.set_major_locator(FixedLocator([10 ** power for power in range(ymin_pow, ymax_pow + 1)]))
        ax.grid(True, alpha=0.3)

        out_path = out_dir / f"{bench}.png"
        fig.savefig(out_path, dpi=800, bbox_inches="tight", pad_inches=0.10)
        plt.close(fig)
        print(f"Saved: {out_path}")

    legend_elements = [
        Line2D([0], [0], color=COLORS[node], marker="o", linestyle="-", markersize=4, label=LABELS[node])
        for node in NODE_COUNTS
    ]
    fig_leg, ax_leg = plt.subplots(figsize=(8, 1.6))
    ax_leg.axis("off")
    fig_leg.legend(handles=legend_elements, loc="center", ncol=4, fontsize=16)
    legend_path = out_dir / "legend.png"
    fig_leg.savefig(legend_path, dpi=500, bbox_inches="tight", transparent=True)
    plt.close(fig_leg)
    print(f"Saved: {legend_path}")


def main():
    plot_cusvaer_benchmarks()
    plot_tensornet_benchmarks()


if __name__ == "__main__":
    main()
