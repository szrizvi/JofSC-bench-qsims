#!/usr/bin/env python3
from pathlib import Path
import csv
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullFormatter, NullLocator


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_ROOT = REPO_ROOT / "data" / "cutensornet_data"

NODES = [1, 2, 4, 8]
TN_BENCHMARKS = ["qft", "ghz", "lr", "vqe"]
WEAK_GPUS = [4, 8, 16, 32]
FONT_SIZE = 18


def to_float(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def read_csv_rows(path: Path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield {k.strip(): v for k, v in row.items()}


def load_tensornet():
    files = {
        "qft": {n: DATA_ROOT / "qft" / f"qft_{n}n_tn.csv" for n in NODES},
        "vqe": {n: DATA_ROOT / "vqe" / f"vqe_{n}n_tn.csv" for n in NODES},
        "ghz": {n: DATA_ROOT / "ghz" / f"ghz_{n}n_tn.csv" for n in NODES},
        "lr": {n: DATA_ROOT / "lr" / f"long_range_{n}n_tn.csv" for n in NODES},
        "max_ent": {n: DATA_ROOT / "max_ent" / f"maxent_circuit_{n}n_tn.csv" for n in NODES},
    }
    out = {b: {n: {} for n in NODES} for b in (TN_BENCHMARKS + ["max_ent"])}
    for bench in TN_BENCHMARKS + ["max_ent"]:
        for nodes in NODES:
            path = files[bench][nodes]
            if not path.exists():
                continue
            for row in read_csv_rows(path):
                q = to_float(row.get("nqubits"))
                gpu = to_float(row.get("gpu_time"))
                if q is None or gpu is None:
                    continue
                q = int(q)
                prev = out[bench][nodes].get(q)
                if prev is None or gpu > prev:
                    out[bench][nodes][q] = gpu
    return out


def values_for_q(data, bench, q):
    vals = []
    for n in NODES:
        v = data.get(bench, {}).get(n, {}).get(q)
        vals.append(v if v is not None else math.nan)
    return vals


def common_qubits(tensornet, bench):
    sets = []
    for n in NODES:
        qset = set(tensornet.get(bench, {}).get(n, {}).keys())
        if qset:
            sets.append(qset)
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def plot_tensornet_weak(
    benches,
    tensornet,
    out_dir: Path,
    weak_points_by_bench,
    legend_name: str = "tensornet_weak_legend.png",
):
    component_colors = ["#090446", "#F4B942", "#3FA7A3", "#B8D8D8", "#D81B60"]
    label_map = {
        "qft": "QFT",
        "vqe": "VQE",
        "ghz": "GHZ",
        "max_ent": "Maximum \nentanglement",
        "lr": "Long range \nentanglement",
    }
    if not benches:
        return None, {}

    first_wp = weak_points_by_bench.get(benches[0], [])
    x_positions = list(range(len(first_wp)))
    gpus = WEAK_GPUS[: len(first_wp)]
    x_labels = [str(g) for g in gpus]

    vals_by_bench = {}
    all_vals = []
    for bench in benches:
        weak_points = weak_points_by_bench.get(bench, [])
        if not weak_points:
            continue
        vals = []
        for q, n, _ in weak_points:
            vals.append(tensornet.get(bench, {}).get(n, {}).get(q, math.nan))
        vals_by_bench[bench] = vals
        all_vals.extend([v for v in vals if v is not None and not math.isnan(v) and v > 0])

    if not all_vals:
        return None, vals_by_bench

    plt.figure(figsize=(9, 4.0), dpi=500)
    ordered_labels = ["qft", "vqe", "ghz", "lr", "max_ent"]
    plot_order = [b for b in ordered_labels if b in vals_by_bench]
    for i, bench in enumerate(plot_order):
        vals = vals_by_bench.get(bench)
        if not vals:
            continue
        color = component_colors[i % len(component_colors)]
        plt.plot(x_positions, vals, marker="o", linewidth=3, color=color, label=label_map.get(bench, bench))

    plt.xlabel("# GPUs", fontsize=FONT_SIZE)
    plt.ylabel("Runtime (s)", fontsize=FONT_SIZE)
    plt.xticks(x_positions, x_labels)
    plt.yscale("log")
    ax = plt.gca()
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE)
    ymin_pow = math.floor(math.log10(min(all_vals)))
    ymax_pow = math.ceil(math.log10(max(all_vals)))
    ymin = 10 ** ymin_pow
    ymax = 10 ** ymax_pow
    if ymin == ymax:
        ymin /= 10
        ymax *= 10
    plt.ylim(ymin, ymax)
    ax.yaxis.set_major_locator(FixedLocator([10 ** p for p in range(ymin_pow, ymax_pow + 1)]))
    plt.grid(True, alpha=0.3)

    suffix = "all" if len(benches) > 1 else benches[0]
    out_path = out_dir / f"tensornet_weak_{suffix}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=500)
    plt.close()

    fig_leg, ax_leg = plt.subplots(figsize=(2.2, 4.5))
    ax_leg.axis("off")
    handles = [
        Line2D(
            [0],
            [0],
            color=component_colors[i % len(component_colors)],
            marker="o",
            linestyle="-",
            label=label_map.get(b, b),
        )
        for i, b in enumerate(plot_order)
    ]
    if handles:
        fig_leg.legend(handles=handles, loc="center", ncol=7, fontsize=16)
        fig_leg.savefig(out_dir / legend_name, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig_leg)
    return out_path, vals_by_bench


def plot_tensornet_strong_all(
    benches,
    tensornet,
    out_dir: Path,
    target_q_by_bench,
    legend_name: str = "tensornet_strong_legend.png",
):
    component_colors = ["#090446", "#F4B942", "#3FA7A3", "#B8D8D8", "#D81B60"]
    label_map = {
        "qft": "QFT",
        "vqe": "VQE",
        "ghz": "GHZ",
        "max_ent": "Maximum entanglement",
        "lr": "Long range entanglement",
    }
    vals_by_bench = {}
    all_vals = []
    for bench in benches:
        target_q = target_q_by_bench.get(bench)
        if target_q is None:
            continue
        vals = values_for_q(tensornet, bench, target_q)
        vals_by_bench[bench] = vals
        all_vals.extend([v for v in vals if v is not None and not math.isnan(v) and v > 0])

    if not all_vals:
        return None, vals_by_bench

    plt.figure(figsize=(9, 4.0), dpi=500)
    ordered_labels = ["qft", "vqe", "ghz", "lr", "max_ent"]
    plot_order = [b for b in ordered_labels if b in vals_by_bench]
    for i, bench in enumerate(plot_order):
        vals = vals_by_bench.get(bench)
        if not vals:
            continue
        color = component_colors[i % len(component_colors)]
        plt.plot(NODES, vals, marker="o", linewidth=3, color=color, label=label_map.get(bench, bench))

    plt.xlabel("# Nodes", fontsize=FONT_SIZE)
    plt.ylabel("Runtime (s)", fontsize=FONT_SIZE)
    plt.xticks(NODES)
    plt.yscale("log")
    ax = plt.gca()
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE)
    ymin_pow = math.floor(math.log10(min(all_vals)))
    ymax_pow = math.ceil(math.log10(max(all_vals)))
    ymin = 10 ** ymin_pow
    ymax = 10 ** ymax_pow
    if ymin == ymax:
        ymin /= 10
        ymax *= 10
    plt.ylim(ymin, ymax)
    ax.yaxis.set_major_locator(FixedLocator([10 ** p for p in range(ymin_pow, ymax_pow + 1)]))
    plt.grid(True, alpha=0.3)

    out_path = out_dir / "tensornet_strong_all.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=500)
    plt.close()

    fig_leg, ax_leg = plt.subplots(figsize=(2.2, 4.5))
    ax_leg.axis("off")
    handles = [
        Line2D(
            [0],
            [0],
            color=component_colors[i % len(component_colors)],
            marker="o",
            linestyle="-",
            label=label_map.get(b, b),
        )
        for i, b in enumerate(plot_order)
    ]
    if handles:
        fig_leg.legend(handles=handles, loc="center", fontsize=12)
        fig_leg.savefig(out_dir / legend_name, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig_leg)
    return out_path, vals_by_bench


def main():
    tensornet = load_tensornet()
    out_dir = REPO_ROOT / "figures" / "tensornet"
    out_dir.mkdir(parents=True, exist_ok=True)

    benches_all = TN_BENCHMARKS + ["max_ent"]

    tn_weak_points = {}
    for bench in TN_BENCHMARKS:
        common_qs = common_qubits(tensornet, bench)
        if len(common_qs) < 4:
            print(f"Skipping TensorNetwork weak plot for {bench}: need >= 4 common qubits across nodes.")
            continue
        weak_qs = common_qs[-4:]
        tn_weak_points[bench] = [(q, n, f"{q}q/{n}n") for q, n in zip(weak_qs, NODES)]

    tn_weak_points["max_ent"] = [
        (23, 1, "23q/1n"),
        (24, 2, "24q/2n"),
        (25, 4, "25q/4n"),
        (26, 8, "26q/8n"),
    ]

    weak_path, weak_vals = plot_tensornet_weak(
        benches_all,
        tensornet,
        out_dir,
        tn_weak_points,
        legend_name="tensornet_weak_legend.png",
    )
    if weak_path is None:
        print("Skipping TensorNetwork weak plot: no data for weak-scaling points.")
    else:
        print(f"Saved TensorNetwork weak (all): {weak_path}")
        for bench, vals in weak_vals.items():
            wp = tn_weak_points.get(bench, [])
            labels = ", ".join(f"{q}/{n}" for q, n, _ in wp)
            print(f"  TensorNetwork {bench} ({labels}): {vals}")

    target_q_by_bench = {bench: 34 for bench in TN_BENCHMARKS}
    target_q_by_bench["max_ent"] = 26

    strong_path, strong_vals = plot_tensornet_strong_all(
        benches_all,
        tensornet,
        out_dir,
        target_q_by_bench,
        legend_name="tensornet_strong_legend.png",
    )
    if strong_path is None:
        print("Skipping TensorNetwork strong plot: no data for combined strong-scaling points.")
    else:
        print(f"Saved TensorNetwork strong (all): {strong_path}")
        for bench, vals in strong_vals.items():
            print(f"  TensorNetwork {bench} @ {target_q_by_bench[bench]}q: {vals}")


if __name__ == "__main__":
    main()
