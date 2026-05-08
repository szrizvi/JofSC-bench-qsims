#!/usr/bin/env python3
from pathlib import Path
import csv
import math
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, NullLocator, NullFormatter, FixedLocator


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_ROOT = REPO_ROOT / "data" / "full_statevector_data"
NODES = [1, 2, 4, 8]
BENCHMARKS = [
    "qft",
    "ghz",
    "regular_entanglement",
    "long_range_entanglement",
    "vqe",
]

# Strong-scaling target. If not present for a benchmark across nodes, we fall back
# to the maximum common qubit count across nodes for that benchmark.
TARGET_Q = 34

# Weak-scaling points. These are used if available.
WEAK_POINTS = [
    (34, 1, "34q/1n"),
    (35, 2, "35q/2n"),
    (36, 4, "36q/4n"),
    (37, 8, "37q/8n"),
]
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


def load_cusvaer_repeats(root: Path):
    out = {b: {n: {} for n in NODES} for b in BENCHMARKS}
    for n in NODES:
        node_dir = root / f"{n}node_cusvaer"
        if not node_dir.exists():
            continue
        for bench in BENCHMARKS:
            path = node_dir / f"{bench}.csv"
            if not path.exists():
                continue
            for row in read_csv_rows(path):
                q = to_float(row.get("nqubits"))
                rt = to_float(row.get("avg_simulation"))
                if q is None or rt is None:
                    continue
                out[bench][n][int(q)] = rt
    return out


def load_scaleqsim_repeats(root: Path):
    out = {b: {n: {} for n in NODES} for b in BENCHMARKS}
    for n in NODES:
        node_dir = root / f"{n}node_scaleqsim"
        if not node_dir.exists():
            continue
        for bench in BENCHMARKS:
            path = node_dir / f"{bench}.csv"
            if not path.exists():
                continue
            for row in read_csv_rows(path):
                q = to_float(row.get("qubits") or row.get("num_qubits") or row.get("nqubits"))
                rt = to_float(row.get("avg_simu_time_seconds") or row.get("simu_time") or row.get("avg_simulation"))
                if q is None or rt is None:
                    continue
                out[bench][n][int(q)] = rt
    return out


def common_qubits(data, bench):
    sets = []
    for n in NODES:
        qset = set(data.get(bench, {}).get(n, {}).keys())
        if qset:
            sets.append(qset)
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def values_for_q(data, bench, q):
    vals = []
    for n in NODES:
        v = data.get(bench, {}).get(n, {}).get(q)
        vals.append(v if v is not None else math.nan)
    return vals


def plot_strong(bench, cusvaer, scaleqsim, out_dir: Path):
    q = TARGET_Q
    c_vals = values_for_q(cusvaer, bench, q)
    s_vals = values_for_q(scaleqsim, bench, q)
    all_vals = [
        v for v in c_vals + s_vals if v is not None and not math.isnan(v) and v > 0
    ]

    if not all_vals:
        common = common_qubits(cusvaer, bench)
        if not common:
            return None, None
        q = max(common)
        c_vals = values_for_q(cusvaer, bench, q)
        s_vals = values_for_q(scaleqsim, bench, q)
        all_vals = [
            v for v in c_vals + s_vals if v is not None and not math.isnan(v) and v > 0
        ]
        if not all_vals:
            return None, None

    plt.figure(figsize=(4, 4.0), dpi=800)
    plt.plot(NODES, s_vals, marker="o", linewidth=3, label="ScaleQSim", color="#090446")
    plt.plot(NODES, c_vals, marker="o", linewidth=3, label="cusvaer", color="#F4B942")
    plt.xticks(NODES)
    plt.xlabel("# Nodes", fontsize=FONT_SIZE)
    plt.ylabel("Runtime (s)", fontsize=FONT_SIZE)
    plt.yscale("log")
    ax = plt.gca()
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE)
    if all_vals:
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
    out_path = out_dir / f"scaleqsim_vs_cusvaer_strong_{bench}_{q}q.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=500)
    plt.close()
    return out_path, q, s_vals, c_vals


def plot_weak(bench, cusvaer, scaleqsim, out_dir: Path):
    x_positions = list(range(len(WEAK_POINTS)))
    x_labels = [f"{g}\n({q})" for g, (q, _, _) in zip(WEAK_GPUS, WEAK_POINTS)]
    c_vals = []
    s_vals = []
    for q, n, _ in WEAK_POINTS:
        c_vals.append(cusvaer.get(bench, {}).get(n, {}).get(q, math.nan))
        s_vals.append(scaleqsim.get(bench, {}).get(n, {}).get(q, math.nan))

    all_vals = [
        v for v in c_vals + s_vals if v is not None and not math.isnan(v) and v > 0
    ]
    if not all_vals:
        return None

    plt.figure(figsize=(4, 4.0), dpi=800)
    plt.plot(x_positions, s_vals, marker="o", linewidth=3, label="ScaleQSim", color="#090446")
    plt.plot(x_positions, c_vals, marker="o", linewidth=3, label="cusvaer", color="#F4B942")
    plt.xlabel("# GPUs (# Qubits)", fontsize=FONT_SIZE)
    plt.ylabel("Runtime (s)", fontsize=FONT_SIZE)
    plt.xticks(x_positions, x_labels)
    plt.yscale("log")
    ax = plt.gca()
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE)
    if all_vals:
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
    out_path = out_dir / f"scaleqsim_vs_cusvaer_weak_{bench}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=500)
    plt.close()
    return out_path, s_vals, c_vals


def main():
    out_dir = REPO_ROOT / "figures" / "statevector"
    out_dir.mkdir(parents=True, exist_ok=True)

    cusvaer = load_cusvaer_repeats(DATA_ROOT)
    scaleqsim = load_scaleqsim_repeats(DATA_ROOT)

    strong_results = []
    for bench in BENCHMARKS:
        out_path, q, s_vals, c_vals = plot_strong(bench, cusvaer, scaleqsim, out_dir)
        if out_path:
            strong_results.append((bench, out_path, q, s_vals, c_vals))

    weak_results = []
    for bench in BENCHMARKS:
        out_path, s_vals, c_vals = plot_weak(bench, cusvaer, scaleqsim, out_dir)
        if out_path:
            weak_results.append((bench, out_path, s_vals, c_vals))

    print("Saved strong-scaling plots:")
    for bench, out_path, q, s_vals, c_vals in strong_results:
        print(f"- {bench}: {out_path} (q={q})")
        print(f"  ScaleQSim (1,2,4,8): {s_vals}")
        print(f"  cuSVaer   (1,2,4,8): {c_vals}")

    print("Saved weak-scaling plots:")
    for bench, out_path, s_vals, c_vals in weak_results:
        print(f"- {bench}: {out_path}")
        print(f"  ScaleQSim (34/1,35/2,36/4,37/8): {s_vals}")
        print(f"  cuSVaer   (34/1,35/2,36/4,37/8): {c_vals}")


if __name__ == "__main__":
    main()
