#!/usr/bin/env python3
import csv
from pathlib import Path
from typing import List, Optional, Tuple, Union


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
OUTPUT_ROOT = REPO_ROOT / "data" / "full_statevector_data"


def parse_max_simulation(run_path: Path) -> Optional[float]:
    max_sim = None
    sim_idx = None

    with run_path.open("r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            if sim_idx is None and "simulation" in row:
                sim_idx = row.index("simulation")
                continue
            if sim_idx is None:
                continue

            try:
                float(row[0])
            except (ValueError, IndexError):
                continue

            if sim_idx >= len(row):
                continue

            try:
                val = float(row[sim_idx])
            except ValueError:
                continue

            if max_sim is None or val > max_sim:
                max_sim = val

    return max_sim


def write_summary_csv(
    out_path: Path,
    rows: List[Tuple[Union[int, str], float]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["nqubits", "avg_simulation"])
        for nqubits, avg_sim in rows:
            writer.writerow([nqubits, avg_sim])

    print(f"Wrote {out_path}")


def summarize_repeat_runs(input_root: Path, output_root: Path) -> None:
    node_dirs = sorted(
        [p for p in input_root.iterdir() if p.is_dir() and p.name.startswith("repeat_runs")]
    )

    if not node_dirs:
        print(f"No repeat_runs* directories found in {input_root}")
        return

    for node_dir in node_dirs:
        suffix = node_dir.name.removeprefix("repeat_runs")
        try:
            node_count = int(suffix)
        except ValueError:
            print(f"Skipping {node_dir} (cannot parse node count)")
            continue

        bench_dirs = sorted([p for p in node_dir.iterdir() if p.is_dir()])
        out_dir = output_root / f"{node_count}node_cusvaer"

        for bench_dir in bench_dirs:
            qubit_dirs = sorted(
                [p for p in bench_dir.iterdir() if p.is_dir() and p.name.startswith("q")],
                key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else p.name,
            )

            rows = []
            for qdir in qubit_dirs:
                run_files = sorted(qdir.glob("run_*.out"))
                if not run_files:
                    continue

                run_max_values = []
                for run_file in run_files:
                    val = parse_max_simulation(run_file)
                    if val is None:
                        print(f"Skipping {run_file} (no simulation values)")
                        continue
                    run_max_values.append(val)

                if not run_max_values:
                    continue

                avg_sim = sum(run_max_values) / len(run_max_values)

                try:
                    nqubits = int(qdir.name[1:])
                except ValueError:
                    nqubits = qdir.name

                rows.append((nqubits, avg_sim))

            if not rows:
                print(f"Skipping {bench_dir} (no usable run data)")
                continue

            out_path = out_dir / f"{bench_dir.name}.csv"
            write_summary_csv(out_path, rows)


def main() -> None:
    summarize_repeat_runs(Path.cwd(), OUTPUT_ROOT)


if __name__ == "__main__":
    main()
