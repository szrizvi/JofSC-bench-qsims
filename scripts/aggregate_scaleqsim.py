#!/usr/bin/env python3
import csv
import re
from pathlib import Path
from typing import List, Optional, Tuple, Union


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
OUTPUT_ROOT = REPO_ROOT / "data" / "full_statevector_data"
INPUT_ROOT = Path.cwd() / "scaleqsim_repeats"

SIMU_RE = re.compile(r"simu time is\s+([0-9]*\.?[0-9]+)\s+seconds\.")


def parse_max_simu_time(run_path: Path) -> Optional[float]:
    max_val = None
    with run_path.open("r") as f:
        for line in f:
            match = SIMU_RE.search(line)
            if not match:
                continue
            try:
                val = float(match.group(1))
            except ValueError:
                continue
            if max_val is None or val > max_val:
                max_val = val
    return max_val


def write_summary_csv(
    out_path: Path,
    rows: List[Tuple[Union[int, str], float]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["qubits", "avg_simu_time_seconds"])
        for qubits, avg_simu_time in rows:
            writer.writerow([qubits, avg_simu_time])

    print(f"Wrote {out_path}")


def summarize_repeat_runs(input_root: Path, output_root: Path) -> None:
    if not input_root.exists():
        print(f"Missing {input_root}")
        return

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
        out_dir = output_root / f"{node_count}node_scaleqsim"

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

                vals = []
                for run_file in run_files:
                    val = parse_max_simu_time(run_file)
                    if val is None:
                        print(f"Skipping {run_file} (no simu time)")
                        continue
                    vals.append(val)

                if not vals:
                    continue

                try:
                    nqubits = int(qdir.name[1:])
                except ValueError:
                    nqubits = qdir.name

                avg = sum(vals) / len(vals)
                rows.append((nqubits, avg))

            if not rows:
                print(f"Skipping {bench_dir} (no usable run data)")
                continue

            out_path = out_dir / f"{bench_dir.name}.csv"
            write_summary_csv(out_path, rows)


def main() -> None:
    summarize_repeat_runs(INPUT_ROOT, OUTPUT_ROOT)


if __name__ == "__main__":
    main()
