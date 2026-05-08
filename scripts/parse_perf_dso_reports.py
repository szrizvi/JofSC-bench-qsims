#!/usr/bin/env python3
"""Aggregate MPI/PMI2 and NCCL percentages from perf DSO reports."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "simulator_csvs" / "reports"

RUN_RE = re.compile(r"^perf_report_run(?P<run>\d+)(?P<old>\.old)?\.txt$")
DSO_LINE_RE = re.compile(
    r"^\s*(?P<children>\d+(?:\.\d+)?)%\s+(?P<self>\d+(?:\.\d+)?)%\s+(?P<dso>\S.*\S)\s*$"
)


@dataclass
class RunResult:
    nodes: int
    benchmark: str
    qubits: int
    mpi_pmi2_pct: float
    nccl_pct: float


def simulator_and_nodes_for_root(root: Path) -> tuple[str, int] | None:
    if root.name.startswith("perf_data_"):
        try:
            return "scaleqsim", int(root.name.removeprefix("perf_data_"))
        except ValueError:
            return None
    if root.name.startswith("perf_summary"):
        try:
            return "cusvaer", int(root.name.removeprefix("perf_summary"))
        except ValueError:
            return None
    return None


def is_valid_report(path: Path) -> bool:
    has_samples = False
    has_header = False
    has_row = False

    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("# Samples:"):
            has_samples = True
        if "Shared Object" in line:
            has_header = True
        if DSO_LINE_RE.match(line):
            has_row = True
            break

    return has_samples and has_header and has_row


def parse_percentages(path: Path) -> tuple[float, float]:
    mpi_pmi2_pct = 0.0
    nccl_pct = 0.0

    for line in path.read_text(errors="replace").splitlines():
        match = DSO_LINE_RE.match(line)
        if not match:
            continue

        children_pct = float(match.group("children"))
        dso = match.group("dso").strip().lower()

        if dso.startswith("libmpi.so") or dso.startswith("libpmi2.so"):
            mpi_pmi2_pct += children_pct
        elif dso.startswith("libnccl.so"):
            nccl_pct += children_pct

    return mpi_pmi2_pct, nccl_pct


def candidate_reports(report_dir: Path) -> list[Path]:
    normal_valid: list[Path] = []
    old_valid: list[Path] = []

    for path in sorted(report_dir.iterdir()):
        match = RUN_RE.match(path.name)
        if not match or not path.is_file():
            continue
        if not is_valid_report(path):
            continue
        if match.group("old"):
            old_valid.append(path)
        else:
            normal_valid.append(path)

    return normal_valid if normal_valid else old_valid


def collect_results() -> dict[str, list[RunResult]]:
    results: dict[tuple[str, int], list[RunResult]] = defaultdict(list)

    for root in sorted(ROOT.iterdir()):
        simulator_and_nodes = simulator_and_nodes_for_root(root)
        if simulator_and_nodes is None or not root.is_dir():
            continue
        simulator, nodes = simulator_and_nodes

        for report_dir in root.glob("*/*/perf_dso_reports"):
            benchmark = report_dir.parent.parent.name
            qubit_dir = report_dir.parent.name
            if not qubit_dir.startswith("q"):
                continue

            try:
                qubits = int(qubit_dir[1:])
            except ValueError:
                continue

            for report_path in candidate_reports(report_dir):
                mpi_pmi2_pct, nccl_pct = parse_percentages(report_path)
                results[(simulator, nodes)].append(
                    RunResult(
                        nodes=nodes,
                        benchmark=benchmark,
                        qubits=qubits,
                        mpi_pmi2_pct=mpi_pmi2_pct,
                        nccl_pct=nccl_pct,
                    )
                )

    return results


def write_csv(simulator: str, nodes: int, runs: list[RunResult]) -> Path:
    grouped: dict[tuple[str, int], list[RunResult]] = defaultdict(list)
    for run in runs:
        grouped[(run.benchmark, run.qubits)].append(run)

    output_path = OUTPUT_DIR / f"{simulator}_{nodes}nodes_perf_dso_summary.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "benchmark",
                "number of qubits",
                "% time spent for libmpi / pmi2",
                "% time spent for libnccl"
            ]
        )

        for benchmark, qubits in sorted(grouped, key=lambda item: (item[0], item[1])):
            grouped_runs = grouped[(benchmark, qubits)]
            run_count = len(grouped_runs)
            avg_mpi_pmi2 = sum(run.mpi_pmi2_pct for run in grouped_runs) / run_count
            avg_nccl = sum(run.nccl_pct for run in grouped_runs) / run_count
            writer.writerow(
                [
                    benchmark,
                    qubits,
                    f"{avg_mpi_pmi2:.2f}",
                    f"{avg_nccl:.2f}",
                    run_count,
                ]
            )

    return output_path


def main() -> int:
    results = collect_results()
    for simulator, nodes in sorted(results):
        write_csv(simulator, nodes, results[(simulator, nodes)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
