#!/bin/bash

set -euo pipefail

PERF_BIN="/path/to/perf"
OUTPUT_DIR_NAME="perf_dso_reports"

if [[ ! -x "$PERF_BIN" ]]; then
  echo "Error: perf binary not found or not executable: $PERF_BIN"
  exit 1
fi

ROOT_DIR="${1:-.}"
DEST_ROOT="${2:-$ROOT_DIR}"

if [[ ! -d "$ROOT_DIR" ]]; then
  echo "Error: directory not found: $ROOT_DIR"
  exit 1
fi

mkdir -p "$DEST_ROOT"

find "$ROOT_DIR" -type f -name 'perf.data.*' -print0 | while IFS= read -r -d '' input_file; do
  qubit_dir="$(dirname "$input_file")"
  rel_dir="${qubit_dir#$ROOT_DIR/}"
  output_dir="${DEST_ROOT}/${rel_dir}/${OUTPUT_DIR_NAME}"
  input_base="$(basename "$input_file")"
  run_suffix="${input_base#perf.data.}"
  output_file="${output_dir}/perf_report_run${run_suffix}.txt"

  mkdir -p "$output_dir"
  echo "Writing $output_file"
  "$PERF_BIN" report -i "$input_file" --stdio --sort dso > "$output_file"
done
