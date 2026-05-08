#!/bin/bash

BENCHMARKS=("qft" "long_range_entanglement")
QUBITS=(34 35 36 37)
NUM_NODES=$1
N_WARMUP=3
N_RUNS=10

for BENCH in "${BENCHMARKS[@]}"; do
  SCRIPT="${BENCH}.py"

  if [[ ! -f "$SCRIPT" ]]; then
    echo "Warning: $SCRIPT not found, skipping..."
    continue
  fi

  for Q in "${QUBITS[@]}"; do
    
    echo "========================================"
    echo "Benchmark: $BENCH | Qubits: $Q"
    echo "========================================"

    OUTDIR="perf_data_${NUM_NODES}/${BENCH}/q${Q}"
    mkdir -p "$OUTDIR"

    # -------- Warmup runs --------
    for ((i=1; i<=N_WARMUP; i++)); do
      echo "[Warmup $i/$N_WARMUP] $BENCH (q=$Q)"
      NQUBITS=$Q srun -N ${NUM_NODES} --ntasks=${NUM_NODES} --gpus-per-node=4 --mpi=pmi2 \
        python -u "$SCRIPT" \
        > "${OUTDIR}/warmup_${i}.out" 2>&1
    done

    # -------- Timed runs --------
    for ((i=1; i<=N_RUNS; i++)); do
      echo "[Run $i/$N_RUNS] $BENCH (q=$Q)"
      NQUBITS=$Q srun -N ${NUM_NODES} --ntasks=${NUM_NODES} --gpus-per-node=4 --mpi=pmi2 \
      perf record -F 49 -e cpu-clock -g --call-graph dwarf -o "${OUTDIR}/perf.data.${i}" \
       /global/common/software/nersc/pe/conda-envs/24.1.0/python-3.9/nersc-python/bin/python -u "$SCRIPT" \
        > "${OUTDIR}/run_${i}.out" 2>&1
    done

  done
done
