#!/bin/bash

ACCOUNT="[ACCOUNT]"
QOS="regular"
CONSTRAINT="gpu"
GPUS_PER_TASK=1
GPUS_PER_NODE=4

REGISTRY="nvcr.io/nvidia"
IMAGE_NAME="cuquantum-appliance"
IMAGE_TAG="24.03-cuda11.8.0-devel-ubuntu20.04-x86_64"

NUM_GPUS=$((${GPUS_PER_NODE}*${NUM_NODES}))

export MPICH_GPU_SUPPORT_ENABLED=1

# Benchmarks (filenames inside benchmarks/)
BENCHMARKS=("qft ghz")

N_WARMUP=3
N_RUNS=10

for BENCH in "${BENCHMARKS[@]}"; do
  SCRIPT="benchmarks/${BENCH}.py"
  if [[ "$BENCH" == "quantum_teleportation" ]]; then
    QUBITS=(33) 
    N_WARMUP=1
    N_RUNS=2
  elif [[ "$BENCH" == "shor" ]]; then
    QUBITS=(34)
    N_RUNS=3
    N_WARMUP=1
  else
    QUBITS=(34 35)
  fi

   if [[ ! -f "$SCRIPT" ]]; then
    echo "Warning: $SCRIPT not found, skipping..."
    continue
  fi

  if [[ ! -f "$SCRIPT" ]]; then
    echo "Warning: $SCRIPT not found, skipping..."
    continue
  fi

  for Q in "${QUBITS[@]}"; do
    echo "========================================"
    echo "Benchmark: $BENCH | Qubits: $Q"
    echo "========================================"

    OUTDIR="perf_summary${NUM_NODES}/${BENCH}/q${Q}"
    mkdir -p "$OUTDIR"

    # -------- warmup runs --------
    for ((i=1; i<=N_WARMUP; i++)); do
      echo "[Warmup $i/$N_WARMUP] $BENCH (q=$Q)"
      export NQUBITS=$Q
      srun --account=${ACCOUNT} \
        --qos=${QOS} \
        --constraint=${CONSTRAINT} \
        --nodes=${NUM_NODES} \
        --gpus-per-node=${GPUS_PER_NODE} \
        --gpus-per-task=${GPUS_PER_TASK} \
        --cpu-bind=cores \
        --gpu-bind=none \
        --ntasks=${NUM_GPUS} \
        --gpus=${NUM_GPUS} \
        --error="shor_err.out" \
        --output="${OUTDIR}/run_${i}.out" \
        shifter --image="nvcr.io/nvidia/cuquantum-appliance:24.03-cuda11.8.0-devel-ubuntu20.04-x86_64" \
        --module=cuda-mpich \
        python -u "$SCRIPT"
    
    done

    # -------- timed runs --------
    for ((i=1; i<=N_RUNS; i++)); do
      echo "[Run $i/$N_RUNS] $BENCH (q=$Q)"
      export NQUBITS=$Q
      srun --account=${ACCOUNT} \
        --qos=${QOS} \
        --constraint=${CONSTRAINT} \
        --nodes=${NUM_NODES} \
        --gpus-per-node=${GPUS_PER_NODE} \
        --gpus-per-task=${GPUS_PER_TASK} \
        --cpu-bind=cores \
        --gpu-bind=none \
        --ntasks=${NUM_GPUS} \
        --gpus=${NUM_GPUS} \
        --output="${OUTDIR}/run_${i}.out" \
        shifter --image="nvcr.io/nvidia/cuquantum-appliance:24.03-cuda11.8.0-devel-ubuntu20.04-x86_64" \
        --volume=/perf_bin:/scratch \
        --module=cuda-mpich \
        /scratch/ld-linux-x86-64.so.2 \
        --library-path /scratch \
        /scratch/perf record -F 49 -e cpu-clock -g --call-graph dwarf -o ${OUTDIR}/perf.data.${i} \
        python -u "$SCRIPT"
  
    done

  done
done