# Benchmarking Tensor Network and State Vector Quantum Circuit Simulation on GPU-Accelerated HPC Systems 

## Overview
This repository includes scripts and code for the quantum circuits that were benchmarked for this study. All figures, scripts to generate the figures and aggregate data, and data is also included.

## Hardware Requirements
Benchmarks were performed with up to 8 nodes of four A100-40GB GPUs on Perlmutter. 

## Setup

### cusvaer

Used `cusvaer_qsims.sh` to run all benchmarks together. 
```
module load PrgEnv-nvidia cray-mpich cudatoolkit craype-accel-nvidia80 conda

export MPICH_GPU_SUPPORT_ENABLED=1
conda activate conda_env

export PYTHONPATH=$CONDA_PREFIX:python3.10/site-packages:/

export MPI_HOME=$CONDA_PREFIX
export PATH=$MPI_HOME/bin:$PATH
export LD_LIBRARY_PATH=$MPI_HOME/lib:$LD_LIBRARY_PATH
export MPICH_GPU_SUPPORT_ENABLED=1

export CUDA_VISIBLE_DEVICES=0,1,2,3
```

### cuTensorNet

Used the cuquauntum benchmarks suite to run benchmarks.

```
module load PrgEnv-nvidia cray-mpich cudatoolkit/12.2 craype-accel-nvidia80 libfabric conda

conda activate conda_env

export LD_PRELOAD=/opt/cray/pe/mpich/9.0.1/gtl/lib/libmpi_gtl_cuda.so:/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2/lib64/libcudart.so

export MPICH_GPU_SUPPORT_ENABLED=1
export CUDA_VISIBLE_DEVICES=0,1,2,3

export LD_LIBRARY_PATH=/opt/cray/pe/mpich/9.0.1/ofi/gnu/12.3/lib-abi-mpich:/opt/cray/libfabric/1.22.0/lib64:/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/math_libs/12.2/lib64:/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2/extras/CUPTI/lib64:/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2/extras/Debugger/lib64:/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2/nvvm/lib64:/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2/lib64:/opt/cray/pe/mpich/9.0.1/ofi/nvidia/23.3/lib-abi-mpich/lib:/opt/cray/libfabric/1.22.0/lib64n/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/math_libs/12.2/lib64n/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2/extras/CUPTI/lib64n/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2/extras/Debugger/lib64n/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2/nvvm/lib64n/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2/lib64n/opt/nvidia/hpc_sdk/Linux_x86_64/24.5/compilers/libn/global/common/software/nersc9/darshan/default/libn/opt/cray/pe/papi/7.1.0.2/lib64

export PYTHONPATH=$CONDA_PREFIX:python3.10/site-packages:/

# run benchmarks:
cuquantum-benchmarks circuit --frontend qiskit --backend cutn --benchmark $1 --nqubits $i --ngpus 1 --nodes 1
```


### ScaleQsim 
Setup according to instructions at https://github.com/Bigdata-HPC-Lab/ScaleQsim. Used script `scaleqsim_qsims.sh`


