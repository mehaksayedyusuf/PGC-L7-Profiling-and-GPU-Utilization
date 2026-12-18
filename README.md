# Experiment 7: Profiling and GPU Utilization

![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python)
![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-76B900?logo=nvidia)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4?logo=windows)
![Status](https://img.shields.io/badge/Status-Completed-success)

A PyTorch/CUDA experiment that profiles a batched GPU workload, identifies transfer/compute idle time, and compares a serial baseline with an overlapped implementation using pinned host memory, CUDA streams, and double buffering.


## Objective

- Capture CPU and CUDA activity with `torch.profiler`.
- Export Chrome trace JSON files for Perfetto.
- Identify GPU kernels, memory copies, and idle gaps.
- Compare pageable/blocking transfers against pinned/non-blocking transfers.
- Overlap host-to-device copies with computation using two CUDA streams and two device buffers.
- Check correctness using matching checksums.

## Repository structure

```text
PGC-L7-Profiling-and-GPU-Utilization/
├── src/
│   ├── gpu_workload.py   # Baseline and optimized workloads
│   └── analyze_trace.py  # Timeline/idle-gap analyzer
├── requirements.txt
├── .gitignore
└── README.md
```

## Environment

Tested target for this lab: Windows, Python 3.12+, NVIDIA GPU, and a CUDA-enabled PyTorch build. The lab workstation used for this exercise is an NVIDIA GeForce RTX 5060Ti with 16 GB VRAM.

The CUDA version printed by `nvidia-smi` is the maximum CUDA version supported by the installed driver; it is not necessarily the CUDA toolkit installed locally. PyTorch wheels bundle their CUDA runtime.

### 1. Clone and create a virtual environment (Windows PowerShell)

```powershell
git clone https://github.com/mehaksayedyusuf/PGC-L7-Profiling-and-GPU-Utilization.git
cd PGC-L7-Profiling-and-GPU-Utilization
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install CUDA-enabled PyTorch

Use the PyTorch installation selector at https://pytorch.org/get-started/locally/ and choose Windows, Pip, Python, and a CUDA build compatible with your NVIDIA driver.

The lab manual's example command is:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Then verify:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected'); print('PyTorch CUDA runtime:', torch.version.cuda)"
```

CUDA must report `True` before running the experiment.

## Run the experiment

Run commands from the repository root directory.

### Baseline

Open a second terminal and log GPU utilization:

```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
```

In the first terminal:

```powershell
python src/gpu_workload.py --mode baseline --profile
```

Stop the utilization logger with Ctrl+C after the workload finishes. The run writes `trace_baseline.json`.

### Analyze baseline

```powershell
python src/analyze_trace.py trace_baseline.json
```

### Optimized version

Start a second utilization logger:

```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
```

Then run:

```powershell
python src/gpu_workload.py --mode optimized --profile
```

Stop the logger with Ctrl+C. The run writes `trace_optimized.json`.

### Compare traces

```powershell
python src/analyze_trace.py trace_baseline.json trace_optimized.json
```

Open each trace at https://ui.perfetto.dev (Open trace file) and capture a screenshot of the GPU copy and kernel tracks.

## Workload options

Default settings follow the lab manual: 200 batches, 16,384 rows, 1,024 columns, and 3 GEMM repetitions per batch.

For a lower-memory or quicker trial:

```powershell
python src/gpu_workload.py --mode baseline --rows 8192 --batches 20 --profile
python src/gpu_workload.py --mode optimized --rows 8192 --batches 20 --profile
```

Useful options:

| Option | Default | Meaning |
|---|---:|---|
| `--mode` | Required | `baseline` or `optimized` |
| `--batches` | 200 | Number of workload batches |
| `--rows` | 16384 | Rows per input batch |
| `--cols` | 1024 | Columns per input batch |
| `--reps` | 3 | GEMM/elementwise repetitions |
| `--profile` | Off | Export a CUDA/CPU profiler trace |
| `--profile-batches` | 10 | Batches included in the profiler trace |

## What to inspect

- **Baseline:** host-to-device copy, kernels, and device-to-host copy execute serially. GPU compute can be idle during transfers.
- **Optimized:** pinned host memory enables asynchronous transfers. A copy stream prefetches the next batch while a compute stream processes the current batch.
- **Double buffering:** two device buffers allow one buffer to be processed while the other is filled.
- **CUDA events:** `copied` prevents compute from reading an unfilled buffer; `freed` prevents the copy stream from overwriting a buffer still being read by compute.
- **Correctness:** baseline and optimized checksums should match (allowing tiny floating-point differences).

## Kernel classification

Arithmetic intensity (AI) is FLOPs divided by bytes moved. Compare AI with the GPU ridge point:

`ridge point = peak FP32 FLOP/s ÷ peak memory bandwidth (bytes/s)`

| Operation | Lab-manual AI | Expected classification |
|---|---:|---|
| GEMM | ~249 FLOP/byte | Compute-bound on the manual's example GPU |
| ReLU | 0.125 FLOP/byte | Memory-bound |
| Multiply / add | 0.125 FLOP/byte | Memory-bound |
| Sum reduction | 0.25 FLOP/byte | Memory-bound |

These are lab-manual estimates. Actual classification depends on the GPU and workload size. The analyzer's kernel-name label is only a heuristic; use arithmetic intensity and hardware specifications for the report.

## Experimental results (user-provided lab observations)

The following values were supplied for the lab observation record. They are preserved as provided and have not been independently re-measured or verified from the local trace files in this repository.

| Measurement | Baseline | Optimized |
|---|---:|---:|
| GPU utilization | 17.2% | 38.1% |
| Kernel busy time | 6.53 ms | 6.57 ms |
| Copy busy time | 25.20 ms | 12.57 ms |
| Copy/kernel overlap | 0.00 ms | 5.26 ms |
| Idle gaps | 9 | 9 |
| Total idle-gap time | 24.96 ms | 4.60 ms |
| Profiled window | 37.92 ms | 17.22 ms |

### Derived comparison

| Derived metric | Result |
|---|---:|
| Profiled-window speedup (37.92 / 17.22) | 2.20x (approximately 2.22x as reported) |
| GPU utilization change | +20.9 percentage points |
| Copy busy-time reduction | 50.1% |
| Idle-gap-time reduction | 81.6% |

**Calculation note:** Using the supplied window values, 37.92 / 17.22 = 2.20x, not 2.22x. Using the supplied idle-gap values, (24.96 - 4.60) / 24.96 = 81.6%, not 79.7%. The table preserves the raw observations; derived percentages are recalculated here to keep the arithmetic consistent.

### Observation

Baseline execution with pageable host memory and blocking transfers recorded 17.2% GPU utilization and no copy/kernel overlap. The optimized run using pinned host memory, CUDA streams, and asynchronous transfers recorded 38.1% GPU utilization and 5.26 ms of copy/kernel overlap. Copy busy time decreased from 25.20 ms to 12.57 ms, while kernel busy time remained nearly unchanged (6.53 ms versus 6.57 ms). Total idle-gap time decreased from 24.96 ms to 4.60 ms.

These observations indicate that the optimization primarily improved transfer/computation scheduling and reduced GPU idle time, rather than reducing kernel execution time.


## Deliverables checklist

- [ ] Before timeline screenshot (baseline)
- [ ] After timeline screenshot (optimized)
- [ ] Baseline and optimized utilization logs
- [ ] Table comparing runtime, throughput, and utilization
- [ ] Kernel classification with AI calculations and GPU ridge point
- [ ] Bottlenecks, evidence, and fixes
- [ ] Viva-question answers

## Troubleshooting

- **CUDA unavailable:** verify the NVIDIA driver and install a CUDA-enabled PyTorch wheel.
- **CUDA out of memory:** reduce `--rows` to 8192 or 4096 and/or reduce `--batches`.
- **No kernels in trace / CUPTI error:** close other profilers and Python GPU sessions, then retry.
- **No visible copy/compute overlap:** Windows WDDM or GPU/driver concurrency limitations may restrict overlap; report the observed timeline rather than assuming it worked.
- **Optimized run is not faster:** confirm the copy type is pinned, close GPU-heavy apps, use a plugged-in high-performance power mode, and compare the traces.

## Viva questions

1. Define GPU utilization. Why can `nvidia-smi` show 100% even when the GPU is not fully efficient?
2. Why is pinned memory faster than pageable memory for host-to-device transfers?
3. Why does overlapping copy and compute need two streams, and why are two device buffers needed?
4. Define arithmetic intensity and ridge point. Is GEMM always compute-bound? What if the matrix is tiny?
5. Why can measured speedup be less than the theoretical limit?
6. Why must the checksums of the two versions match?

## Source

Based on the KLE Technological University lab manual, **Experiment 7: Profiling and GPU Utilization**. The implementation and measurements should be validated on the target workstation before submission.

**Repository:** https://github.com/mehaksayedyusuf/PGC-L7-Profiling-and-GPU-Utilization
