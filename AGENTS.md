# Repository Guidelines

Follow these notes to develop and benchmark the CUDA GEMM experiments kept in this repository.

## Project Structure & Module Organization
- Root CUDA kernels: `0-naive.cu`, `0-naive-otherway.cu`, `1-coascing_access.cu`, `2-shared-memory-tiling.cu`, ...; each implements a variant of hand-written matrix multiplication.
- `handwrite_kernel.py` builds a PyTorch extension from a selected kernel (defaults to `0-naive.cu`) and exposes `ModelNew` for inference.
- `comparing_ref.py` benchmarks the reference PyTorch matmul and the custom kernel. Adjust `N` inside the file for matrix sizes.
- `ncu-log/` stores past profiler outputs; keep new runs here for traceability. Treat `__pycache__/` as disposable.

## Build, Test, and Development Commands
- Build and load a kernel (uses CUDA + PyTorch C++ extensions):
  - `python handwrite_kernel.py [path/to/kernel.cu]`
- Run the comparison benchmark (auto-selects CPU/GPU based on availability):
  - `python comparing_ref.py`
- Change GPU target when building: `TORCH_CUDA_ARCH_LIST=8.0 python handwrite_kernel.py`.
Ensure the CUDA toolkit and a CUDA-enabled PyTorch are installed; activate your venv before running.

## Coding Style & Naming Conventions
- Python: 4-space indents, type hints where possible, `snake_case` names, concise module-level constants. Favor `torch.inference_mode()` for eval paths.
- CUDA/C++: match existing spacing, keep kernel names descriptive, and mirror the numbered filename pattern when adding variants.
- Logging: prefer small, direct `print` statements for kernel selection and timing; avoid noisy logs in tight loops.

## Testing Guidelines
- Primary check is the benchmark script: verify both correctness and latency deltas after kernel changes.
- Add lightweight assertions comparing outputs between `Model` and `ModelNew` when modifying kernels; start with small matrices (e.g., 64×64) before larger runs.
- Keep profiler outputs (`ncu --set full python comparing_ref.py`) under `ncu-log/` with timestamped filenames.

## Commit & Pull Request Guidelines
- Use short, imperative commit messages (e.g., `add tiled kernel`, `tune block size`). Group related kernel and Python changes together.
- Pull requests should describe the kernel variant, expected performance impact, test matrix sizes used, and any profiler highlights. Include commands executed and GPU model/driver info.


## System Rules
- ** Using **chinese** to reply, no matter what language user used, except for specific english word**
 
