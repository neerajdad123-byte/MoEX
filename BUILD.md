# MoEx — BUILD (native Windows 11)

> ⚠️ The engine was written and committed but **NOT compiled in the dev
> sandbox** (no MSVC `cl` on PATH there). You build on your
> Windows box. Paste any errors back and we fix from real output.

## Prereqs (one-time)
1. **Visual Studio 2022** with "Desktop development with C++" workload
   (gives `cl.exe` / MSVC v143). Community edition is fine.
2. **CUDA Toolkit 12.x** (gives `nvcc`). Install the version matching
   your driver. Check: `nvcc --version`.
3. **CMake 3.28+**: `cmake --version`.

Verify all three from a **x64 Native Tools Command Prompt** (not plain
PowerShell — it must find `cl`):
```
cl      # should print Microsoft (R) C/C++ Optimizing Compiler
nvcc --version
cmake --version
```

## Configure + build
```
git clone https://github.com/neerajdad123-byte/MoEX.git
cd MoEX
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release
```
- `89` = RTX 40xx. **Change to your GPU:**
  `75`=T4, `86`=RTX 30xx, `89`=RTX 40xx, `90`=H100.
  Wrong arch → kernels won't launch (`no kernel image available`).

## Run the ceiling harness
```
python download_model.py          # ~17.35 GiB, resumable
.\build\Release\moex.exe Qwen_Qwen3-30B-A3B-Q4_K_M.gguf 5G 100
#   args: <model> <vram_budget> <n_tokens>
#   prints tok/s, prefetch/stall/hit counts, DMA bytes
```
**Target:** 40+ tok/s on the 100%-oracle ceiling proves the
offload math is fast enough. Below that → a kernel/launch bug, not
a predictor issue (oracle = perfect predictor, zero miss).

## Common pitfalls (fix before asking)
| Symptom | Cause | Fix |
|---|---|---|
| `'cl' is not recognized` | not in Native Tools prompt | open **x64 Native Tools Command Prompt for VS 2022** |
| `no kernel image available` | wrong CUDA arch | set `-DCMAKE_CUDA_ARCHITECTURES` to your GPU |
| `fatal error: cuda_runtime.h` | CUDA not on include path | run from Native Tools prompt (CUDA vars set) |
| link error `LNK2019 unresolved cuda*` | host/CUDA runtime mismatch | ensure CUDA toolkit ≥ 12.x matches driver |
| model prints `too small` | download truncated | re-run `download_model.py` (resumes from `.part`) |
| build ok but 0 tok/s / hang | VRAM arena sized wrong for your card | lower the `5G` budget arg, check `nvidia-smi` |

## What "done" means
- `moex.exe` compiles clean (0 errors, ignore CRLF/warning noise).
- Harness prints a tok/s number (even if below 40 — that's a tuning
  issue, not a build failure).
- If <40 tok/s: likely a kernel bug (e.g. the grouped-GEMM
  index math in `src/moex_cuda/kernels.cu`). Paste output.
