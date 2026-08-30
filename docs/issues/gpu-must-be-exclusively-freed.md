# The GPU must be exclusively freed before R2

## Current state

The RTX PRO 6000 has **94,048 MiB of 97,887 MiB in use** by other workloads:

| PID | Process | VRAM |
|---|---|---|
| 5099 | `VLLM::EngineCore` | 60,194 MiB |
| 542155 | `vLLM-Omni::DiffusionWorker-0` | 21,624 MiB |
| 8127 | `python3` | 5,188 MiB |
| 554671 | `vllm-omni` python | 3,278 MiB |
| 6260 | `VLLM::EngineCore` | 1,350 MiB |
| 8161 / 8128 | `python3` | 1,266 / 828 MiB |
| 2353 / 2597 | Xorg + gnome-shell | 236 MiB |

## Impact

R2 (bf16 model load, ~56 GB resident) and R3 (peak-VRAM measurement) cannot run until the card is
free. R0, R1, R4 and the data/licensing work do not need the GPU and proceed in parallel.

## Status

**Not a blocker — the user has confirmed they will release the memory when we are ready to start.**
Recorded here so it appears on the R6 gate checklist rather than being discovered at load time.

Note that the desktop session (Xorg + gnome-shell, ~236 MiB) can stay; it is noise at this scale.
