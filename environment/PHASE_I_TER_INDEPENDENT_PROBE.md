# Phase I-ter — independent CPU optimization probe

Date: 2026-11-30. This is a diagnostic in the ChatGPT analysis container, not the validated Work runtime.

## Environment and scope
Python 3.13.5, PyTorch 2.10.0+cpu; CPU quota equivalent to 4 vCPU. Original MIT neural model, Trainer._M_step_kernel and warm-up flow, Linear B Names corpus, seed 1234, batch size 500, original model hyperparameters. Compatibility shims for imports and NumPy ragged arrays; no substitute solver used, no E-step solver or full benchmark executed. The original MIT source was not edited.

All trials use torch.use_deterministic_algorithms(True), torch.set_num_threads(N), torch.set_num_interop_threads(1), PYTHONHASHSEED=0, OMP_NUM_THREADS=N, MKL_NUM_THREADS=N, OPENBLAS_NUM_THREADS=1, MKLDNN enabled.

| Threads | Trial 1 (s) | Trial 2 (s) | Mean (s) | Twin model/Adam/Torch RNG hashes |
|---|---:|---:|---:|---|
| 1 | 5.435630 | 5.110630 | 5.273130 | identical |
| 2 | 3.699068 | 3.365242 | 3.532155 | identical |
| 4 | 3.036942 | 2.871704 | 2.954323 | identical |

4 threads vs 1: 1.785x speedup, 43.97% shorter M-step. Hashes differ across thread configurations; never change threads mid-run.

## Independent process resume check (4 threads)
Two consecutive warm-up M-step epochs vs one epoch, atomic checkpoint, new process, restore, second epoch. Exact equality using checkpoint.equal: model=true, optim=true, rng=true, flow=true. No solver invocation. This is a warm-up M-step diagnostic, not full-trainer reproducibility.

## Work integration gate
The candidate is four intra-op threads with deterministic algorithms and one inter-op thread, but only if at least four effective CPU cores are available. Work has PyTorch 1.13.1 rather than 2.10 and must validate full E/M-step, twin continuous runs, and checkpoint/resume bitwise equality before selecting it. Do not change original sources, corpus, hyperparameters or solver. Start fresh with the selected thread configuration. If candidate fails, keep validated single-thread baseline. Checkpoint every five epochs plus round boundaries and intentional stops using existing --save-every 5 control; do not change eval_interval. No extended run was started.

Measured local M-step time extrapolates to 73.9 minutes for 1500 M-steps, excluding E-step, evaluation, checkpoints and restarts. Applying the measured relative speedup to Work's approximate 13 s/epoch baseline gives about 3 h 2 min, conditional on equivalent scaling. Neither is a measured full-run time.
