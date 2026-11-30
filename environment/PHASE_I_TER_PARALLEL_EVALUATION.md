# Phase I-ter — parallel runtime assessment

Date: 2026-11-30 (UTC)

## Decision

The lag2 configuration passed the independent deterministic smoke checks. A clean, short overlap with the primary lag1 run showed higher combined epoch throughput and ample memory headroom, so a second extended lag2 instance was started. Both extended jobs are active and use separate output directories, configurations, console logs, and checkpoints. This is a preliminary throughput decision; the per-round benchmark metrics will be added after each round completes.

## Runtime and fixed configuration

- Python 3.8.20; PyTorch 1.13.1+cpu.
- CPU affinity exposed 9 logical CPUs (IDs 0–8); `nproc` also reported 9. A four-worker CPU probe previously measured 3.97 CPU-seconds per wall-second. The cgroup CPU quota files were not mounted in this runtime, so no quota value could be read directly.
- Intra-op threads: 4; inter-op threads: 1; deterministic algorithms enabled.
- Memory available before the overlap: about 7 GiB; after starting the second extended instance: 6.9 GiB. No swap was configured. Workspace free space: about 13 GiB.
- Scientific parameters and corpus hash are fixed in each `config.json`; no MIT source, corpus, solver, or scientific hyperparameter was changed. No substitute solver was used.

## lag2 reproducibility

Each test used the same seed (1234), four intra-op threads, deterministic operations, and smoke preset. Output folders are distinct under `runs/`.

| Check | Result |
|---|---|
| Continuous run A vs continuous run B | PASS: final checkpoints bitwise identical across the complete saved trainer state |
| Interrupted run C (`--stop-after-stage 2`) resumed vs A | PASS: final checkpoints bitwise identical |
| Interrupted run C resumed vs B | PASS: final checkpoints bitwise identical |

The compared checkpoint includes model, optimizer, RNG, flow assignment matrix, row/column ordering, fingerprint, stage count, and finished flag.

## Clean parallel throughput sample

The clean interval contained exactly one primary lag1 process and one independent lag2 smoke process; earlier contaminated samples were excluded. Across 19 seconds, the primary completed 3 M-step epochs and the lag2 smoke completed 2, for 5 combined epochs (0.263 epochs/s). The primary-only baseline from its first 20 measured epochs averaged 5.001 seconds per epoch (0.200 epochs/s). The observed aggregate increase was about 32%; the primary ran at 3/19 = 0.158 epochs/s during the overlap. This is a short smoke measurement, not a full-round throughput estimate.

Console snapshots are archived under `logs/phase_i_ter_lag2_smoke_runs.log` and `logs/phase_i_ter_primary_progress_snapshot_20261130.log`; measured rates are in `phase_i_ter_parallel_metrics.csv`.

Memory remained around 7 GiB available during the clean sample. The lag2 smoke M-step times were 7.11 and 8.44 seconds; primary M-step times in the same interval were approximately 5.2–6.5 seconds. No solver, trainer, checkpoint, or non-finite-loss error was observed.

## Active benchmark instances

Both runs use 1,500 epochs in ten rounds of 150, seed 1234, four CPU threads, one inter-op thread, deterministic operations, and save every five M-step epochs, after each E-step, and at round boundaries.

- Primary lag1: `runs/names-extended-lag1-w1-s1234-ter4-benchmark/`
- Second lag2: `runs/names-extended-lag2-w1-s1234-ter4-lag2-benchmark/`

At the time of this report, both checkpoints were present and readable, and both jobs were advancing. Checkpoint contents are written atomically and verified by the runner after saving.

## Completed rounds

The primary lag1 instance completed round 1 (150 M-step epochs). At epoch 150 the upstream evaluator reported MLE 3/455 (0.0066), flow without edit 2/455 (0.0044), and flow with edit 2/455 (0.0044). Mean training loss was 20.319 (NLL 20.415; regularization 0.098). Elapsed wall time from process start to the round result was 906 seconds; this includes the runtime overlap noted above and should not be treated as a clean single-instance benchmark. The round result is recorded in `benchmark_round_metrics.csv`.

Both instances completed round 1. The lag2 run reported MLE 1/455 (0.0022), flow without edit 5/455 (0.0110), and flow with edit 2/455 (0.0044); mean loss was 20.945 (NLL 20.317; regularization 0.908). Its elapsed wall time from process start to the round result was 848 seconds. The result is recorded in `benchmark_round_metrics.csv`.

## Latest execution status (2026-11-30, 16:08 UTC)

The last visible log entries were lag1 round 2 epoch 241 at 16:04:40 UTC and lag2 round 2 epoch 152 at 16:04:42 UTC. Last verified checkpoints were lag1 at 16:04:34 UTC (steps 242, durable through epoch 240) and lag2 at 16:04:31 UTC (steps 152, after the round 2 E-step). Both checkpoint fingerprints matched their saved configurations; checkpoint files loaded successfully; source integrity was 79/79 and the configured corpus/source hashes matched. The selected execution environment then became unavailable. Resume launch calls failed at the executor transport layer before returning session IDs; with the environment offline, it was not possible to determine whether either launch was partially accepted or to verify later process status. No further restart was attempted.

## Operational note

An accidental resume invocation briefly created a second process against the primary lag1 output directory. That duplicate was stopped; the original primary process continued and its checkpoint advanced. Measurements from the overlapping interval are excluded from the clean throughput sample above. The lag2 run directories are separate and were unaffected. Future resume operations must first establish that the original process has exited, to avoid concurrent writers to one checkpoint.
