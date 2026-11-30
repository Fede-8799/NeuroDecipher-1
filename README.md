# NeuroDecipher — MIT replication

Private research repository for reproducibility and experimental validation of Luo et al. (2019).

## Repository layout

- `environment/`: Phase I-bis installation package, unmodified upstream sources and corpora, locked dependencies, OR-Tools wheel and resumable training scripts.
- `experiments/`: diagnostic scripts, logs and checkpoints from the current research session.
- `archive/work-validation/`: previous Work validation, evidence, configurations and checkpoints.

**Import status:** this README initializes the repository; the binary and source payload must be imported before running any commands below. Verify that `environment/install.sh` and `environment/SHA256SUMS` exist.

## Work: installation and validation only

From the root of a completed checkout, use a Linux x86_64 environment with uv, GCC/G++ and network access:

```bash
cd environment
set -o pipefail
sha256sum -c SHA256SUMS
bash install.sh 2>&1 | tee install.log
source .venv/bin/activate
bash test_original.sh 2>&1 | tee tests.log
bash smoke.sh 2>&1 | tee smoke.log
```

Read `environment/README.md` for details. Do not change upstream sources, corpus, hyperparameters or solver. Do not start the 1,500-epoch benchmark until explicitly authorized and the smoke test passes. The full historical benchmark has not been reproduced; the full trainer checkpoint-resume test remains to be run.
