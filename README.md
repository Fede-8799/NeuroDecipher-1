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

## Quick import — no local Git required

Upload the intact `NeuroDecipher_Work_Fase_Ibis.zip` to the repository root using GitHub's browser upload page. Its expected SHA-256 is `8f22740c2a6f29637b276bd3c337fa24d23eff2a005067921d0f5c75ce566c89`. Work can then clone the repository and unpack the archive:

```bash
printf '%s  %s\n' '8f22740c2a6f29637b276bd3c337fa24d23eff2a005067921d0f5c75ce566c89' NeuroDecipher_Work_Fase_Ibis.zip | sha256sum -c -
mkdir -p environment
unzip NeuroDecipher_Work_Fase_Ibis.zip -d environment
cd environment
sha256sum -c SHA256SUMS
```

Follow the extracted README and the installation and validation commands above. Do not launch extended training until authorized.
