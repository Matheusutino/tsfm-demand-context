# Complete experiment runner

For the complete study use `bash scripts/reproduce.sh` (add `--install` the first time). It
runs the main batch `results/runs/v10/main`, then experiment E (`scripts/run_criteria.sh`,
`results/runs/v10/criteria`) and `demand-forecast report`. Before each stage it waits until
`MIN_FREE_MIB` (default 12000) of GPU memory is free, retries a failed stage up to `ATTEMPTS`
times (default 6, `RETRY_SECONDS` apart) and resumes an existing batch. For unattended runs:

```bash
HF_HUB_OFFLINE=1 nohup setsid bash scripts/reproduce.sh > results/runs/v10_reproduce.log 2>&1 &
```

The rest of this document describes the batch runner used by that script:

```bash
bash scripts/run_all.sh --install --run-id main
```

The script delegates to the installed package interface:

```bash
demand-forecast run-all --install --run-id main
```

The shell wrapper can bootstrap the Chronos controller environment when absent.
`uv`, Python 3.12 availability and CUDA access are required. The parent cohorts of Online
Retail II, Dominick's and Historical Sales must exist under `data/processed/<dataset>/`; the
runner derives the v10 cohorts (`data/processed/v10/`) from them and prepares Food Demand and
UCI Weekly from their pinned sources. Preparation is idempotent. No synthetic data are created.

## Execution sequence

1. With `--install`, create the required isolated environments, install their pinned locks and install the active package. Chronos and TimesFM share `.venv-chronos`; Toto and Moirai have separate environments.
2. Check installed dependency consistency; prepare the five v10 cohorts; validate them and the four model configurations.
3. In each selected model environment, allocate a CUDA tensor and execute an operation with synchronization. A working `nvidia-smi` alone is insufficient.
4. Run the complete test suite once per selected environment, recording console logs and JUnit XML. Tests for optional packages or absent original frozen fixtures can skip with explicit reasons; failures stop the workflow.
5. Run a real-data GPU context-sharing and task-isolation smoke check for every selected model, on Historical Sales.
6. Validation phase: run every selected model–dataset pair with `--phase validation` (K selection and the five inactive/intermittent strategies; no test forecast).
7. Freeze one global strategy with `select-strategy`.
8. Test phase: run every pair with `--phase test`: sixteen conditions (Global Context only when feasible), ensemble sizes 1, 3, 5 and 10, all test origins. Calibrations are frozen before any test forecast.
9. Write a batch-local summary and status inventory. The comparisons preserve model, dataset, frequency and run identity.

The defaults schedule **20 studies**: four models and five datasets, with four ensemble
sizes in each study. Within a batch, GPU jobs never run in parallel. Dataset order is Historical
Sales, Dominick’s, Online Retail II, Food Demand, then UCI Weekly. Inference preserves
whole cluster contexts. Failure does not trigger reduced cohorts, modified
hyperparameters, CPU neural inference or independent channel splitting.

## Fresh execution and resumption

A fresh batch creates `results/runs/v10/<run-id>/` and refuses to reuse an existing
batch ID. An ID is generated automatically if omitted. Forecasts from other studies are never imported. Pretrained weight caches are reused; downloading identical frozen
weights again is unnecessary. Each new batch has its own clustering, prediction,
smoke-check and calibration outputs.

Resume the same batch after interruption:

```bash
bash scripts/run_all.sh --run-id main --resume
```

Checks run again, and each study resumes its own verified checkpoints. Fingerprints
of the active source, tests, configuration, dependency locks and processed-data
manifests must match. A changed source or protocol requires a new batch ID;
resumption does not silently migrate a completed study. The only ingestion
exception is recording a newly prepared Food Demand manifest before forecasting.

The standalone equivalent for one fresh study is:

```bash
.venv-chronos/bin/demand-forecast run historicas --model chronos2 --phase validation \
  --output results/runs/v10/my_study/chronos2/historicas
```

This stops after validation. Run `demand-forecast select-strategy <batch>` (with `--models`/`--datasets`
if the batch is partial) and repeat with `--phase test`. Checkpoints in the output directory resume. Use a new directory for new computation.

## Inspect or validate before starting long studies

```bash
# Read-only JSON plan; no subprocesses or output directories are created.
bash scripts/run_all.sh --dry-run --run-id preview

# Perform dependency/data/CUDA checks, tests and smoke checks only.
bash scripts/run_all.sh --check-only --run-id preflight_01

# Restrict the model/dataset matrix when needed.
bash scripts/run_all.sh --models moirai11 --datasets historicas food_demand \
  --run-id moirai_study_01
```

A check-only batch can later run the ablations using the same ID and `--resume`,
without `--check-only`, provided its fingerprints remain unchanged. Dry-run and
help require an existing controller environment; the wrapper does not install
packages for those modes. `--install` explicitly permits environment installation.

## Logs and results

Under the batch directory:

- `batch.json`: model/dataset matrix, ensemble sizes and fingerprints.
- `source/`: copies of the fingerprinted source, tests, configurations, locks and manifests.
- `plan.json`: the ordered commands.
- `batch_status.json`: current step, completion/failure state and elapsed invocation time.
- `steps.json`: exit status and wall time of every completed process invocation, including resumed invocations.
- `logs/`: one append-only log per step.
- `checks/`: test reports, with skips and failures.
- `smoke/<model>/`: real-data inference checks.
- `<model>/<dataset>/`: full study outputs, metrics, profiles, costs and source snapshots.
- `batch_summary.csv`: metrics from completed studies only, retaining split/model/run identifiers.
- `BATCH_RESULTS.md`: completion inventory.

Batch process
wall times include nested study work; do not add them to clustering/inference
subtimers. Models retain their distinct pinned environments and point-extraction
rules, including Moirai's predefined native-distribution sampling.

By default, the first failure stops the batch and returns a nonzero exit code.
With `--keep-going`, a failed study is recorded and other studies continue;
installation, validation, tests and smoke failures still stop immediately. The
final exit code remains nonzero if any study failed. Correct the cause and resume
with unchanged source/configuration, or use a new ID when changes are necessary.

`run_all.sh` does not detach itself (`reproduce.sh` is launched with `setsid` above). Stopping the foreground runner interrupts its
active child process; completed checkpoints remain available for resumption.

## Queue behind an existing batch

To avoid overlapping a batch that is still running:

```bash
bash scripts/run_all.sh --run-id second --after-batch results/runs/v10/main
```

The new batch stays in `waiting` and does not initialize CUDA while waiting. It
proceeds after the referenced batch has a terminal state and its controller
process has exited. A previous failure is recorded in the referenced batch;
`--keep-going` controls failures of the new studies. If the previous process
vanishes without writing a terminal state, the queue stops for inspection.
Source and input fingerprints are checked again after waiting. A source change
while queued stops the new run instead of silently changing its implementation.
The saved dependency path is retained on `--resume`.
