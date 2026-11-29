# Computational Sensorimotor Modeling

<p align="center">
  <img src="assets/overview.svg" alt="Computational sensorimotor modeling pipeline" width="100%">
</p>

[![tests](https://github.com/itoitoakaaka/computational-sensorimotor-modeling/actions/workflows/tests.yml/badge.svg)](https://github.com/itoitoakaaka/computational-sensorimotor-modeling/actions/workflows/tests.yml)

Methodological prototype for interpretable modeling of trial-by-trial sensorimotor behavior.

This repository is the computational companion to experimental work on how human behavior changes across environments. The public examples are synthetic. The code is structured so de-identified participant-level trial data can be analyzed without changing the modeling API.

```mermaid
flowchart LR
    A[Trial-level behavior] --> B[State-space model]
    A --> C[Trial-by-trial update]
    B --> D[Retention A]
    B --> E[Error sensitivity B]
    A --> F[Bayesian estimation]
    A --> G[Kalman state estimation]
    D --> H[Condition / group comparison]
    E --> H
```

## What is implemented

- one-state error-based adaptation model
- trial-by-trial error-to-correction regression
- bounded parameter fitting
- parameter-recovery tests
- grid-based Bayesian posterior for retention and error sensitivity
- scalar Kalman filtering for latent-state estimation
- participant-level CSV analysis
- command-line interface
- automated tests on Python 3.10-3.12 with GitHub Actions

## Model

The core adaptation model is

```text
x[t+1] = A * x[t] + B * e[t] + w[t]
y[t]   = x[t] + v[t]
```

where `A` is retention, `B` is error sensitivity, `w` is process noise, and `v` is observation noise.

The parameters are model-dependent summaries. They are not direct measurements of biological mechanisms.

## Install

```bash
git clone https://github.com/itoitoakaaka/computational-sensorimotor-modeling.git
cd computational-sensorimotor-modeling
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Synthetic demonstration

The default demonstration uses 100 simulated trials (target 0 for 10 trials, 1 for 60 trials, and 0 for 30 trials). Synthetic A and B use assumed parameter pairs (0.93, 0.18) and (0.88, 0.28). These values are not estimated from human data and do not represent land or water conditions. This is a target-tracking and parameter-recovery demonstration, not an experimentally validated perturbation-adaptation model. Fitting the generated observations is not a held-out prediction test.

Run a synthetic participant-level analysis:

```bash
sensorimotor-fit
```

Generate a synthetic target-tracking figure:

```bash
python examples/synthetic_demo.py
```

Run the test suite:

```bash
pytest
```

## Analyze de-identified trial data

Input CSV:

```text
subject_id,condition,group,trial,target,observed
EXAMPLE01,ConditionA,GroupA,0,0.0,0.03
EXAMPLE01,ConditionA,GroupA,1,1.0,0.22
```

The rows above are fictional schema examples, not participant data.

Required columns:

- `subject_id`
- `trial`
- `target`
- `observed`

`condition` and `group` are optional. Use anonymous IDs only.

```bash
sensorimotor-fit --input my_trials.csv --output output/participant_parameters.csv
```

The output contains participant-level retention, error sensitivity, state-space fit error, a descriptive trial-by-trial regression slope (reported as `gain`), and R².

The slope regresses the next change in observed speed on the current signed error. Both quantities include the same current observation. Even with a fixed target and independent trial noise, the population slope is 1 without any learning. Treat it as descriptive, not as a learning rate or evidence of adaptation; compare with a suitable null that accounts for the trial sequence before interpreting a condition difference.

## Repository layout

```text
src/sensorimotor/
  state_space.py
  trial_by_trial.py
  bayesian.py
  kalman.py
  io.py
  analysis.py
  cli.py
examples/
tests/
.github/workflows/tests.yml
MATH_NOTES.md
EXTERNAL_OUTPUT_PLAN.md
```

## Reproducibility stance

The repository deliberately separates:

1. **Measured behavior** — trial-level observations.
2. **Model estimates** — parameters inferred under explicit assumptions.
3. **Biological interpretation** — claims that require converging experimental evidence.

The tests check parameter recovery, basic Bayesian recovery, Kalman denoising, participant-level fitting, and input-schema handling.

## Current limitation

The public repository does not include participant data. Results shown by the examples are synthetic and are not presented as findings from a human experiment.

The next research step is to evaluate model suitability for a real trial sequence, including signed performance errors, experimental feedback, trial ordering, parameter identifiability, uncertainty, and held-out predictions. Absolute percentage errors alone do not identify the direction of trial-to-trial correction. No thesis-data analysis is reported here.

## Mathematical notes

See [`MATH_NOTES.md`](MATH_NOTES.md) for a compact bridge from trial-by-trial learning to likelihood, Bayesian parameter estimation, and Kalman filtering.
