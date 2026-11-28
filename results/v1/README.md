# V1 baseline (frozen)

This directory is the archived output of the original DATAFIRST experiment suite. It is
kept unchanged so that V1 findings remain checkable after V2 modifies nothing about them.

| File | Contents |
|---|---|
| `experiment_results.csv` | 72 runs: A, B, C, and the clipping diagnostic |
| `summary_metrics.csv` | mean and standard deviation per condition |
| `paired_differences.csv` | matched B→C differences and recovery ratios |
| `reference_predictions.csv` | reference model scores on the 2,000 test rows |
| `run_metadata.json` | environment, split, seeds, corruption settings |
| `figures/` | the 11 original figures, PNG and SVG |

## What V1 was

- One stratified 80/20 split, seed 42: 8,000 train / 2,000 test.
- One Random Forest, 300 trees, frozen hyperparameters, threshold 0.5.
- Missingness 5/10/20% of numeric training cells; noise σ = 5/10/20% of feature SD.
- Five corruption seeds per condition; one combined condition; one clipping diagnostic.

## Headline V1 numbers

| Condition | Recall | F1 | Avg. precision |
|---|---|---|---|
| A original | 0.4559 | 0.6139 | 0.7803 |
| B missing 20% | 0.2265 | 0.3594 | 0.6970 |
| C missing 20% | 0.2647 | 0.4001 | 0.6938 |
| B noise 20% | 0.2176 | 0.3499 | 0.6471 |
| C noise 20% | 0.1765 | 0.2939 | 0.6297 |

## Status

Exploratory. V1 has one split and five seeds, so it describes sensitivity to simulated
damage rather than a population effect. V2 tests whether its directional conclusions hold
across five additional splits and attributes them to specific preprocessing steps.

The provenance recorded in `run_metadata.json` refers to the commit that was checked out
when the suite ran, before the results were committed. That is accurate, not stale.

## Reproducing V1 without overwriting it

```bash
python -m src.run_experiments --out-dir results/repro_v1
```

This writes a fresh copy to `results/repro_v1/`. The archived files here are never
rewritten by the documented verification workflow.
