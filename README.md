# From ad click to app open

**Which clicks are likely to lead to an app open within one hour?** This experiment estimates P(open | click) for a simulated retargeting campaign. A click is already observed at scoring time. Using these scores for bidding would also require a click model and a separate evaluation.

## Experiment design

| Stage | Days | Clicks | Use |
| --- | --- | ---: | --- |
| Train | 1–28 | 25,200 | Fit LightGBM |
| Validation | 29–35 | 6,300 | Select boosting rounds by log loss |
| Holdout | 36–42 | 6,300 | Measure ranking and calibration after a simulated shift |

Each of 900 synthetic users clicks once per day. Latent intent affects labels but is hidden from the model. Only prior outcomes enter history. Time since last open is an approximate day-level feature. The last week introduces a lower open probability to stress calibration. Users repeat across splits, so this measures future behavior of existing users.

## Reproduce with Python 3.12

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
```

[Training code](train.py) prints scores for both methods and exports a native LightGBM model to `open_model.txt`. [Tests](test_train.py) rebuild past counts independently and verify that extending the simulation leaves earlier rows unchanged.

## Read the results

The baseline estimates (past opens + 1) / (past clicks + 5). LightGBM selected 69 boosting rounds. [View the training run](https://github.com/Saksham06/adtech-open-propensity/actions/runs/51902421869).

| Holdout metric | Smoothed history | LightGBM |
| --- | ---: | ---: |
| Top 10% precision | 52.22% | 54.13% |
| Log loss | 0.43546 | 0.43130 |
| Brier score | 0.13922 | 0.13759 |
| Mean predicted probability | 22.77% | 23.31% |

**Ranking improved, but the volume estimate got worse.** Of the 630 clicks ranked highest by each approach, LightGBM identified 341 opens versus 329 for history. The actual overall open rate was 20.35%. LightGBM overpredicted it by 2.96 percentage points after the shift. Before using these probabilities for planning, check calibration on a fresh time window.

All data are simulated. These results say nothing about incremental ad impact or performance on advertiser traffic.
