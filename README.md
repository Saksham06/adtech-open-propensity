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

The smoothed baseline uses (past opens + 1) / (past clicks + 5). On the seeded holdout it scores **52.22% precision in the highest decile** against **20.35%** overall. It predicts 22.77% on average, overestimating demand. Its Brier score is 0.13922 and log loss is 0.43546.

Compare LightGBM on all three metrics. Better top-decile precision can coexist with worse probabilities. Inspect the mean score before using it to estimate volume. See the [CI run](../../actions) for the side-by-side output.

All data are simulated. These results say nothing about incremental ad impact or performance on advertiser traffic.
