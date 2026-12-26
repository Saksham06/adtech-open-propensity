"""Click-conditioned app open prediction on simulated traffic."""
import json
import numpy as np

FEATURES = ["smoothed_rate", "past_clicks", "hours_since_open", "hour", "wifi"]


def simulate(days=42, users=900, seed=42):
    """One opportunity per user per day. Labels mature before the next day."""
    rng = np.random.default_rng(seed)
    intent = rng.normal(size=users)
    clicks, opens = np.zeros(users), np.zeros(users)
    age = rng.integers(1, 240, users)
    rows = []
    for day in range(days):
        hour = rng.integers(0, 24, users)
        wifi = rng.binomial(1, .55, users)
        rate = (opens + 1) / (clicks + 5)
        x = np.column_stack([rate, clicks, age, hour, wifi])
        logit = (-1.6 + intent + .55 * wifi + .48 * (hour >= 18)
                 - .002 * np.minimum(age, 360) - .25 * (day >= 35))
        y = rng.random(users) < 1 / (1 + np.exp(-logit))
        rows.append((x, y.astype(int), np.full(users, day)))
        clicks += 1
        opens += y
        age = np.where(y, 24, age + 24)
    return tuple(np.concatenate(field) for field in zip(*rows))


def metrics(y, p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    top = np.argsort(-p, kind="stable")[:max(1, len(y) // 10)]
    return {k: round(float(v), 5) for k, v in {
        "log_loss": -np.mean(y*np.log(p) + (1-y)*np.log1p(-p)),
        "brier": np.mean((y-p)**2),
        "precision_top_decile": y[top].mean(),
        "base_rate": y.mean(),
        "mean_score": p.mean()
    }.items()}


def run():
    from lightgbm import LGBMClassifier, early_stopping
    x, y, day = simulate()
    train, valid, test = day < 28, (day >= 28) & (day < 35), day >= 35
    model = LGBMClassifier(n_estimators=300, learning_rate=.045, num_leaves=15,
                           random_state=42, verbosity=-1, n_jobs=2)
    model.fit(x[train], y[train], eval_set=[(x[valid], y[valid])],
              eval_metric="binary_logloss", feature_name=FEATURES,
              callbacks=[early_stopping(20, verbose=False)])
    scores = model.booster_.predict(x[test])
    model.booster_.save_model("open_model.txt")
    return {"train_valid_test": [int(m.sum()) for m in (train, valid, test)],
            "best_iteration": model.best_iteration_,
            "history": metrics(y[test], x[test, 0]),
            "lightgbm": metrics(y[test], scores)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
