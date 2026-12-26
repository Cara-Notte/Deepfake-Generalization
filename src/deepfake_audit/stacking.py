"""Combine saved base-model scores with a meta-learner.

    python -m deepfake_audit.stacking --internal val_scores.csv --df40 df40_scores.csv --test test_scores.csv

Each CSV needs `label`, `group` and one P(fake) column per base model. DF40 labels
are used for fitting, so its scores measure adaptation, not external transfer.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

from .metrics import calculate_metrics

SPLIT_SEEDS = (7, 42, 123, 2026, 31415)


def logits(probabilities):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def dual_domain_stack(internal, df40, test, features, seed=42, trees=300):
    """Fit on internal validation plus half of DF40, weighting both domains equally."""
    fit, held_out = next(GroupShuffleSplit(1, test_size=0.5, random_state=seed).split(df40, groups=df40.group))
    df40_fit, df40_eval = df40.iloc[fit], df40.iloc[held_out]
    training = pd.concat([internal, df40_fit])
    weights = np.r_[np.full(len(internal), 0.5 / len(internal)), np.full(len(df40_fit), 0.5 / len(df40_fit))]
    forest = RandomForestClassifier(trees, max_depth=6, min_samples_leaf=20, class_weight="balanced",
                                    random_state=seed, n_jobs=-1)
    forest.fit(logits(training[features]), training.label, sample_weight=weights * len(training))
    return forest, [
        {"split_seed": seed, "split": name,
         **calculate_metrics(frame.label, forest.predict_proba(logits(frame[features]))[:, 1])}
        for name, frame in (("internal_test", test), ("df40_held_out", df40_eval))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("internal", "df40", "test"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    internal, df40, test = (pd.read_csv(path) for path in (args.internal, args.df40, args.test))
    features = [column for column in internal.columns if column not in {"label", "group", "path"}]
    rows = [row for seed in SPLIT_SEEDS for row in dual_domain_stack(internal, df40, test, features, seed)[1]]
    print(pd.DataFrame(rows).groupby("split")[["auc", "accuracy", "fake_recall", "real_recall"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
