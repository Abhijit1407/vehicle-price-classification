"""Tests run on small synthetic listings, so they need no Kaggle download."""
import numpy as np
import pandas as pd
import pytest

from src.vehicle_pipeline import TIERS, add_features, clean, run, split_by_car


def listings(n=600, seed=0):
    rng = np.random.default_rng(seed)
    year = rng.integers(1995, 2021, n)
    odometer = rng.integers(1_000, 250_000, n)
    price = np.clip(1500 * (year - 1994) - odometer * 0.05 + rng.normal(0, 3000, n), 600, 90_000).round()
    return pd.DataFrame({
        "price": price, "year": year, "odometer": odometer,
        "manufacturer": rng.choice(["ford", "toyota", "bmw"], n),
        "model": rng.choice(["a", "b", "c"], n),
        "condition": rng.choice(["good", "excellent", None], n),
        "cylinders": "4 cylinders", "fuel": "gas", "title_status": "clean",
        "transmission": "automatic", "VIN": [f"1HGCM82633A{i:06d}" for i in range(n)],
        "drive": "fwd", "type": "sedan", "paint_color": "white", "state": rng.choice(["ma", "ca"], n),
    })


def test_clean_removes_bad_rows_and_logs_each_step():
    df = listings(50)
    df.loc[0, "price"] = 0
    df.loc[1, "year"] = 1950
    df.loc[2, "odometer"] = 900_000
    df.loc[3, "manufacturer"] = None
    out, log = clean(df)
    assert len(out) == 46
    assert log["rows_remaining"].tolist() == [50, 49, 48, 47, 46, 46, 46]


def test_clean_drops_repeat_vins():
    df = listings(10)
    repost = df.iloc[[0]].assign(price=df.price.iloc[0] + 500)
    out, _ = clean(pd.concat([df, repost], ignore_index=True))
    assert len(out) == 10


def test_tier_boundaries():
    df = listings(4)
    df["price"] = [8_000, 8_001, 20_001, 40_001]
    out, _ = clean(df)
    assert out["tier"].tolist() == TIERS


def test_no_car_is_in_two_splits():
    df, _ = clean(listings())
    df["car_id"] = [f"car{i // 3}" for i in range(len(df))]  # each car listed three times
    train, val, test = split_by_car(df)
    ids = [set(part["car_id"]) for part in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(train) + len(val) + len(test) == len(df)


def test_features_ignore_price():
    df, _ = clean(listings(100))
    changed = df.assign(price=df["price"] * 10)
    pd.testing.assert_frame_equal(add_features(df, {"a"}), add_features(changed, {"a"}))


def test_end_to_end_run_writes_outputs(tmp_path):
    path = tmp_path / "vehicles.csv"
    listings(1500).to_csv(path, index=False)
    summary = run(path, tmp_path / "out", skip_rf=True)
    for name in ("cleaning_log.csv", "model_comparison.csv", "per_class_metrics.csv",
                 "results_summary.json", "figures/confusion_matrix.png"):
        assert (tmp_path / "out" / name).exists(), name
    scores = {r["model"]: r["accuracy"] for r in summary["results"]}
    assert scores["XGBoost"] > scores["Majority-class baseline"]