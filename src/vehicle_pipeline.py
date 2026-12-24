"""Craigslist vehicle price-tier classification (Budget / Mid-Range / Premium / Luxury).

One reproducible run from the raw Kaggle file to results:
  1. Clean the raw listings, logging how many rows each rule removes.
  2. Remove duplicate and cross-posted cars, and split train / validation / test BY CAR,
     so the same car never appears on both sides of the split.
  3. Build features and fit every preprocessing step on the training rows only.
  4. Compare a majority-class baseline, logistic regression, random forest and XGBoost.
  5. Write tables, figures and results_summary.json.

Usage (from the repository root):
    python -m src.vehicle_pipeline --input data/raw/vehicles.csv --output outputs
    python -m src.vehicle_pipeline --input data/raw/vehicles.csv --max-rows 20000   # quick test
"""
import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

SEED = 42
DATA_YEAR = 2021                    # the Kaggle file was scraped in 2021
PRICE_FLOOR, PRICE_CAP = 500, 200_000
BINS = [0, 8_000, 20_000, 40_000, np.inf]
TIERS = ["Budget", "Mid-Range", "Premium", "Luxury"]
TOP_MODELS = 300

USECOLS = ["price", "year", "manufacturer", "model", "condition", "cylinders", "fuel",
           "odometer", "title_status", "transmission", "VIN", "drive", "type",
           "paint_color", "state"]
CAT_COLS = ["manufacturer", "model", "condition", "cylinders", "fuel", "title_status",
            "transmission", "drive", "type", "paint_color", "state"]
LUXURY = {"bmw", "mercedes-benz", "audi", "lexus", "cadillac", "porsche", "jaguar",
          "land rover", "infiniti", "acura", "lincoln", "volvo", "tesla", "alfa-romeo",
          "aston-martin", "ferrari", "bentley", "maserati", "rover"}
AMERICAN = {"ford", "chevrolet", "gmc", "dodge", "jeep", "chrysler", "buick", "cadillac",
            "lincoln", "ram", "pontiac", "saturn", "mercury", "tesla"}
JAPANESE = {"toyota", "honda", "nissan", "mazda", "subaru", "lexus", "acura", "infiniti",
            "mitsubishi", "suzuki"}
EUROPEAN = {"bmw", "mercedes-benz", "audi", "volkswagen", "volvo", "porsche", "jaguar",
            "land rover", "mini", "fiat", "alfa-romeo", "saab", "rover"}
RELIABLE = {"toyota", "honda", "lexus", "mazda", "subaru", "acura"}


def load(path, max_rows=None):
    df = pd.read_csv(path, usecols=lambda c: c in USECOLS, nrows=max_rows, low_memory=False)
    for col in ("price", "year", "odometer"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _vins(series):
    """Return upper-case VIN strings and a mask of plausible 17-character VINs."""
    vin = series.fillna("").astype(str).str.upper().str.strip()
    valid = vin.str.fullmatch(r"[A-HJ-NPR-Z0-9]{17}").astype(bool) & vin.map(lambda s: len(set(s)) > 3).astype(bool)
    return vin, valid


def clean(df):
    """Apply the cleaning rules in order. Returns the cleaned frame and a row-count log."""
    log = [("raw listings", len(df))]

    def keep(label, mask):
        nonlocal df
        df = df[mask]
        log.append((label, len(df)))

    keep(f"price between ${PRICE_FLOOR:,} and ${PRICE_CAP:,}", df["price"].between(PRICE_FLOOR, PRICE_CAP))
    keep(f"year between 1980 and {DATA_YEAR}", df["year"].between(1980, DATA_YEAR))
    keep("odometer between 1 and 300,000 miles", df["odometer"].between(1, 300_000))
    keep("manufacturer present", df["manufacturer"].notna())

    vin, valid_vin = _vins(df["VIN"])
    keep("drop repeat VINs (same car posted again)", ~(valid_vin & vin.duplicated(keep="first")))

    cols = ["manufacturer", "model", "year", "odometer", "price"]
    keep("drop exact repeat postings (same make, model, year, miles, price)",
         ~df.duplicated(subset=cols, keep="first"))

    df = df.copy()
    vin, ok = _vins(df["VIN"])
    fallback = (df["manufacturer"].fillna("").astype(str) + "|" + df["model"].fillna("").astype(str) + "|"
                + df["year"].astype(int).astype(str) + "|" + df["odometer"].astype(int).astype(str))
    df["car_id"] = fallback.where(~ok, vin)
    df["tier"] = pd.cut(df["price"], bins=BINS, labels=TIERS).astype(str)
    return df.reset_index(drop=True), pd.DataFrame(log, columns=["step", "rows_remaining"])


def split_by_car(df, seed=SEED):
    """70 / 10 / 20 split where every car (car_id) lands in exactly one part."""
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    trainval_idx, test_idx = next(outer.split(df, groups=df["car_id"]))
    trainval = df.iloc[trainval_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=seed)
    train_idx, val_idx = next(inner.split(trainval, groups=trainval["car_id"]))
    return trainval.iloc[train_idx], trainval.iloc[val_idx], df.iloc[test_idx]


def add_features(df, top_models):
    """Features come from the listing only. Nothing here uses the price."""
    f = pd.DataFrame(index=df.index)
    age = (DATA_YEAR - df["year"]).clip(lower=0)
    odo = df["odometer"]
    f["vehicle_age"] = age
    f["age_squared"] = age ** 2
    f["is_new"] = (age <= 2).astype(int)
    f["is_old"] = (age >= 15).astype(int)
    f["is_vintage"] = (df["year"] < 1990).astype(int)
    f["odometer"] = odo
    f["log_odometer"] = np.log1p(odo)
    f["sqrt_odometer"] = np.sqrt(odo)
    f["mileage_per_year"] = odo / age.clip(lower=1)
    f["low_mileage"] = (odo <= 50_000).astype(int)
    f["high_mileage"] = (odo >= 100_000).astype(int)
    f["very_high_mileage"] = (odo >= 150_000).astype(int)
    f["low_mileage_for_age"] = (f["mileage_per_year"] < 10_000).astype(int)
    f["high_mileage_for_age"] = (f["mileage_per_year"] > 15_000).astype(int)
    make = df["manufacturer"].fillna("").astype(str).str.lower()
    for name, group in (("is_luxury", LUXURY), ("is_american", AMERICAN), ("is_japanese", JAPANESE),
                        ("is_european", EUROPEAN), ("is_reliable", RELIABLE)):
        f[name] = make.isin(group).astype(int)
    for col in CAT_COLS:
        values = df[col].fillna("missing").astype(str).str.lower()
        if col == "model":
            values = values.where(values.isin(top_models), "other")
        f[col] = values
    return f


def make_preprocessors(num_cols):
    trees = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS)],
        remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
    linear = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT_COLS),
         ("num", StandardScaler(), num_cols)], verbose_feature_names_out=False)
    return trees, linear


def evaluate(name, proba, y_true):
    pred = proba.argmax(axis=1)
    n = len(y_true)
    acc = accuracy_score(y_true, pred)
    p, r, f, support = precision_recall_fscore_support(y_true, pred, labels=range(len(TIERS)), average=None, zero_division=0)
    try:
        auc = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    return {
        "model": name, "accuracy": acc,
        "accuracy_95ci_halfwidth": 1.96 * np.sqrt(acc * (1 - acc) / n),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "weighted_f1": f1_score(y_true, pred, average="weighted"),
        "macro_auc": auc,
        "per_class": {t: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(support[i])}
                      for i, t in enumerate(TIERS)},
    }


def run(input_path, output_dir, max_rows=None, skip_rf=False):
    t0 = time.time()
    out = Path(output_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    print("1. Loading and cleaning")
    raw = load(input_path, max_rows)
    df, log = clean(raw)
    log.to_csv(out / "cleaning_log.csv", index=False)
    print(log.to_string(index=False))

    print("2. Splitting by car")
    train, val, test = split_by_car(df)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        print(f"   {name}: {len(part):,} listings, {part['car_id'].nunique():,} cars")
    overlap = set(train["car_id"]) & set(test["car_id"])
    assert not overlap, "a car appears in both train and test"

    print("3. Features (fitted on training rows only)")
    top_models = set(train["model"].fillna("missing").astype(str).str.lower().value_counts().head(TOP_MODELS).index)
    X_train, X_val, X_test = (add_features(p, top_models) for p in (train, val, test))
    num_cols = [c for c in X_train.columns if c not in CAT_COLS]
    ytr, yva, yte = (p["tier"].map(TIERS.index).to_numpy() for p in (train, val, test))
    trees_pre, linear_pre = make_preprocessors(num_cols)
    Xtr_t = trees_pre.fit_transform(X_train)
    Xva_t, Xte_t = trees_pre.transform(X_val), trees_pre.transform(X_test)
    linear_pre.fit(X_train)
    Xtr_l, Xte_l = linear_pre.transform(X_train), linear_pre.transform(X_test)

    print("4. Models")
    results, probas = [], {}
    base = DummyClassifier(strategy="most_frequent").fit(Xtr_t, ytr)
    results.append(evaluate("Majority-class baseline", np.asarray(base.predict_proba(Xte_t)), yte))

    lr = LogisticRegression(max_iter=500).fit(Xtr_l, ytr)
    results.append(evaluate("Logistic regression", lr.predict_proba(Xte_l), yte))

    if not skip_rf:
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
        rf.fit(Xtr_t, ytr)
        results.append(evaluate("Random forest", rf.predict_proba(Xte_t), yte))

    def fit_xgb(weights=None):
        model = xgb.XGBClassifier(
            objective="multi:softprob", n_estimators=600, learning_rate=0.08, max_depth=8,
            min_child_weight=3, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
            eval_metric="mlogloss", early_stopping_rounds=30, n_jobs=-1, random_state=SEED)
        model.fit(Xtr_t, ytr, sample_weight=weights, eval_set=[(Xva_t, yva)], verbose=False)
        return model

    xgb_plain = fit_xgb()
    results.append(evaluate("XGBoost", xgb_plain.predict_proba(Xte_t), yte))
    xgb_bal = fit_xgb(compute_sample_weight("balanced", ytr))
    results.append(evaluate("XGBoost (balanced class weights)", xgb_bal.predict_proba(Xte_t), yte))
    probas["XGBoost"] = xgb_plain.predict_proba(Xte_t)

    comparison = pd.DataFrame([{k: v for k, v in r.items() if k != "per_class"} for r in results])
    comparison.to_csv(out / "model_comparison.csv", index=False)
    rows = [{"model": r["model"], "tier": t, **m} for r in results for t, m in r["per_class"].items()]
    pd.DataFrame(rows).to_csv(out / "per_class_metrics.csv", index=False)
    print(comparison.round(3).to_string(index=False))

    print("5. Figures and summary")
    cm = confusion_matrix(yte, probas["XGBoost"].argmax(axis=1), labels=range(len(TIERS)))
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(TIERS); ax.set_yticks(range(4)); ax.set_yticklabels(TIERS)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:,}\n{pct[i, j]:.0%}", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xlabel("Predicted tier"); ax.set_ylabel("True tier")
    ax.set_title(f"XGBoost confusion matrix (test set, n = {len(yte):,})")
    fig.tight_layout(); fig.savefig(out / "figures" / "confusion_matrix.png"); plt.close(fig)

    gain = pd.Series(xgb_plain.get_booster().get_score(importance_type="gain")).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.barh(gain.index, gain.values, color="#2f6fa3")
    ax.set_xlabel("Average gain"); ax.set_title("XGBoost top 15 features")
    fig.tight_layout(); fig.savefig(out / "figures" / "feature_importance.png"); plt.close(fig)

    summary = {
        "seed": SEED, "data_year": DATA_YEAR, "input_rows_read": int(len(raw)),
        "cleaned_listings": int(len(df)), "unique_cars": int(df["car_id"].nunique()),
        "split_listings": {"train": len(train), "validation": len(val), "test": len(test)},
        "tier_share_cleaned": df["tier"].value_counts(normalize=True).round(4).to_dict(),
        "price_bins": {"Budget": "up to $8,000", "Mid-Range": "$8,000-$20,000",
                       "Premium": "$20,000-$40,000", "Luxury": "above $40,000"},
        "xgboost_best_iteration": int(xgb_plain.best_iteration),
        "results": results,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "xgboost": xgb.__version__},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(out / "results_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"Done in {summary['runtime_seconds']} s. Outputs are in {out}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/raw/vehicles.csv")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--max-rows", type=int, default=None, help="read only the first N rows (quick test)")
    ap.add_argument("--skip-rf", action="store_true", help="skip the random forest (faster)")
    args = ap.parse_args()
    run(args.input, args.output, args.max_rows, args.skip_rf)


if __name__ == "__main__":
    main()