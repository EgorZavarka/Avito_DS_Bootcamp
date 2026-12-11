"""Обучение CatBoost и подготовка полного CSV для упаковщика Авито."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor


CATEGORIES = ["category", "location_id"]
NUMERIC = [
    "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
FEATURES = NUMERIC + CATEGORIES + ["pctr_rank_pct", "price_vs_search_median"]


def query_coverage(query, title):
    words = set(query.split())
    if not words:
        return 0.0
    return len(words.intersection(title.split())) / len(words)


def load(path, training=False, ranker=False):
    keys = ["search_id", "item_id"]
    cols = keys + ["day"] + NUMERIC + CATEGORIES
    if ranker:
        cols.extend(["query", "title"])
    if training:
        cols.append("target")
    frame = pd.read_csv(path, usecols=cols, dtype={k: "string" for k in keys + CATEGORIES})
    groups = frame.groupby("search_id", sort=False)
    frame["pctr_rank_pct"] = groups["pctr"].rank(pct=True)
    median_price = groups["price"].transform("median")
    frame["price_vs_search_median"] = np.log1p(frame["price"].clip(lower=0)) - np.log1p(median_price.clip(lower=0))
    if ranker:
        queries = frame.pop("query").fillna("").str.lower()
        titles = frame.pop("title").fillna("").str.lower()
        frame["query_coverage"] = np.fromiter(
            (query_coverage(query, title) for query, title in zip(queries, titles)),
            dtype=np.float32, count=len(frame),
        )
    for col in CATEGORIES:
        frame[col] = frame[col].fillna("unknown").astype(object)
    return frame


def ndcg10(frame, scores):
    keys = ["search_id", "item_id"]
    ranked = frame[keys + ["target"]].assign(score=scores)
    def dcg(column):
        ordered = ranked.sort_values(["search_id", column, "item_id"], ascending=[True, False, True])
        position = ordered.groupby("search_id", sort=False).cumcount() + 1
        top = ordered.loc[position <= 10].copy()
        top["gain"] = top["target"] / np.log2(position.loc[top.index] + 1)
        return top.groupby("search_id")["gain"].sum()
    ideal = dcg("target")
    return (dcg("score") / ideal[ideal > 0]).mean()


def fit_model(model, frame, features, ranker):
    if ranker:
        active = frame.groupby("search_id", sort=False)["target"].transform("max").gt(0)
        frame = frame.loc[active].sort_values("search_id", kind="stable")
        model.fit(frame[features], frame["target"], group_id=frame["search_id"].astype(str))
    else:
        model.fit(frame[features], frame["target"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--ranker", action="store_true", help="YetiRank и покрытие слов запроса")
    args = parser.parse_args()
    features = FEATURES + (["query_coverage"] if args.ranker else [])
    train = load(args.data / "train.csv.gz", training=True, ranker=args.ranker)
    model = CatBoostRegressor(iterations=200, depth=6, learning_rate=0.1, loss_function="RMSE",
                              cat_features=CATEGORIES, random_seed=42, thread_count=6,
                              allow_writing_files=False, verbose=50)
    if args.ranker:
        model = CatBoostRanker(iterations=250, depth=6, learning_rate=0.1, loss_function="YetiRank",
                               cat_features=CATEGORIES, random_seed=42, thread_count=6,
                               allow_writing_files=False, verbose=50)
    if args.validate:
        fit = train.loc[train.day <= 2]
        valid = train.loc[train.day == 4]
        fit_model(model, fit, features, args.ranker)
        print("pctr:", ndcg10(valid, valid.pctr))
        print("CatBoost:", ndcg10(valid, model.predict(valid[features])))
        return
    fit_model(model, train, features, args.ranker)
    del train
    test = load(args.data / "test.csv.gz", ranker=args.ranker)
    keys = ["search_id", "item_id"]
    preds = test[keys].assign(score=model.predict(test[features]))
    sample = pd.read_csv(args.data / "sample_submission.csv", usecols=keys, dtype="string")
    result = sample.merge(preds, on=keys, how="left", validate="one_to_one")
    assert len(result) == len(preds) and np.isfinite(result.score).all()
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
