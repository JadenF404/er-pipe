import encodings
import pandas as pd
import lightgbm as lgb
import numpy as np
from pathlib import Path


import pytest
from hyperopt import hp
from hyperopt.pyll import scope
from sklearn.metrics import average_precision_score
from er_pipe.model import Model, fit_model, predict
from er_pipe.blocking import BlockOn
from er_pipe.data import Categorical, Numeric, Text, Prefix, Dataset
from er_pipe.comparisons import AbsDifference, EmailMatch, ExactMatch
from er_pipe.pairwise import build_pair_features, required_encodings, PairFeatures
from er_pipe.sampling import split_groups


def defineDataset():
    #data
    CSV = Path(__file__).parent / "data" / "people_sample.csv"

    #rules and comparisons
    rules = [BlockOn(
        column=(("last", Categorical()),))]
    comparisons = [
        ExactMatch("first"),
        ExactMatch("last"),
        EmailMatch("email"),
        AbsDifference("age", cap=10),
    ]

    #dataset
    ds = Dataset.from_csv(CSV, id_col = "id", encodings=required_encodings(rules, comparisons), label_col="entity")
    return ds, rules, comparisons



def test_model():

    ds, rules, comparisons = defineDataset()
    train_idx, val_idx, test_idx = split_groups(ds, fractions=[0.6,0.2,0.2], seed=123)

    assert sorted(np.concatenate([train_idx, val_idx, test_idx]).tolist()) == list(range(len(ds)))

    train = build_pair_features(ds.take(train_idx), rules, comparisons, max_block_size = 1000)
    val = build_pair_features(ds.take(val_idx), rules, comparisons, max_block_size = 100)
    test = build_pair_features(ds.take(test_idx), rules, comparisons, max_block_size = 100)

    model = fit_model(train, val, n_iter=25, n_jobs=1, n_estimators=200, early_stopping_rounds=20)
    
    scores = predict(model, test)

    
    assert scores.shape == (len(test.i),)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    
    assert average_precision_score(test.y, scores)


    test_ds = ds.take(test_idx)
    raw = pd.read_csv(Path(__file__).parent / "data" / "people_sample.csv", dtype={"id": str}).set_index("id")

    def entities_in(idx):
        ids = ds.ids[idx]
        rows = []
        for entity in pd.unique(raw.loc[ids, "entity"]):
            members = [i for i in ids if raw.loc[i, "entity"] == entity]
            names = ", ".join(f"{raw.loc[i, 'first']} {raw.loc[i, 'last']} ({i})" for i in members)
            rows.append((entity, len(members), names))
        return pd.DataFrame(rows, columns=["entity", "records", "names"])

    print("\nTEST\n", entities_in(test_idx).to_string(index=False))

    print(model.best_params)
    print("trees used:", model.classifier.best_iteration_)

    pairs = pd.DataFrame({
        "name_i": [f"{raw.loc[i, 'first']} {raw.loc[i, 'last']}" for i in test_ds.ids[test.i]],
        "name_j": [f"{raw.loc[i, 'first']} {raw.loc[i, 'last']}" for i in test_ds.ids[test.j]],
        "entity": raw.loc[test_ds.ids[test.i], "entity"].to_numpy(),
        "same_entity": test.y,
        "score": scores,
    })
    print(pairs.sort_values("score", ascending=False).to_string(index=False))
    print("train positive rate:", train.y.mean())

