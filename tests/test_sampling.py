import numpy as np
import pandas as pd
import pytest

from er_pipe.data import Dataset
from er_pipe.sampling import split_groups


def make_ds(entities):
    df = pd.DataFrame({"id": [str(k) for k in range(len(entities))], "entity": entities})
    return Dataset.from_frame(df, id_col="id", encodings=[], label_col="entity")


def test_each_entity_in_one_split():
    ds = make_ds([0, 0, 0, 0, 1, 2, 3, 2, 2, 2, 2, 2, 2, 5, 4, 4, 0, 2, 2, 2, 2, 2, 2])
    train, val, test = split_groups(ds, fractions=(0.6, 0.2, 0.2), seed=1)

    print("\ntype:", type(train).__name__, train.dtype)
    print("train", train, "labels:", ds.labels[train])
    print("val", val, "labels:", ds.labels[val])
    print("test", test, "labels:", ds.labels[test])

    assert sorted(np.concatenate([train, val, test]).tolist()) == list(range(len(ds)))

    split_of = np.full(len(ds), -1)
    split_of[train] = 0
    split_of[val] = 1
    split_of[test] = 2
    for entity in np.unique(ds.labels):
        members = np.flatnonzero(ds.labels == entity)
        assert len(set(split_of[members].tolist())) == 1, f"entity {entity} is split across splits"



    



