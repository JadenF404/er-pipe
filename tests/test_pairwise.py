import pandas as pd

from er_pipe.blocking import BlockOn
from er_pipe.comparisons import AbsDifference, ExactMatch
from er_pipe.data import Categorical, Dataset, Prefix
from er_pipe.pairwise import build_pair_features, required_encodings


def test_one_block_one_pair():
    df = pd.DataFrame({
        "id": ["a", "b", "c", "d", "e"],
        "last": ["smith", "smith", "jones", None, "smit"],
        "age": [30, 31, 50, 40, 30],
        "entity": [1, 1, 2, 2, 1],
    })
    rules = [BlockOn(column=(("last", Categorical(normalizer=Prefix(3))),))]
    comparisons = [AbsDifference("age"), ExactMatch("last")]
    ds = Dataset.from_frame(
        df, id_col="id", encodings=required_encodings(rules, comparisons), label_col="entity"
    )

    pf = build_pair_features(ds, rules, comparisons, max_block_size=100)

    assert pf.i.tolist() == [0]
    assert pf.j.tolist() == [1]
    assert pf.y.tolist() == [1]
    assert pf.X.tolist() == [[1.0, 1.0]]
    assert pf.names == ["age_abs_diff", "last_exact_match"]

def pairs_to_frame(ds, pf) -> pd.DataFrame:
    """One row per candidate pair: ids, feature values, label."""
    out = pd.DataFrame(pf.X, columns=pf.names)
    out.insert(0, "id_i", ds.ids[pf.i])
    out.insert(1, "id_j", ds.ids[pf.j])
    if pf.y is not None:
        out["y"] = pf.y
    return out


def test_explore_pair_features():
    df = pd.DataFrame({
        "id": ["a", "b", "c", "d", "e"],
        "last": ["smith", "smih", "smith", "jones", "jones"],
        "age": [30, 31, 50, 40, 41],
        "entity": [1, 1, 2, 3, 3],
    })
    rules = [BlockOn(column=(("last", Categorical(normalizer=Prefix(3))),))]
    comparisons = [AbsDifference("age", cap=5), ExactMatch("last")]
    ds = Dataset.from_frame(
        df, id_col="id", encodings=required_encodings(rules, comparisons), label_col="entity"
    )

    pf = build_pair_features(ds, rules, comparisons, max_block_size=100)

    print(pairs_to_frame(ds, pf).to_string())
    print("signs:", pf.signs)
    print("labels:", ds.labels)
    print("last codes:", ds.get("last", Categorical()).codes)