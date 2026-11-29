from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from er_pipe.data import Numeric, Categorical, Text, Dataset
from er_pipe.blocking import generate_pairs, BlockOn
from er_pipe.comparisons import featurize

Spec = Categorical | Numeric | Text

#------------------------------------------------
#Pairwise, compute all features
# - exact equal
# - 
#------------------------------------------------

@dataclass(frozen=True)
class PairFeatures:
 # dataclass: i, j, X, y, names, signs
    i: np.ndarray
    j: np.ndarray
    X: np.ndarray
    y: np.ndarray | None
    names: list[str]
    signs: list[int]


def required_encodings(rules: list[BlockOn], comparisons: list) -> list[tuple[str, Spec]]:
    #gets rid of duplicates

    needed: list[tuple[str, Spec]] = []

    for rule in rules:
        needed.extend(rule.column)
    for comparison in comparisons:
        needed.append((comparison.column, comparison.spec()))

    return list(dict.fromkeys(needed))


def build_pair_features(ds: Dataset, rules: list[BlockOn], comparisons: list, max_block_size: int) -> PairFeatures:

    i, j = generate_pairs(ds, rules, max_block_size)
    X, names, signs = featurize(ds, comparisons, i, j)
    y = None

    if ds.labels is not None:
        li, lj = ds.labels[i], ds.labels[j]
        y = ((li == lj) & (li >=0)).astype(np.int64)

    return PairFeatures(i=i, j=j, X=X, y=y, names=names, signs = signs) 