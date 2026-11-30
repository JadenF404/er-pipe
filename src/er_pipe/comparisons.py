
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from er_pipe.data import Dataset, Numeric, Text, Categorical, Prefix, Email

#------------------------------------------------
#Helpers
# - exact equal
#------------------------------------------------

def codes_equal(ds: Dataset, column: str, spec: Categorical, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    codes = ds.get(column, spec).codes
    ci, cj = codes[i], codes[j]
    out = (ci == cj).astype(np.float64)
    out[(ci < 0) | (cj < 0)] = np.nan
    return out

#------------------------------------------------
#Numerical Comparisons
# - absolute difference TODO: relitive difference, exact equal
# - all comparisons must have a spec, name, sign and compute method
#------------------------------------------------

@dataclass(frozen=True)
class AbsDifference:
    """Absolute difference of a numeric column, optionally capped.    """

    column: str
    cap: float | None = None
    monotone: int = 0

    def __post_init__(self) -> None:
        if self.monotone not in (-1, 0, 1):
            raise ValueError(f"monotone must be -1, 0 or 1, got {self.monotone}")
 
    def spec(self) -> Numeric:
        return Numeric()

    def name(self) -> str:
        # The cap is part of the name so two comparisons on one column stay distinguishable.
        suffix = "" if self.cap is None else f"_cap{self.cap:g}"
        return f"{self.column}_abs_diff{suffix}"

    def sign(self) -> int:
        return self.monotone

    def compute(self, ds: Dataset, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        values = ds.get(self.column, self.spec()).values
        diff = np.abs(values[i] - values[j])
        if self.cap is not None:
            diff = np.minimum(diff, self.cap)  
        return diff

    

#------------------------------------------------
#Categorial Comparisons
# - TODO: exact match, prefix, initial, email, value frequency, missingness indicator
# - all comparisons must have a spec, name, sign and compute method
#------------------------------------------------
@dataclass(frozen=True)
class ExactMatch:
    """1 if exact match, 0 if not"""

    column: str
    monotone: int = 1
    encoding: Categorical | Text = Categorical()
    
    def spec(self):
        return self.encoding

    def name(self) -> list[str]:
        return f"{self.column}_exact_match"

    def sign(self) -> list[int]:
        if self.monotone not in (-1, 0, 1):
            raise ValueError(f"monotone must be -1, 0 or 1, got {self.monotone}")
        return self.monotone

    def compute(self, ds: Dataset, i: np.ndarry, j: np.ndarray) -> np.ndarray:
        return codes_equal(ds, self.column, self.spec(), i, j)

@dataclass(frozen=True)
class PrefixMatch:
    """1 if exact match, 0 if not"""

    column: str
    n: int = 1
    monotone: int = 1

    def spec(self):
        return Categorical(normalizer=Prefix(self.n))

    def name(self) -> list[str]:
        return f"{self.column}_prefix_{self.n}_match"

    def sign(self) -> list[int]:
        if self.monotone not in (-1, 0, 1):
            raise ValueError(f"monotone must be -1, 0 or 1, got {self.monotone}")
        return self.monotone

    def compute(self, ds: Dataset, i: np.ndarry, j: np.ndarray) -> np.ndarray:
        return codes_equal(ds, self.column, self.spec(), i, j)

@dataclass(frozen=True)
class InitialMatch:
    """1 if exact match, 0 if not"""

    column: str
    n: int = 1
    monotone: int = 1

    def spec(self):
        return Categorical(normalizer=Prefix(1))

    def name(self) -> list[str]:
        return f"{self.column}_first_intial_match"

    def sign(self) -> list[int]:
        if self.monotone not in (-1, 0, 1):
            raise ValueError(f"monotone must be -1, 0 or 1, got {self.monotone}")
        return self.monotone

    def compute(self, ds: Dataset, i: np.ndarry, j: np.ndarray) -> np.ndarray:
        return codes_equal(ds, self.column, self.spec(), i, j)

@dataclass(frozen=True)
class EmailMatch:
    """1 if exact match, 0 if not"""

    column: str
    strip_plus_tag: bool = True
    monotone: int = 1

    def spec(self) -> Categorical:
        return Categorical(normalizer=Email(strip_plus_tag=self.strip_plus_tag))

    def name(self) -> str:
        return f"{self.column}_email"

    def sign(self) -> int:
        return self.monotone

    def compute(self, ds: Dataset, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return codes_equal(ds, self.column, self.spec(), i, j)

#------------------------------------------------
#Text Comparisons
# - TODO: levenshtein, jaro-winker, jaccard don ngrams overlaps, and cosine on n-gram counts other?
# - all comparisons must have a spec, name, sign and compute method
#------------------------------------------------

@dataclass(frozen=True)
class CosineSimilarity:

    column: str
    ngrams: tuple[int, int]
    char_or_word_ngrams: Literal["char", "word"] = "char"
    monotone: int = 1

    def __post_init__(self) -> None:
        if self.monotone not in (-1, 0, 1):
            raise ValueError(f"monotone must be -1, 0 or 1, got {self.monotone}")

    def spec(self) -> Text:
        return Text(ngrams = self.ngrams, char_or_word_ngrams = self.char_or_word_ngrams)

    def name(self) -> str:
        return f"{self.column}_cosine_simil"

    def sign(self) -> int:
        return self.monotone

    def compute(self, ds: Dataset, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        col = ds.get(self.column, self.spec())
        if col.counts.shape[0] == 0:
            return np.full(len(i), np.nan, dtype=np.float64)

        ci, cj = col.codes[i], col.codes[j]
        missing = (ci < 0) | (cj < 0)

        ci_safe = np.where(missing, 0, ci)
        cj_safe = np.where(missing, 0, cj)

        dots = np.asarray(col.counts[ci_safe].multiply(col.counts[cj_safe]).sum(axis=1)).ravel()
        norms = np.asarray(col.norms).ravel()
        denom = norms[ci_safe] * norms[cj_safe]

        out = np.full(len(i), np.nan, dtype=np.float64)
        ok = ~missing & (denom > 0)
        out[ok] = dots[ok] / denom[ok]
        return out


def featurize(ds: Dataset, comparisons: list, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, list[str], list[int]]:
    """Stack every comparison's output into one matrix.

    Returns ``(X, names, signs)`` with ``X`` of shape ``(len(i), n_features)``.
    """
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    names = [c.name() for c in comparisons]
    signs = [c.sign() for c in comparisons]
    scores = [c.compute(ds, i, j) for c in comparisons]
    return np.column_stack(scores), names, signs
