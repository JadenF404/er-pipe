from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from text_unidecode import unidecode

# ---------------------------------------------------------------------
# Helper methods
# ---------------------------------------------------------------------


_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize(text: str) -> str:
    return _NON_ALNUM.sub(" ", unidecode(text).lower()).strip()


def encode_strings(raw: pd.Series, normalizer: Callable[[str], str]) -> tuple[np.ndarray, np.ndarray]:
    """Normalise each distinct raw value once, then map every row to a code into the sorted distinct values.

    Returns ``(codes, values)``. Rows that are missing, or whose value normalises to the empty string = -1``.
    """ 
    raw_codes, raw_values = pd.factorize(raw)
    normed = [normalizer(str(v)) for v in raw_values]
    lookup = {v: k for k, v in enumerate(sorted(set(normed) - {""}))}
    raw_to_code = np.array([lookup.get(v, -1) for v in normed], dtype=np.int64)
    codes = np.full(len(raw), -1, dtype=np.int64)
    present = raw_codes >= 0
    codes[present] = raw_to_code[raw_codes[present]]
    return codes, np.array(list(lookup), dtype=object)


def char_ngrams(text: str, n_min: int, n_max: int) -> Counter:
    """Character n-gram counts for each word"""
    grams: Counter = Counter()
    for word in text.split():
        for n in range(n_min, n_max + 1):
            for k in range(len(word) - n + 1):
                grams[word[k : k + n]] += 1
    return grams



# ---------------------------------------------------------------------
# DATASET CLASS
# ---------------------------------------------------------------------

class Dataset:
    """TODO"""

    def __init__(
        self,
        ids: np.ndarray,
        encoded: dict[tuple[str, Any], Any],
        labels: np.ndarray | None = None,
    ):
        self.ids = ids
        self.encoded = encoded
        self.labels = labels

    @classmethod
    def from_frame(cls, df: pd.DataFrame, *, id_col: str, encodings: Iterable[tuple[str, Any]], label_col: str | None = None) -> Dataset:

        pairs = list(dict.fromkeys(encodings))
        needed = [id_col, *(name for name, _ in pairs)] + ([label_col] if label_col else [])
        missing = [c for c in dict.fromkeys(needed) if c not in df.columns]
        if missing:
            raise KeyError(f"columns not in frame: {missing}")
        if df[id_col].isna().any():
            raise ValueError("id column has missing values")
        if not df[id_col].is_unique:
            raise ValueError("id column has duplicate values")

        encoded = {(name, spec): spec.encode(df[name]) for name, spec in pairs}
        labels = pd.factorize(df[label_col])[0] if label_col else None
        return cls(df[id_col].to_numpy(), encoded, labels)

    @classmethod
    def from_csv(cls, path: Any, *, id_col: str, **kwargs: Any) -> Dataset:
        df = pd.read_csv(path, dtype={id_col: str}) 
        return cls.from_frame(df, id_col=id_col, **kwargs)

    def __len__(self) -> int:
        return len(self.ids)

    def get(self, column: str, spec: Any):
        """Return the encoded column for ``column`` under ``spec``."""
        try:
            return self.encoded[(column, spec)]
        except KeyError:
            raise KeyError(
                f"column {column!r} was not encoded with {spec!r}; declare ({column!r}, {spec!r}) in encodings"
            ) from None

    def take(self, idx: Iterable[int]) -> Dataset:
        """Return the rows at ``idx``."""
        idx = np.asarray(list(idx), dtype=np.int64)
        return Dataset(
            self.ids[idx],
            {key: col.take(idx) for key, col in self.encoded.items()},
            None if self.labels is None else self.labels[idx],
        )

# ---------------------------------------------------------------------
# COLUMNS (they compose a dataset)
# ---------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CategoricalColumn:
    codes: np.ndarray  # one int per record, -1 = missing
    values: np.ndarray  # distinct normalised strings, sorted

    def __len__(self) -> int:
        return len(self.codes)

    def take(self, idx: np.ndarray) -> CategoricalColumn:
        return CategoricalColumn(self.codes[idx], self.values)


@dataclass(frozen=True, eq=False)
class NumericColumn:
    values: np.ndarray  #float64, NaN = missing

    def __len__(self) -> int:
        return len(self.values)

    def take(self, idx: np.ndarray) -> NumericColumn:
        return NumericColumn(self.values[idx])


@dataclass(frozen=True, eq=False)
class TextColumn:
    codes: np.ndarray  # record -> row of counts, -1 = missing
    values: np.ndarray  # distinct normalised strings #NOTE: this may be unnessary, especially for large text columns, may not store codes
    counts: sparse.csr_matrix  # (n_distinct, n_ngrams) integer counts
    totals: np.ndarray  # row sums of counts
    vocabulary: dict[str, int]  # n-gram -> column index

    def __len__(self) -> int:
        return len(self.codes)

    def take(self, idx: np.ndarray) -> TextColumn:
        return TextColumn(self.codes[idx], self.values, self.counts, self.totals, self.vocabulary)

# @dataclass(frozen=True, eq=False)
# class DateColumn:
#      should prob add a Date format





# Specs (comparison declares a spec, determines how we encode)

@dataclass(frozen=True)
class Categorical:
    normalizer: Callable[[str], str] = normalize

    def encode(self, raw: pd.Series) -> CategoricalColumn:
        codes, values = encode_strings(raw, self.normalizer)
        return CategoricalColumn(codes, values)


@dataclass(frozen=True)
class Numeric:
    def encode(self, raw: pd.Series) -> NumericColumn:
        values = pd.to_numeric(raw, errors="raise").to_numpy(dtype=np.float64, na_value=np.nan)
        return NumericColumn(values)


@dataclass(frozen=True)
class Text:
    ngrams: tuple[int, int] = (2, 4)
    normalizer: Callable[[str], str] = normalize

    def encode(self, raw: pd.Series) -> TextColumn:
        codes, values = encode_strings(raw, self.normalizer) #Note not sure how often it applies to encode text in case of duplicates
        vocabulary: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        data: list[int] = []
        for r, text in enumerate(values):
            for gram, count in char_ngrams(text, *self.ngrams).items():
                rows.append(r)
                cols.append(vocabulary.setdefault(gram, len(vocabulary)))
                data.append(count)
        counts = sparse.csr_matrix((data, (rows, cols)), shape=(len(values), len(vocabulary)), dtype=np.int32)
        totals = np.asarray(counts.sum(axis=1)).ravel()
        return TextColumn(codes, values, counts, totals, vocabulary)


