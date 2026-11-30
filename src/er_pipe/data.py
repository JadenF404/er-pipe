from __future__ import annotations
from os.path import normcase
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol, Literal

import numpy as np
import pandas as pd
from scipy import sparse
from text_unidecode import unidecode  

from er_pipe.text import DEFAULT_STOPWORDS

#------------------------------------------------
#Normalizers 
# - these can be passed into a categorical/text column to decide the normalization to take effect
#------------------------------------------------

NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")

def normalize_text(text: str) -> str:
    """Basic normalization, lowercase and unidecode, remove all characters + symbols and strip whtiespace
    TODO: How to handle ' (liek in O'Connor)
    """
    norm_text = unidecode(text).lower()
    norm_text = NON_ALPHANUMERIC.sub(" ", norm_text)
    norm_text = re.sub(r"\s+", " ", norm_text).strip()

    return norm_text
    
#build a normalizer that normalizes exactly like s2and (for comparison purposes)
#TODO

@dataclass(frozen=True)
class Prefix:
    """Compare only first n chars in a string"""
    n: int = 1
    def __call__(self, text: str) -> str:
        return normalize_text(text)[: self.n]

@dataclass(frozen=True)
class Email:
    """Compare only local part of an email string (not the domain)"""
    strip_plus_tag: bool = True

    def __call__(self, text: str) -> str:
        local, at, domain = text.strip().lower().rpartition("@")
        if not at:
            return ""
        if self.strip_plus_tag:
            local = local.split("+", 1)[0]
        return local

#------------------------------------------------
#Other Normalizing Helpers 
# - n_grams calculated for all text columns
# - strings encoded so that we only normalize unique strings once
#------------------------------------------------
#default stopwords currently taken from s2and default. TODO look into changing if needed

def char_ngrams(text: str, n_min: int, n_max: int, stopwords: frozenset[str]) -> Counter: 
    """n_grams in text (never splits across words)"""

    if stopwords is not None:
        text = " ".join([word for word in text.split(" ") if word not in stopwords])
    
    grams: Counter = Counter()
    for word in text.split():
        for n in range(n_min, n_max + 1):
            for k in range(len(word) - n + 1):
                grams[word[k : k + n]] += 1
    return grams

def word_ngrams(text: str, n_min: int, n_max: int, stopwords: frozenset[str]) -> Counter: 

    if n_min <= 0 or n_min > n_max:
        raise ValueError("invalid n_min / n_max")

    text_split = [word for word in text.split() if word not in stopwords]
    num_words = len(text_split)

    grams: Counter = Counter()
    for n in range (n_min, n_max + 1):
        for k in range(num_words - n + 1):
            gram = " ".join(text_split[k : k + n])
            grams[gram] += 1

    return grams

# NOt sure if this si nucessesary overhead for text columns, prob should only call for categorical columns. Though it would be usefult on text columsn with many repeats
def encode_strings(raw: pd.Series, normalizer: Callable[[str], str]) -> tuple[np.ndarray, np.ndarray]: 
    """Normalise each distinct raw value once, then map every row to a code into the sorted distinct values.""" 
    raw_codes, raw_values = pd.factorize(raw)
    normed = [normalizer(str(v)) for v in raw_values]
    lookup = {v: k for k, v in enumerate(sorted(set(normed) - {""}))}
    raw_to_code = np.array([lookup.get(v, -1) for v in normed], dtype=np.int64)
    codes = np.full(len(raw), -1, dtype=np.int64)
    present = raw_codes >= 0
    codes[present] = raw_to_code[raw_codes[present]]
    return codes, np.array(list(lookup), dtype=object)


#------------------------------------------------
#Column classes
# - Categorical
# - Text
# - Numerical
# - TODO: add date, embeddings (other?) column types
#------------------------------------------------

@dataclass(frozen=True, eq=False)
class CategoricalColumn:
    codes: np.ndarray
    values: np.ndarray

    def __len__(self) -> int:
        return len(self.codes)

    def take(self, idx: np.ndarray) -> CategoricalColumn:
        return CategoricalColumn(self.codes[idx], self.values)

@dataclass(frozen=True, eq=False)
class NumericalColumn:
    values: np.ndarray

    def __len__(self) -> int:
        return len(self.values)

    def take(self, idx: np.ndarray) -> NumericalColumn:
        return NumericalColumn(self.values[idx])

@dataclass(frozen=True, eq=False)
class TextColumn:
    codes: np.ndarray
    values: np.ndarray
    counts: sparse.csr_matrix
    totals: np.ndarray
    norms: np.ndarray
    vocab: dict[str,int]

    def __len__(self) -> int:
        return len(self.codes)

    def take(self, idx: np.ndarray) -> TextColumn:
        return TextColumn(self.codes[idx], self.values, self.counts, self.totals, self.norms, self.vocab)

@dataclass(frozen=True, eq=False)
class DateColumn:
   ...

@dataclass(frozen=True, eq=False)
class EmbeddingColumn:
   ...

#------------------------------------------------
#Specs
# - One for each column type. These determine how we encode the data. Can pass in parameters to change how the data is being encoded
#
#------------------------------------------------


@dataclass(frozen=True)
class Categorical:
    normalizer: Callable[[str], str] = normalize_text
    
    def encode(self, raw: pd.Series) -> CategoricalColumn: 
        codes, values = encode_strings(raw, self.normalizer)
        return CategoricalColumn(codes, values)


@dataclass(frozen=True)
class Numeric:
    def encode(self, raw: pd.Series) -> NumericalColumn: 
        values = pd.to_numeric(raw, errors = "raise").to_numpy(dtype=np.float64, na_value=np.nan)
        return NumericalColumn(values)


@dataclass(frozen=True)
class Text:
    normalizer: Callable[[str], str] = normalize_text
    ngrams: tuple[int, int] = (2, 3)
    stopwords: frozenset[str] = DEFAULT_STOPWORDS
    char_or_word_ngrams: Literal["char", "word"] = "char"


    def encode(self, raw: pd.Series) -> TextColumn: 
        codes, values = encode_strings(raw, self.normalizer) #Note not sure how often it applies to reduce normalization here
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        data: list[int] = []

        if self.char_or_word_ngrams == "char":
            get_grams = char_ngrams
        elif self.char_or_word_ngrams == "word":
            get_grams = word_ngrams
        else:
            raise ValueError(f"Unsupported mode: {self.char_or_text_ngrams!r}")
            
        for row, text in enumerate(values):
            for gram, count in get_grams(text, self.ngrams[0], self.ngrams[1], self.stopwords).items():
                rows.append(row)
                cols.append(vocab.setdefault(gram, len(vocab)))
                data.append(count)

        counts = sparse.csr_matrix(
            (data, (rows, cols)),
            shape=(len(values), len(vocab)),
            dtype=np.int32
        )

        totals = np.asarray(counts.sum(axis=1)).ravel()
        norms = np.sqrt(counts.multiply(counts).sum(axis=1))

        return TextColumn(codes, values, counts, totals, norms, vocab)


#------------------------------------------------
#Dataset class
# - Composed of columns
#
#------------------------------------------------

class Dataset:

    def __init__(self, ids: np.ndarray, encoded: dict[tuple[str, Any], Any], labels: np.ndarray | None = None):
        self.ids = ids
        self.encoded = encoded
        self.labels = labels

    @classmethod
    def from_frame(cls, df: pd.Dataframe, *, id_col: str, encodings: Iterable[tuple[str, Any]], label_col: str | None = None) -> Dataset:
        encodings = list[tuple[str, Any]](dict.fromkeys(encodings))
        needed = [id_col, *(name for name, _ in 
        encodings)] + ([label_col] if label_col else [])
        missing = [c for c in dict.fromkeys(needed) if c not in df.columns]

        if missing:
            raise KeyError(f"columns not in frame: {missing}")
        if df[id_col].isna().any():
            raise ValueError("id column has missing values")
        if not df[id_col].is_unique:
            raise ValueError("id column has duplicate values")
        if (label_col) and (df[label_col].isna().any()):
            raise ValueError("label column has missing values")

        ids = df[id_col].to_numpy()
        encoded = {(name, spec): spec.encode(df[name]) for name, spec in encodings}
        labels = pd.factorize(df[label_col])[0] if label_col else None
        
        return cls(ids, encoded, labels)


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
        idx = np.asarray(list(idx), dtype=np.int64)
        return Dataset(self.ids[idx], {key: col.take(idx) for key, col in self.encoded.items()}, None if self.labels is None else self.labels[idx])