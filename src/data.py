from __future__ import annotations
import re
import unicodedata

from collections import Counter
from collections.abc import Callable

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse

# =====================================================================
# Main Dataset Object
# =====================================================================
class Dataset:
    def __init__(self, ids, columns, labels=None):
        self.ids, self.columns, self.lables = ids, columns, labels

    @classmethod
    def from_frame(cls, df, *, id_col, columns, label_col=None):
        
        #(1) ensure columns passed correctly
        wanted = [id_col, *columns] + ([label_col] if label_col else [])
        missing = [c for c in wanted if c not in df.columns]
        if missing:
            raise KeyError(f"columns not in frame: {missing}")
        if df[id_col].isna().any():
            raise ValueError("id column has missing values")
        if not df[id_col].is_unique:
            raise ValueError("id column has duplicate values")

        #(2) encode columns
        encoded = {name: spec.encode(df[name]) for name, spec in columns.items()}
        labels = pd.factorize(df[label_col])[0] if label_col else None
        return cls(df[id_col].to_numpy(), encoded, labels)

    def __len__(self):
        return len(self.ids)
    
    def _getitem__(self, name):
        return self.columns[name]

    @classmethod
    def from_csv(cls, path, *, id_col, **kwargs):
        df = pd.read_csv(path, dtype={id_col: str})   # keep ids like "00123" intact
        return cls.from_frame(df, id_col=id_col, **kwargs)
    
    def take(self, idx):
        idx = np.asarray(idx)
        return Dataset(
            self.ids[idx],
            {name: col.take(idx) for name, col in self.columns.items()},
            None if self.labels is None else self.labels[idx],
        )


# =====================================================================
# Categorical Column Encoding
# =====================================================================

@dataclass(frozen=True, eq=False)
class CategoricalColumn:
    codes: np.ndarray    # one int per record, -1 = missing
    values: np.ndarray   # distinct normalised strings, sorted

    def __len__(self):
        return len(self.codes)
    def take(self, idx):
        return CategoricalColumn(self.codes[idx], self.values)

@dataclass(frozen=True)
class Categorical:
    normalizer: Callable[[str], str] = normalize
    def encode(self, raw: pd.Series) -> CategoricalColumn:
        return CategoricalColumn(*encode_strings(raw, self.normalizer))

# =====================================================================
# Numerical Column Encoding
# =====================================================================

# =====================================================================
# Text Column Encoding
# =====================================================================