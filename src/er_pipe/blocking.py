from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from er_pipe.data import Categorical, Dataset, Numeric, Text  # Dataset needs porting into data.py first

# A spec is whichever encoding object declared for a column.
Spec = Categorical | Numeric | Text


@dataclass(frozen=True)
class BlockOn:
    column: tuple[tuple[str, Spec], ...]


def rule_keys(ds: Dataset, rule: BlockOn) -> tuple[np.ndarray, np.ndarray]:
    code_cols = [ds.get(name, spec).codes for name, spec in rule.column]
    codes = np.column_stack(code_cols).astype(np.int64)

    #code is -1 if raw value is null for the column. So we can only block if not -1 for all columns involved
    valid = (codes >= 0).all(axis=1)  

    #give key to each unique code (or row of codes), rows where one of the codes = -1 gets key -1 (blocks will be all rows with same key)
    _, inverse = np.unique(codes, axis=0, return_inverse=True)
    keys = inverse.reshape(-1).astype(np.int64)
    keys[~valid] = -1

    return keys, valid


def group_blocks(keys: np.ndarray, valid: np.ndarray) -> list[np.ndarray]:
    valid_rows = np.flatnonzero(valid)

    if valid_rows.size == 0:
        return []

    order = valid_rows[np.argsort(keys[valid_rows], kind="stable")]
    cut = np.flatnonzero(np.diff(keys[order])) + 1
    blocks = np.split(order, cut)

    return blocks



def check_block_sizes(blocks: list[np.ndarray], rule_index: int, max_block_size: int) -> None:
    """Raise ValueError if any block has more than max_block_size records.

    The message should name the rule and list the oversize blocks with their sizes.
    """

    for block in blocks:
        length = len(block)
        if length > max_block_size:
            raise ValueError(f"{rule_index} creates block greater than max_block_size = {max_block_size}")
 

def expand_block(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (i, j): every pair of records in one block, with i < j. Both int64.

    A block of size n gives n*(n-1)//2 pairs.
    """

    block_members = np.asarray(block, dtype=np.int64)
    p, q = np.triu_indices(len(block_members), k = 1)

    return block_members[p], block_members[q] 



def generate_pairs(ds: Dataset, rules: list[BlockOn], max_block_size: int = 15000,) -> tuple[np.ndarray, np.ndarray]:
    """Return (i, j) for all candidate pairs across all rules.
    """
    
    all_keys: list[np.ndarray] = []
    all_valid: list[np.ndarray] = []
    i_parts: list[np.ndarray] = []
    j_parts: list[np.ndarray] = []

    # loop through every rule to create blocks
    # for every rule, give a unique key to every unique row of code(s) in the column(s) involved in the rule. All rows with same key become one block
    for k, rule in enumerate(rules):
        #assign unique key to every unique row of code(s) of the column(s) involved in the blocking
        keys, valid = rule_keys(ds, rule)
        all_keys.append(keys)
        all_valid.append(valid)

        blocks = group_blocks(keys, valid)
        if not blocks:
            continue
        check_block_sizes(blocks, k, max_block_size)

        expanded = [expand_block(b) for b in blocks]
        i_k = np.concatenate([e[0] for e in expanded])
        j_k = np.concatenate([e[1] for e in expanded])

        # drop pairs that an earlier rule already produced
        seen = np.zeros(len(i_k), dtype=bool)
        for r in range(k):
            v = all_valid[r]
            seen |= v[i_k] & v[j_k] & (all_keys[r][i_k] == all_keys[r][j_k])
        keep = ~seen
        i_parts.append(i_k[keep])
        j_parts.append(j_k[keep])
    
    if not i_parts:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy()
    return np.concatenate(i_parts), np.concatenate(j_parts)




