import numpy as np

def split_groups(ds, *, fractions: list, seed: int = 123) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splits all data into train/val/test groups - NO SAMPLING"""


    if len(fractions) != 3 or min(fractions) < 0:
        raise ValueError("Must provide 3 non-neg fractions for split groups")
    if (fractions[0] + fractions[1] + fractions[2] != 1):
        raise ValueError("Must provide 3 fractions that add up to 1 for split groups")

    n = len(ds)
    labels = ds.labels.copy()

    rng = np.random.default_rng(seed)
    groups, inverse, sizes = np.unique(labels, return_inverse = True, return_counts = True)

    #Shuffle the groups, 
    order = rng.permutation(len(groups))
    start_index = np.empty_like(sizes)
    start_index[0] = 0
    np.cumsum(sizes[order][:-1], out=start_index[1:])

    #then esure to put each eleemnt of a group in the same split 
    train_end = fractions[0] * n
    val_end = (fractions[0] + fractions[1]) * n
    assigned_set = np.where(start_index < train_end, 0, np.where(start_index < val_end, 1, 2))


    #TODO: should change this group splitting so large groups can't force us to skip a test/val set
    group_split = np.empty(len(groups), dtype=np.int64)
    group_split[order] = assigned_set
    record_split = group_split[inverse]  

    train_idx = np.flatnonzero(record_split == 0)
    val_idx = np.flatnonzero(record_split == 1)
    test_idx = np.flatnonzero(record_split == 2)
    return train_idx, val_idx, test_idx

def sample_training_pairs():
    ...

    #need to implement a sampler like s2and for training data. set a limit on the max pairs we can have in a test/val/train set






