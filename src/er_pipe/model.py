from __future__ import annotations

from dataclasses import dataclass

from typing import Any

import lightgmb as lgb
import numpy as np
from hyperopt import Trials, fmin, hp, space_eval, tpe
from hyperopt.pyll import scope

@dataclass
class Model:
    estimator: Any | None = None
    search_space: dict[str, Any] | None = None
    monotone_constraints: str | None = None
    n_iter: int = 50
    n_jobs: int = 16
    random_state = 42

    if estimator is None:
        if estimator is None:
            estimator = lgb.LGBMClassifier(
                objective="binary",
                metric="auc",  # lightgbm doesn't do F1 directly
                n_jobs=n_jobs, #? not sure if necess.
                verbose=-1,
                tree_learner="data",
                random_state=random_state,
            )
        else:
            estimator = clone(estimator)

        #s2and's search space. Need to figure out what to take away for mien
        if search_space is None:
            search_space = {
                "learning_rate": hp.loguniform("learning_rate", -7, 0),
                "num_leaves": scope.int(hp.qloguniform("num_leaves", 2, 7, 1)),
                "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1),
                "subsample": hp.uniform("subsample", 0.5, 1),
                "min_child_samples": scope.int(hp.qloguniform("min_child_samples", 3, 9, 1)),
                "min_child_weight": hp.loguniform("min_child_weight", -16, 5),
                "reg_alpha": hp.loguniform("reg_alpha", -16, 2),
                "reg_lambda": hp.loguniform("reg_lambda", -16, 2),
                "n_estimators": scope.int(hp.quniform("n_estimators", 1000, 2500, 1)),
                "max_depth": scope.int(hp.quniform("max_depth", 1, 100, 1)),
                "min_split_gain": hp.uniform("min_split_gain", 0, 2),
            }
        else:
            self.search_space = search_space








# def fit_model(train: PairFeatures, val: PairFeatures) -> Model   # signs become monotone constraints
# def predict(model, pf: PairFeatures) -> np.ndarray 