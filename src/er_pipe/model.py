# #note from lightgbm documentation
# Optimal Split for Categorical Features
# It is common to represent categorical features with one-hot encoding, but this approach is suboptimal for tree learners. Particularly for high-cardinality categorical features, a tree built on one-hot features tends to be unbalanced and needs to grow very deep to achieve good accuracy.

# Instead of one-hot encoding, the optimal solution is to split on a categorical feature by partitioning its categories into 2 subsets. If the feature has k categories, there are 2^(k-1) - 1 possible partitions. But there is an efficient solution for regression trees[8]. It needs about O(k * log(k)) to find the optimal partition.

# The basic idea is to sort the categories according to the training objective at each split. More specifically, LightGBM sorts the histogram (for a categorical feature) according to its accumulated values (sum_gradient / sum_hessian) and then finds the best split on the sorted histogram.


from __future__ import annotations

from dataclasses import dataclass

from typing import Any

import lightgbm as lgb
import numpy as np
from hyperopt import Trials, fmin, hp, space_eval, tpe
from hyperopt.pyll import scope
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from er_pipe.pairwise import PairFeatures

@dataclass
class Model:
    estimator: Any | None = None
    search_space: dict[str, Any] | None = None
    monotone_constraints: list[int] | None = None
    n_estimators: int = 3000
    n_iter: int = 50
    n_jobs: int = -1 #feel like i should set default here to -1
    tree_learner: str="serial" #s2and is data, but I don't have distributed machines access
    random_state: int= 42
    early_stopping_rounds: int = 100

    
    best_params: dict | None = None
    hyperopt_trials_store: Trials | dict[Any, Any] | None = None
    classifier: Any | None = None

    def __post_init__(self) -> None:
        if self.estimator is None:
            self.estimator = lgb.LGBMClassifier(
                objective="binary",
                metric="average_precision",  #s2and does auc and samples equally from positives and negatives. Or could use average precision and stratify between block instead? Try both
                n_estimators=self.n_estimators,
                n_jobs=self.n_jobs,
                verbose=1, #TODO: should be -1, but I want to see the logs rn
                tree_learner=self.tree_learner,
                random_state=self.random_state,
            )
        else:
            self.estimator = clone(self.estimator)

        if self.monotone_constraints is not None:
            self.estimator.set_params(
                monotone_constraints=self.monotone_constraints,
                monotone_constraints_method="advanced"
            )

        #s2and's search space. Need to figure out what to take away for mien
        if self.search_space is None:
            self.search_space = {
                "learning_rate": hp.loguniform("learning_rate", -7, -1), #prob too large, will try a smaller range, removing n_estimators from space and eaerly stopping with validation set
                "num_leaves": scope.int(hp.qloguniform("num_leaves", 2, 7, 1)),

                # #column and pair sampling to reduce overfitting (will start without just to test model works)
                # "subsample": hp.uniform("subsample", 0.6, 1),        # Caps below 1.0 to enforce regularization
                # "subsample_freq": hp.choice("subsample_freq", [1, 3, 5]),
                # "colsample_bytree": hp.uniform("colsample_bytree", 0.6, 1),
                
                #leaf control - need to adjust to my training_size. Bot sure yet.
                "min_child_samples": scope.int(hp.qloguniform("min_child_samples", 2, 9, 1)),
                "min_child_weight": hp.loguniform("min_child_weight", -16, 4),

                #regularization
                "reg_alpha": hp.loguniform("reg_alpha", -8, 2),
                "reg_lambda": hp.loguniform("reg_lambda", -8, 2),
                
                # "max_depth": scope.int(hp.quniform("max_depth", 1, 100, 1)), #dont think I need max depth when max # leaves already exists
                # "min_split_gain": hp.uniform("min_split_gain", 0, 2), #idk too much regularization
        
            }

    def fit(
        self,
        X_train: np.ndarray[Any, Any] | None | Any,
        y_train: np.ndarray[Any, Any] | None | Any,
        X_val: np.ndarray[Any, Any] | None | Any,
        y_val: np.ndarray[Any, Any] | None | Any,
    ) -> Trials | dict[Any, Any]:

        space = dict(self.search_space or {})

        if self.monotone_constraints is not None and space:
            space["monotone_penalty"] = hp.uniform("monotone_penalty", 0, 5)

        if len(space) > 0:

            def obj(params: dict[str, Any]) -> float:
                self.estimator.set_params(**params)
                self.estimator.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)])
                y_pred_proba = self.estimator.predict_proba(X_val)[:, 1]
                return -average_precision_score(y_val, y_pred_proba)

            self.hyperopt_trials_store = Trials()
            fmin(
                fn=obj,
                space=space,
                algo=tpe.suggest,
                max_evals=self.n_iter,
                trials=self.hyperopt_trials_store,
                rstate=np.random.default_rng(self.random_state),
            )
            assert isinstance(self.hyperopt_trials_store, Trials)
            self.best_params = space_eval(space, self.hyperopt_trials_store.argmin)
            self.estimator.set_params(**self.best_params)
        else:
            self.best_params = {}
            self.hyperopt_trials_store = {}

        # refitting but only on training data so as not to leak anything
        self.estimator.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)])
        self.classifier = self.estimator
        assert self.hyperopt_trials_store is not None
        return self.hyperopt_trials_store

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.classifier is not None, "call fit first"
        return self.classifier.predict_proba(X)


def fit_model(train: PairFeatures, val: PairFeatures, **kwargs: Any) -> Model:
    model = Model(monotone_constraints=list(train.signs), **kwargs)
    model.fit(train.X, train.y, val.X, val.y)
    return model

def predict(model: Model, pf: PairFeatures) -> np.ndarray:
    return model.predict_proba(pf.X)[:,1]
