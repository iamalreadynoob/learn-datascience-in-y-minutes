"""Learn sklearn.callback in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.callback

sklearn.callback runs your code at the start and at the end of each task of
fit(). Use it to show progress, to log a score at each iteration, or to stop
fit early. The callback API is experimental and can change with no warning.

Install:
    pip install scikit-learn==1.9.1
    pip install pandas rich
"""

from typing import Self

import numpy as np
from numpy.typing import NDArray
from sklearn.callback import (
    AutoPropagatedCallback,
    CallbackContext,
    CallbackSupportMixin,
    FitCallback,
    ProgressBar,
    ScoringMonitor,
    ScoringMonitorLog,
    with_callbacks,
)
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

X, y = load_iris(return_X_y=True)

####################################################
## 1. Log a score at each iteration
####################################################

# New in 1.9. Set callbacks with set_callbacks(). It returns the estimator.
# Only some estimators support callbacks, for example LogisticRegression
# (solver="lbfgs"), Pipeline, StandardScaler, and the search estimators.
monitor = ScoringMonitor(scoring="accuracy")
model = LogisticRegression(max_iter=200).set_callbacks(monitor)
model.fit(X, y)  # => LogisticRegression(max_iter=200)

# get_logs() returns the log of the most recent fit (a run).
log = monitor.get_logs()
isinstance(log, ScoringMonitorLog)  # => True
log.estimator_name  # => 'LogisticRegression'

# data has one dict for each task. The first task is the full fit.
# The other tasks are the lbfgs iterations.
log.data[0]["task_name"], round(log.data[0]["accuracy"], 3)  # => ('fit', 0.973)
log.data[1]["task_name"], round(log.data[1]["accuracy"], 3)  # => ('lbfgs-iter', 0.333)

# data_as_pandas gives the same data as a DataFrame. There is one column
# for each score.
frame = log.data_as_pandas
frame.shape  # => (112, 7)
frame.columns[-1]  # => 'accuracy'
print(frame[["task_name", "task_id", "accuracy"]].head(3).round(3))
# prints:
#     task_name  task_id  accuracy
# 0         fit        0     0.973
# 1  lbfgs-iter        0     0.333
# 2  lbfgs-iter        1     0.333

# select="all" returns a list with one log for each run.
model.fit(X, y)  # => LogisticRegression(max_iter=200)
len(monitor.get_logs(select="all"))  # => 2

####################################################
## 2. Use callbacks with meta-estimators
####################################################

# A regular callback on a sub-estimator runs in each clone of it.
monitor = ScoringMonitor(scoring="accuracy")
logreg = LogisticRegression(max_iter=200).set_callbacks(monitor)
search = GridSearchCV(logreg, {"C": [0.1, 1.0]}, cv=3)
search.fit(X, y)  # => GridSearchCV(cv=3, estimator=LogisticRegression(max_iter=200),
#                                   param_grid={'C': [0.1, 1.0]})

# The run is the fit of the outermost estimator (the search).
monitor.get_logs().estimator_name  # => 'GridSearchCV'

# ProgressBar is an auto-propagated callback. Set it on the outermost
# estimator. It needs the "rich" package and draws bars in the terminal.
# max_propagation_depth=1 (the default) also shows one level of sub-estimators.
progress = ProgressBar(max_propagation_depth=0)
progress.max_propagation_depth  # => 0
search.set_callbacks(progress)

# The callback protocols tell the type of a callback.
isinstance(progress, AutoPropagatedCallback)  # => True
isinstance(progress, FitCallback)  # => True
isinstance(monitor, AutoPropagatedCallback)  # => False

####################################################
## 3. Write a callback
####################################################


# A callback follows the FitCallback protocol: setup(), on_fit_task_begin(),
# on_fit_task_end(), and teardown(). scikit-learn calls the hooks with
# keyword arguments. Thus keep the names "estimator" and "context".
# A hook can also ask for X, y, metadata, or fitted_estimator.
class StopAfter:
    def __init__(self, max_tasks: int) -> None:
        self.max_tasks = max_tasks
        self.task_names: list[str] = []

    def setup(self, estimator: object, context: CallbackContext) -> None:
        pass

    def on_fit_task_begin(self, estimator: object, context: CallbackContext) -> None:
        pass

    # Return True to stop the current loop of iterations.
    def on_fit_task_end(self, estimator: object, context: CallbackContext) -> bool:
        self.task_names.append(f"{type(estimator).__name__}:{context.task_name}")
        return len(self.task_names) >= self.max_tasks

    def teardown(self, estimator: object, context: CallbackContext) -> None:
        pass


stopper = StopAfter(max_tasks=5)
isinstance(stopper, FitCallback)  # => True

####################################################
## 4. Add callback support to an estimator
####################################################


# CallbackSupportMixin gives set_callbacks(). Put @with_callbacks on fit().
# It calls teardown() of the callbacks, also if fit() raises an error.
class MeanIterator(CallbackSupportMixin):  # type: ignore[misc]
    def __init__(self, max_iter: int = 10) -> None:
        self.max_iter = max_iter

    @with_callbacks  # type: ignore[untyped-decorator]
    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> Self:
        # The root context is the full fit. Each subcontext is one iteration.
        context = self._init_callback_context(max_subtasks=self.max_iter)
        context.call_on_fit_task_begin(estimator=self, X=X, y=y)
        self.n_iter_ = 0
        for _ in range(self.max_iter):
            subcontext = context.subcontext(task_name="iteration")
            subcontext.call_on_fit_task_begin(estimator=self, X=X, y=y)
            self.n_iter_ += 1
            # call_on_fit_task_end() is True if a callback asks to stop.
            if subcontext.call_on_fit_task_end(estimator=self, X=X, y=y):
                break
        context.call_on_fit_task_end(estimator=self, X=X, y=y)
        return self


estimator = MeanIterator(max_iter=10).set_callbacks(stopper)
estimator.fit(X, y).n_iter_  # => 5
stopper.task_names[0]  # => 'MeanIterator:iteration'

####################################################
## 5. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.callback.html
# - User guide: https://scikit-learn.org/1.9/callbacks.html
# - Develop callbacks: https://scikit-learn.org/1.9/developers/callbacks.html
