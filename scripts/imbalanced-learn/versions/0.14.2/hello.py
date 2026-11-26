"""Learn imbalanced-learn in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   hello (basic usage)

imbalanced-learn resamples datasets in which one class has many more samples
than the other classes. A sampler changes the number of samples with
fit_resample(). Use it with scikit-learn when a model ignores a small class.

Install:
    pip install imbalanced-learn==0.14.2
"""

import imblearn
import numpy as np
from imblearn.metrics import classification_report_imbalanced, geometric_mean_score
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import make_pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split

####################################################
## 1. The problem: an imbalanced dataset
####################################################

# The PyPI name is "imbalanced-learn". The import name is "imblearn".
imblearn.__version__  # => '0.14.2'

# Make a dataset with 95% of class 0 and 5% of class 1.
X, y = make_classification(
    n_samples=1000,
    n_features=4,
    n_informative=2,
    n_redundant=0,
    weights=[0.95, 0.05],
    flip_y=0,
    class_sep=0.5,
    random_state=0,
)
np.bincount(y)  # => array([950,  50])

# Use stratify=y to keep the same class ratio in the train and test sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    stratify=y,
    random_state=0,
)

# The accuracy is high, because the model predicts class 0 most of the time.
# The balanced accuracy (the mean recall of the classes) shows the problem.
model = LogisticRegression().fit(X_train, y_train)
model.score(X_test, y_test)  # => 0.964
balanced_accuracy_score(y_test, model.predict(X_test))  # => 0.7041316526610645

####################################################
## 2. Resample with fit_resample()
####################################################

# A sampler has fit_resample(X, y). It returns a new X and a new y.
# RandomOverSampler copies random samples of the small class.
over = RandomOverSampler(random_state=0)
X_over, y_over = over.fit_resample(X_train, y_train)
np.bincount(y_over)  # => array([712, 712])

# RandomUnderSampler removes random samples of the large class.
under = RandomUnderSampler(random_state=0)
X_under, y_under = under.fit_resample(X_train, y_train)
np.bincount(y_under)  # => array([38, 38])

# SMOTE makes new synthetic samples between neighbors of the small class.
X_smote, y_smote = SMOTE(random_state=0).fit_resample(X_train, y_train)
X_smote.shape  # => (1424, 4)

####################################################
## 3. Put the sampler in a pipeline
####################################################

# Use the Pipeline of imblearn, not the Pipeline of sklearn. It resamples
# only during fit(). predict() and score() use all the test samples.
pipe = make_pipeline(SMOTE(random_state=0), LogisticRegression())
pipe.fit(X_train, y_train)
pipe  # => Pipeline(steps=[('smote', SMOTE(random_state=0)),
#                          ('logisticregression', LogisticRegression())])
y_pred = pipe.predict(X_test)
balanced_accuracy_score(y_test, y_pred)  # => 0.7867647058823529

# In cross-validation, the pipeline resamples only the training folds.
# Thus the validation folds keep the real class ratio.
scores = cross_val_score(pipe, X, y, scoring="balanced_accuracy", cv=5)
scores.round(3)  # => array([0.818, 0.824, 0.729, 0.842, 0.837])

####################################################
## 4. Score a model on imbalanced data
####################################################

# The geometric mean of the recalls is low if one class has a low recall.
geometric_mean_score(y_test, y_pred)  # => np.float64(0.7859052479933757)

# The report adds the specificity (spe), the geometric mean (geo), and the
# index balanced accuracy (iba) to the usual metrics.
print(classification_report_imbalanced(y_test, y_pred))
# prints:
#                    pre       rec       spe        f1       geo       iba       sup
#
#           0       0.98      0.82      0.75      0.90      0.79      0.62       238
#           1       0.18      0.75      0.82      0.29      0.79      0.61        12
#
# avg / total       0.95      0.82      0.75      0.87      0.79      0.62       250

####################################################
## 5. Next steps
####################################################

# - under_sampling.py: Remove samples (random, NearMiss, Tomek links, and more).
# - over_sampling.py: Add samples (random, SMOTE and its variants, ADASYN).
# - combine.py: Over-sample, then clean (SMOTEENN, SMOTETomek).
# - ensemble.py: Ensembles that resample each estimator (balanced forests).
# - keras_part.py: Balanced mini-batches for Keras models.
# - tensorflow_part.py: Balanced mini-batches for TensorFlow models.
# - base.py: FunctionSampler, the base classes, and custom samplers.
# - pipeline.py: Pipeline and make_pipeline with samplers.
# - metrics.py: Metrics for imbalanced classification.
# - metrics_pairwise.py: The value difference metric for categorical data.
# - model_selection.py: InstanceHardnessCV.
# - datasets.py: make_imbalance and the benchmark datasets.
# - utils.py: Checks for sampling_strategy, targets, and estimators.

####################################################
## 6. References
####################################################

# - Getting started: https://imbalanced-learn.org/0.14/install.html
# - User guide: https://imbalanced-learn.org/0.14/user_guide.html
# - API reference: https://imbalanced-learn.org/0.14/references/index.html
# - Introduction: https://imbalanced-learn.org/0.14/introduction.html
# - Common pitfalls: https://imbalanced-learn.org/0.14/common_pitfalls.html
