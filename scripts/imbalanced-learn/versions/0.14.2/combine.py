"""Learn imblearn.combine in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.combine

imblearn.combine first over-samples the data with SMOTE. Then it cleans the
result with an under-sampler. SMOTE can make noisy samples near the class
border, and the cleaning step removes them.

Install:
    pip install imbalanced-learn==0.14.2
"""

import numpy as np
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from sklearn.datasets import make_classification

# Three classes with 10%, 30%, and 60% of the samples.
X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_classes=3,
    n_clusters_per_class=1,
    weights=[0.1, 0.3, 0.6],
    class_sep=0.8,
    random_state=0,
)
np.bincount(y)  # => array([ 30,  90, 180])

####################################################
## 1. SMOTEENN
####################################################

# SMOTEENN runs SMOTE, then EditedNearestNeighbours. ENN removes many
# samples. Thus the classes are not exactly balanced at the end.
smote_enn = SMOTEENN(random_state=0)
np.bincount(smote_enn.fit_resample(X, y)[1])  # => array([143,  98, 132])

# smote_ and enn_ are the fitted samplers. By default, ENN cleans all the
# classes (sampling_strategy="all").
smote_enn.smote_  # => SMOTE(random_state=0)
smote_enn.enn_  # => EditedNearestNeighbours(sampling_strategy='all')

# Give your own samplers with smote and enn.
custom_enn = SMOTEENN(
    smote=SMOTE(k_neighbors=3, random_state=0),
    enn=EditedNearestNeighbours(sampling_strategy="all", kind_sel="mode"),
)
np.bincount(custom_enn.fit_resample(X, y)[1])  # => array([164, 154, 147])

# If you give smote, its own sampling_strategy and random_state apply.
minority_only = SMOTEENN(smote=SMOTE(sampling_strategy="minority", random_state=0))
np.bincount(minority_only.fit_resample(X, y)[1])  # => array([143,  21, 136])

# smote must be a SMOTE instance. Other over-samplers raise an error.
# SMOTEENN(smote=BorderlineSMOTE()).fit_resample(X, y)
# Raises InvalidParameterError: The 'smote' parameter of SMOTEENN must be an
# instance of 'imblearn.over_sampling._smote.base.SMOTE' or None. ...

####################################################
## 2. SMOTETomek
####################################################

# SMOTETomek runs SMOTE, then removes the Tomek links. It removes fewer
# samples than SMOTEENN.
smote_tomek = SMOTETomek(random_state=0)
np.bincount(smote_tomek.fit_resample(X, y)[1])  # => array([170, 163, 169])
smote_tomek.smote_  # => SMOTE(random_state=0)
smote_tomek.tomek_  # => TomekLinks(sampling_strategy='all')

# sampling_strategy goes to the SMOTE step. tomek sets the cleaning step.
# n_jobs (default None) sets the number of parallel jobs.
custom_tomek = SMOTETomek(
    sampling_strategy={0: 100},
    tomek=TomekLinks(sampling_strategy="all"),
    n_jobs=1,
    random_state=0,
)
np.bincount(custom_tomek.fit_resample(X, y)[1])  # => array([ 92,  72, 162])
custom_tomek.smote_  # => SMOTE(random_state=0, sampling_strategy={0: 100})

####################################################
## 3. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/combine.html
# - User guide: https://imbalanced-learn.org/0.14/combine.html
