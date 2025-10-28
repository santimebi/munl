### BEGIN SOLUTION

import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# ---------- 1) Preprocesamiento reutilizable ----------
def build_preprocessor(X, ordinal_features=None):
    if ordinal_features is None:
        ordinal_features = ['Power Level', 'Intelligence Level']
    # columnas numéricas y categóricas inferidas
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_all = [c for c in X.columns if c not in numeric_features]
    categorical_features = [c for c in categorical_all if c not in ordinal_features]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    ord_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ]) if ordinal_features else None

    transformers = [
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features)
    ]
    if ord_pipe is not None:
        transformers.append(("ord", ord_pipe, ordinal_features))

    pre = ColumnTransformer(transformers, remainder="drop")
    return pre

def do_main():
    # Si tenías ordinales en tu entrega anterior, ponlos aquí; si no, deja lista vacía
    ordinal_features = []  # e.g., ['person_education','previous_loan_defaults_on_file'] si existen en X
    pre = build_preprocessor(X, ordinal_features=ordinal_features)

    # ---------- 2) Pipeline base con un placeholder de modelo ----------
    pipe = Pipeline([
        ("pre", pre),
        ("model", LogisticRegression())  # se sobreescribe vía grid
    ])

    # ---------- 3) Grids específicos por modelo ----------
    param_grid = [
        # Logistic Regression (dos solvers para soportar L1/L2)
        {
            "model": [LogisticRegression(max_iter=5000, solver="liblinear", class_weight="balanced")],
            "model__penalty": ["l1", "l2"],
            "model__C": [0.01, 0.1, 1, 10],
            "model__tol": [1e-2, 1e-4, 1e-6],
        },
        {
            "model": [LogisticRegression(max_iter=5000, solver="lbfgs", class_weight="balanced")],
            "model__penalty": ["l2"],
            "model__C": [0.01, 0.1, 1, 10],
            "model__tol": [1e-2, 1e-4, 1e-6],
        },

        # SVC (RBF) — probability=True para ROC AUC
        {
            "model": [SVC(kernel="rbf", probability=True, class_weight="balanced")],
            "model__C": [0.1, 1, 10],
            "model__gamma": ["scale", 0.01, 0.1]
        },

        # Random Forest
        {
            "model": [RandomForestClassifier(random_state=0, n_jobs=-1, class_weight="balanced")],
            "model__n_estimators": [200, 500],
            "model__max_depth": [None, 6, 10],
            "model__min_samples_split": [2, 10],
            "model__min_samples_leaf": [1, 3]
        },

        # KNN
        {
            "model": [KNeighborsClassifier()],
            "model__n_neighbors": [3, 5, 11],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]  # Manhattan vs Euclidean
        },
    ]

    # ---------- 4) CV y métricas ----------
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    # Reutiliza 'folds' si lo tienes como lista de (train_idx, val_idx); si no, crea StratifiedKFold
    try:
        _ = folds  # noqa
        cv = folds
    except NameError:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        refit="roc_auc",
        n_jobs=-1,
        return_train_score=True,
        error_score="raise"
    )

    grid.fit(X, y)

    # ---------- 5) Resultados ordenados ----------
    results = pd.DataFrame(grid.cv_results_)
    results["model_name"] = results["param_model"].apply(lambda est: est.__class__.__name__)
    results = results.sort_values("rank_test_roc_auc").reset_index(drop=True)

    best_model = grid.best_estimator_
    best_params = grid.best_params_

    # Resumen de métricas del mejor (según roc_auc)
    top = results.iloc[0]
    best_scores = {
        "roc_auc": grid.best_score_,
        "f1": top["mean_test_f1"],
        "precision": top["mean_test_precision"],
        "recall": top["mean_test_recall"],
        "accuracy": top["mean_test_accuracy"],
    }

    print("Best model:", best_model)
    print("Best params:", best_params)
    print("Best CV scores:", best_scores)

    text_file = open("OutputAssignment2.txt", "w")

    text_file.write(f"Best model: {best_model}\n Best params: {best_params}\n Best CV scores: {best_scores}")

    text_file.close()

if __name__ == "__main__":
    do_main()

### END SOLUTION