### BEGIN SOLUTION
# --- imports (idénticos + make_scorer para recall) ---
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, make_scorer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
import numpy as np
import pandas as pd

def do_main():
    # -----------------------------
    # 1) Tu preprocesado TAL CUAL
    # -----------------------------
    X = df.drop(columns=["person_name", 'bank_name'])
    y = df['loan_status']

    ordinal_features = ['person_education','previous_loan_defaults_on_file']
    categorical_features = list(set(X.columns[X.dtypes == 'object'].to_list()) - set(ordinal_features))
    numeric_features = X.columns[X.dtypes != 'object'].to_list()

    categorical_pipeline = Pipeline([
        ('categorical_imputer', SimpleImputer(strategy='most_frequent')),
        ('categorical_encoder', OneHotEncoder(sparse_output=False))
    ])

    ordinal_pipeline = Pipeline([
        ('ordinal_imputer', SimpleImputer(strategy='most_frequent')),
        ('ordinal_encoder', OrdinalEncoder())
    ])

    transformer = ColumnTransformer([
        ('categorical_transformations', categorical_pipeline, categorical_features),
        ('ordinal_transformations', ordinal_pipeline, ['person_education', 'previous_loan_defaults_on_file']),
        ('numeric_transformations', SimpleImputer(strategy='mean'), numeric_features),
    ], remainder='passthrough', verbose_feature_names_out=False)

    pre_steps = [
        ('transformer', transformer),
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=10)),
    ]

    # Si y es texto ("Yes"/"No"), mapea a {0,1} para que pos_label=1 tenga sentido:
    if y.dtype == 'O':
        # Ajusta las etiquetas a tu conveniencia
        positives = {'Yes', 'Y', 'Approved', 1, '1', True}
        y = y.apply(lambda v: 1 if v in positives else 0).astype(int)

    # -----------------------------
    # 2) Split + CV
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Scorer de RECALL (clase positiva = 1)
    recall_scorer = make_scorer(recall_score, pos_label=1, zero_division=0)

    # -----------------------------
    # 3) Grid sencillo multi-modelo
    # -----------------------------
    pipe_gs = Pipeline(pre_steps + [('clf', LogisticRegression(max_iter=1000))])

    param_grid = [
        {
            'clf': [LogisticRegression(max_iter=1000)],
            'clf__C': [0.1, 1, 10],
            'clf__solver': ['liblinear', 'lbfgs'],
        },
        {
            'clf': [DecisionTreeClassifier(random_state=42)],
            'clf__max_depth': [None, 3, 5, 7],
            'clf__criterion': ['gini', 'entropy'],
            'clf__splitter': ['best', 'random'],
            'clf__max_features': ['sqrt', 'log2'],
        },
        {
            'clf': [RandomForestClassifier(n_estimators=200, random_state=42)],
            'clf__max_depth': [None, 10],
            'clf__max_features': ['sqrt', 'log2'],
        },
        {
            'clf': [SVC()],
            'clf__C': [0.1, 1, 10],
            'clf__kernel': ['linear', 'rbf'],
        },
    ]

    gs = GridSearchCV(
        estimator=pipe_gs,
        param_grid=param_grid,
        scoring=recall_scorer,   # <<--- selecciona por RECALL
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0
    )

    gs.fit(X_train, y_train)

    print("Best model (by RECALL):", gs.best_estimator_['clf'].__class__.__name__)
    print("Best params:", gs.best_params_)
    print("Best CV RECALL:", gs.best_score_)

    # -----------------------------
    # 4) Métricas en test (para informar)
    # -----------------------------
    y_pred = gs.predict(X_test)
    print("Test Recall:",    recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    print("Test Precision:", precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    print("Test F1:",        f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    print("Test Accuracy:",  accuracy_score(y_test, y_pred))


    text_file = open("OutputAssignment2.txt", "w")

    text_file.write(f"Best model: {best_model}\n Best params: {best_params}\n Best CV scores: {best_scores}")

    text_file.close()

if __name__ == "__main__":
    do_main()

### END SOLUTION