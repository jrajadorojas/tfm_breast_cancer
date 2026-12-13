"""Definición de preprocesado, algoritmos y espacios de hiperparámetros."""
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from config import SEMILLA

ASIMETRICAS = {"ganglios_positivos", "tamano_tumor_mm", "n_mutaciones"}


def preprocesador(num, cat):
    asim = [c for c in num if c in ASIMETRICAS]
    resto = [c for c in num if c not in ASIMETRICAS]
    trans = []
    if asim:
        trans.append(("num_log", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("esc", StandardScaler())]), asim))
    if resto:
        trans.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("esc", StandardScaler())]), resto))
    if cat:
        trans.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Desconocido")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(trans, verbose_feature_names_out=False)


def algoritmos(ratio_neg_pos):
    return {
        "LR": (LogisticRegression(solver="liblinear", max_iter=5000),
               {"clf__C": loguniform(1e-3, 1e1), "clf__l1_ratio": [0, 1]}),  # 0 = L2 (ridge), 1 = L1 (lasso)
        "RF": (RandomForestClassifier(n_estimators=400, random_state=SEMILLA, n_jobs=-1),
               {"clf__max_depth": [3, 4, 5, 6, 8, None], "clf__min_samples_leaf": randint(5, 60),
                "clf__max_features": ["sqrt", 0.1, 0.3, 0.5], "clf__class_weight": [None, "balanced_subsample"]}),
        "XGB": (XGBClassifier(eval_metric="logloss", random_state=SEMILLA, n_jobs=4, tree_method="hist"),
                {"clf__n_estimators": randint(100, 600), "clf__max_depth": randint(2, 6),
                 "clf__learning_rate": loguniform(0.01, 0.2), "clf__subsample": uniform(0.6, 0.4),
                 "clf__colsample_bytree": uniform(0.5, 0.5), "clf__min_child_weight": randint(1, 20),
                 "clf__reg_lambda": loguniform(0.1, 20)}),
        "MLP": (MLPClassifier(max_iter=2000, early_stopping=True, validation_fraction=0.15,
                              n_iter_no_change=30, random_state=SEMILLA),
                {"clf__hidden_layer_sizes": [(8,), (16,), (32,), (16, 8), (32, 16)],
                 "clf__alpha": loguniform(1e-4, 10), "clf__learning_rate_init": loguniform(1e-4, 1e-2)}),
    }


def pipeline(num, cat, clf):
    return Pipeline([("prep", preprocesador(num, cat)), ("clf", clf)])
