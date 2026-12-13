"""Paso 3b. Sensibilidad: excluir las muertes por otras causas <= 60 meses.

Se reutilizan los hiperparámetros óptimos del análisis principal (results/modelos.joblib) y se
repite la validación cruzada 5x5 sobre la cohorte de sensibilidad (n = 1.756).

Requiere haber ejecutado antes 01_preparacion.py y 03_modelado.py.

Salidas:
    results/auc_cv_repetida_sens.csv
    reports/tables/t10_cv_repetida_sens.csv

Uso:
    cd src
    python 03b_sensibilidad.py
"""
import importlib
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from config import RES, SEMILLA, TAB

# Se reutilizan el diseño y el contraste estadístico del paso 3
# (el nombre empieza por un número, así que no se puede usar "import 03_modelado")
m03 = importlib.import_module("03_modelado")
REF, BASE, SIN_BASE = m03.REF, m03.BASE, m03.SIN_BASE


def cv_repetida_sensibilidad(modelos: dict, X: pd.DataFrame, y: np.ndarray) -> dict:
    """AUC de cada modelo (hiperparámetros fijos) en las 25 particiones de la cohorte de sensibilidad."""
    rcv = RepeatedStratifiedKFold(n_splits=m03.N_PLIEGUES, n_repeats=m03.N_REPETICIONES_CV,
                                  random_state=SEMILLA)
    pliegues = list(rcv.split(X, y))

    auc = {}
    for k, modelo in modelos.items():
        auc[k] = np.array([
            roc_auc_score(y[te], clone(modelo).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1])
            for tr, te in pliegues
        ])
        print(f"{k:28s} {auc[k].mean():.4f}", flush=True)

    pd.DataFrame(auc).to_csv(RES / "auc_cv_repetida_sens.csv", index=False)
    return auc


def tabla_sensibilidad(auc: dict, n: int) -> pd.DataFrame:
    """Diferencias frente al NPI y frente a C-NPI con el contraste t corregido de Nadeau y Bengio."""
    n_te = n // m03.N_PLIEGUES
    n_tr = n - n_te
    sin_dato = (np.nan, np.nan)

    filas = []
    for k, aucs in auc.items():
        conjunto, alg = m03.separar(k)
        dif_npi, p_npi = (m03.t_corregido(aucs - auc[REF], n_tr, n_te)
                          if conjunto != "NPI" else sin_dato)
        dif_base, p_base = (m03.t_corregido(aucs - auc[m03.clave(BASE, alg)], n_tr, n_te)
                            if conjunto not in SIN_BASE else sin_dato)
        filas.append({
            "conjunto": conjunto, "algoritmo": alg,
            "AUC_media": aucs.mean(), "AUC_DE": aucs.std(ddof=1),
            "dAUC_vs_NPI": dif_npi, "p_vs_NPI": p_npi,
            "dAUC_vs_CNPI": dif_base, "p_vs_CNPI": p_base,
        })

    res = pd.DataFrame(filas)
    res.to_csv(TAB / "t10_cv_repetida_sens.csv", index=False)
    return res


def main() -> None:
    warnings.filterwarnings("ignore")

    guardado = joblib.load(RES / "modelos.joblib")
    modelos, columnas = guardado["modelos"], guardado["X_tr"].columns
    d = pd.read_pickle(RES / "cohorte_sensibilidad.pkl")
    X, y = d[columnas], d["y"].values

    auc = cv_repetida_sensibilidad(modelos, X, y)
    print(tabla_sensibilidad(auc, len(y)).round(4).to_string())


if __name__ == "__main__":
    main()
