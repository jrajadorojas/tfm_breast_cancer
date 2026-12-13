"""Paso 5. Análisis de sensibilidad con supervivencia: Cox de riesgos específicos por causa.

Usa a TODAS las pacientes con seguimiento (incluidas las vivas con < 5 años, que aquí
aportan información como censuradas) y trata la muerte por otras causas como censura.
El seguimiento se trunca administrativamente a 60 meses para alinear el horizonte.

Para que el modelo de Cox sea estimable, la expresión génica (489 genes) se resume en sus
20 primeros componentes principales, ajustados solo con el entrenamiento.

Requiere haber ejecutado antes 01_preparacion.py.

Salidas:
    reports/tables/t16_cox_cindex.csv

Uso:
    cd src
    python 05_cox.py
"""
import importlib
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from config import CONJUNTOS, EXPR, HORIZONTE_MESES, SEMILLA, TAB
from modelos import preprocesador
from utils import c_harrell

# El nombre del módulo empieza por un número, así que no se puede usar "import 01_preparacion"
prep = importlib.import_module("01_preparacion")

TAMANO_PRUEBA = 0.25
N_COMPONENTES = 20
COMPONENTES = [f"pc{i + 1}" for i in range(N_COMPONENTES)]
N_BOOTSTRAP = 500

# Regularización ridge ligera en los modelos con muchas columnas
UMBRAL_REGULARIZAR = 10
ALPHA_RIDGE = 0.01


# =============================================================================
# 1. Datos de supervivencia
# =============================================================================
def datos_supervivencia() -> pd.DataFrame:
    """Pacientes con seguimiento conocido, evento a 5 años y tiempo truncado a 60 meses."""
    df = prep.cargar_y_limpiar()
    d = df[df["tiempo_meses"].notna() & df["estado_vital"].notna()].copy()
    d["evento"] = ((d["estado_vital"] == prep.MUERTE_CANCER)
                   & (d["tiempo_meses"] <= HORIZONTE_MESES)).astype(int)
    # Truncamiento a 60 meses; 0,1 evita tiempos nulos en el modelo de Cox
    d["t"] = d["tiempo_meses"].clip(upper=HORIZONTE_MESES).clip(lower=0.1)
    return d


def anadir_componentes(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Añade los componentes principales de la expresión (PCA ajustado solo en entrenamiento)."""
    pca = PCA(n_components=N_COMPONENTES, random_state=SEMILLA).fit(tr[EXPR])
    tr = tr.join(pd.DataFrame(pca.transform(tr[EXPR]), index=tr.index, columns=COMPONENTES))
    te = te.join(pd.DataFrame(pca.transform(te[EXPR]), index=te.index, columns=COMPONENTES))
    return tr, te


def conjuntos_cox() -> dict:
    """Mismos conjuntos que el análisis principal, sustituyendo los genes por los componentes."""
    res = {}
    for nombre, v in CONJUNTOS.items():
        usa_expresion = any(c in EXPR for c in v["num"])
        num = [c for c in v["num"] if c not in EXPR] + (COMPONENTES if usa_expresion else [])
        res[nombre] = {"num": num, "cat": v["cat"]}
    return res


# =============================================================================
# 2. Ajuste de los modelos de Cox
# =============================================================================
def columnas_estimables(X: np.ndarray, nombres, categoricas: list) -> list[int]:
    """Índices de columnas sin colinealidad: se quitan las constantes y, en cada variable
    categórica, la primera categoría (que actúa como referencia)."""
    con_varianza = [i for i, _ in enumerate(nombres) if X[:, i].std() > 0]

    vistas, referencia = set(), set()
    for i in con_varianza:
        for c in categoricas:
            if nombres[i].startswith(c + "_") and c not in vistas:
                vistas.add(c)
                referencia.add(i)
    return [i for i in con_varianza if i not in referencia]


def ajustar_cox(tr: pd.DataFrame, te: pd.DataFrame, variables: dict) -> tuple[np.ndarray, int]:
    """Ajusta un Cox en entrenamiento. Devuelve el riesgo lineal en prueba y el n.º de parámetros."""
    pre = preprocesador(variables["num"], variables["cat"])
    X_tr = pre.fit_transform(tr)
    X_te = pre.transform(te)
    cols = columnas_estimables(X_tr, pre.get_feature_names_out(), variables["cat"])

    modelo = sm.PHReg(tr["t"].values, X_tr[:, cols], status=tr["evento"].values, ties="efron")
    if len(cols) > UMBRAL_REGULARIZAR:
        ajuste = modelo.fit_regularized(alpha=ALPHA_RIDGE, L1_wt=0.0)
    else:
        ajuste = modelo.fit()
    return X_te[:, cols] @ np.asarray(ajuste.params), len(cols)


# =============================================================================
# 3. Comparación frente al NPI
# =============================================================================
def ic_diferencia_c(te: pd.DataFrame, riesgo: np.ndarray, riesgo_npi: np.ndarray, rng) -> str:
    """IC 95 % bootstrap (pareado) de la diferencia del índice C frente al NPI."""
    t, e = te["t"].values, te["evento"].values
    difs = []
    for _ in range(N_BOOTSTRAP):
        i = rng.integers(0, len(te), len(te))
        difs.append(c_harrell(t[i], e[i], riesgo[i]) - c_harrell(t[i], e[i], riesgo_npi[i]))
    return f"{np.percentile(difs, 2.5):.3f} a {np.percentile(difs, 97.5):.3f}"


# =============================================================================
# Ejecución
# =============================================================================
def main() -> None:
    warnings.filterwarnings("ignore")

    d = datos_supervivencia()
    tr, te = train_test_split(d, test_size=TAMANO_PRUEBA, stratify=d["evento"], random_state=SEMILLA)
    tr, te = anadir_componentes(tr, te)
    print(f"Cohorte de supervivencia: {len(d)} pacientes, {d.evento.sum()} eventos a 5 años")

    filas, riesgos = [], {}
    for nombre, variables in conjuntos_cox().items():
        riesgos[nombre], n_parametros = ajustar_cox(tr, te, variables)
        filas.append({"conjunto": nombre, "n_parametros": n_parametros,
                      "C_Harrell_prueba": c_harrell(te["t"], te["evento"], riesgos[nombre])})
    res = pd.DataFrame(filas)

    rng = np.random.default_rng(SEMILLA)
    res["dC_vs_NPI_IC95"] = [ic_diferencia_c(te, riesgos[c], riesgos["NPI"], rng)
                             for c in res["conjunto"]]

    res.to_csv(TAB / "t16_cox_cindex.csv", index=False)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
