"""Paso 3. Entrenamiento, ajuste de hiperparámetros y evaluación de los modelos.

Para cada conjunto de predictores (config.CONJUNTOS) y cada algoritmo (LR, RF, XGB, MLP):
    1. Ajuste de hiperparámetros con búsqueda aleatoria + CV estratificada de 5 pliegues
       sobre el 75 % de entrenamiento.
    2. Evaluación única en el 25 % de prueba: AUC con IC 95 % bootstrap, AUPRC, Brier,
       calibración y métricas con el umbral de Youden.
    3. Validación cruzada repetida 5x5 sobre toda la cohorte (evaluación principal) con el
       contraste t corregido de Nadeau y Bengio.

Nota: la validación cruzada repetida NO está anidada. Los hiperparámetros se eligen una sola vez
con el 75 % de entrenamiento y se reutilizan en los 25 pliegues, de modo que esas pacientes también
aparecen en pliegues de prueba. Esto favorece ligeramente a los modelos ajustados frente al NPI
(sin hiperparámetros); la memoria lo recoge como limitación (apartado 7.4).

Requiere haber ejecutado antes 01_preparacion.py.

Salidas (sufijo "_sens" en el escenario de sensibilidad):
    results/modelos.joblib, hiperparametros.json, auc_bootstrap.npy, auc_cv_repetida.csv
    results/mejor_por_conjunto.json, predicciones_prueba.csv        (solo principal)
    reports/tables/t08_particion.csv ... t11_comparaciones_pareadas.csv
    reports/figures/f11_roc_prueba.png ... f15_curva_decision.png     (solo principal)

Uso:
    cd src
    python 03_modelado.py [principal|sensibilidad]      (unos 60 minutos)
"""
import json
import sys
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from config import CONJUNTOS, FIG, RES, SEMILLA, TAB
from modelos import algoritmos, pipeline
from utils import GRIS, PALETA, beneficio_neto, calibracion, estilo, metricas

# --- Diseño experimental ---
TAMANO_PRUEBA = 0.25
N_PLIEGUES = 5
N_ITER_BUSQUEDA = 25
N_REPETICIONES_CV = 5
N_BOOTSTRAP = 2000

ALGORITMOS = ["LR", "RF", "XGB", "MLP"]
REF = "NPI | LR"            # modelo de referencia clínica
BASE = "C-NPI"              # mismas variables que el NPI, combinadas por el algoritmo
SIN_BASE = ("NPI", "C-NPI")  # conjuntos que no se comparan frente a C-NPI

# Comparaciones pareadas adicionales (conjunto A frente a conjunto B, mismo algoritmo)
PARES = [
    ("C-NPI+Gen", "C-NPI+Firmas"),
    ("C-NPI+Expr", "C-NPI+Firmas"),
    ("C-NPI+Mut", "C-NPI"),
    ("C-NPI+Clin+Gen", "C-NPI+Clin"),
    ("C-NPI+Expr", "C-NPI"),
]


# =============================================================================
# Utilidades
# =============================================================================
def clave(conjunto: str, algoritmo: str) -> str:
    """Identificador de un modelo, p. ej. 'C-NPI+Gen | XGB'."""
    return f"{conjunto} | {algoritmo}"


def separar(k: str) -> tuple[str, str]:
    """'C-NPI+Gen | XGB' -> ('C-NPI+Gen', 'XGB')."""
    conjunto, algoritmo = k.split(" | ")
    return conjunto, algoritmo


def _ic95(x: np.ndarray) -> str:
    """Intervalo percentil 2,5-97,5 como texto."""
    return f"{np.percentile(x, 2.5):.3f}-{np.percentile(x, 97.5):.3f}"


def _a_python(v):
    """Convierte escalares de NumPy en tipos nativos para poder guardarlos en JSON."""
    return v.item() if isinstance(v, (np.floating, np.integer)) else v


def _guardar_json(obj, nombre: str, **kwargs) -> None:
    with open(RES / nombre, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, **kwargs)


# =============================================================================
# 1. Datos y partición
# =============================================================================
def cargar_datos(escenario: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Cohorte del escenario con todas las variables que usa algún conjunto."""
    d = pd.read_pickle(RES / f"cohorte_{escenario}.pkl")
    todas = sorted({c for v in CONJUNTOS.values() for c in v["num"] + v["cat"]})
    return d[todas], d["y"].values


def guardar_particion(y_tr: np.ndarray, y_te: np.ndarray, suf: str) -> None:
    pd.DataFrame({
        "conjunto": ["entrenamiento", "prueba"],
        "n": [len(y_tr), len(y_te)],
        "eventos": [y_tr.sum(), y_te.sum()],
        "prevalencia": [y_tr.mean(), y_te.mean()],
    }).to_csv(TAB / f"t08_particion{suf}.csv", index=False)


# =============================================================================
# 2. Ajuste de los modelos
# =============================================================================
def ajustar_modelos(X_tr, y_tr, X_te, y_te) -> dict:
    """Ajusta todos los modelos y devuelve modelos, predicciones e hiperparámetros.

    - NPI: regresión logística prácticamente sin penalización con la puntuación como
      única variable (solo transforma el NPI en probabilidad).
    - Resto: búsqueda aleatoria de hiperparámetros maximizando el AUC en CV de 5 pliegues.
    """
    cv = StratifiedKFold(N_PLIEGUES, shuffle=True, random_state=SEMILLA)
    catalogo = algoritmos((y_tr == 0).sum() / y_tr.sum())

    modelos, preds_te, oof_tr, hiperparametros, auc_cv = {}, {}, {}, {}, {}

    for conjunto, variables in CONJUNTOS.items():
        algs = {"LR": catalogo["LR"]} if conjunto == "NPI" else catalogo
        for alg, (clf, espacio) in algs.items():
            k = clave(conjunto, alg)
            t0 = time.time()
            pipe = pipeline(variables["num"], variables["cat"], clone(clf))

            if conjunto == "NPI":
                pipe.set_params(clf__C=1e6, clf__l1_ratio=0)
                mejor, params = pipe.fit(X_tr, y_tr), {}
                auc_cv[k] = np.nan
            else:
                busqueda = RandomizedSearchCV(pipe, espacio, n_iter=N_ITER_BUSQUEDA, scoring="roc_auc",
                                              cv=cv, random_state=SEMILLA, n_jobs=-1, refit=True)
                busqueda.fit(X_tr, y_tr)
                mejor, params = busqueda.best_estimator_, busqueda.best_params_
                auc_cv[k] = busqueda.best_score_

            modelos[k] = mejor
            hiperparametros[k] = {p.replace("clf__", ""): _a_python(v) for p, v in params.items()}
            preds_te[k] = mejor.predict_proba(X_te)[:, 1]
            # Predicciones fuera de pliegue en entrenamiento: para fijar el umbral sin mirar la prueba
            oof_tr[k] = cross_val_predict(clone(mejor), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]

            print(f"  {k:28s} AUC-CV={auc_cv[k]:.3f}  "
                  f"AUC-test={roc_auc_score(y_te, preds_te[k]):.3f}  ({time.time() - t0:.0f}s)")

    return {"modelos": modelos, "preds_te": preds_te, "oof_tr": oof_tr,
            "hiperparametros": hiperparametros, "auc_cv": auc_cv}


# =============================================================================
# 3. Evaluación en el conjunto de prueba
# =============================================================================
def bootstrap_auc(y_te: np.ndarray, preds_te: dict) -> dict:
    """AUC de cada modelo en N_BOOTSTRAP remuestreos, los MISMOS para todos (comparación pareada)."""
    rng = np.random.default_rng(SEMILLA)
    indices = [rng.integers(0, len(y_te), len(y_te)) for _ in range(N_BOOTSTRAP)]
    indices = [i for i in indices if 0 < y_te[i].sum() < len(i)]  # ambas clases presentes
    return {k: np.array([roc_auc_score(y_te[i], p[i]) for i in indices])
            for k, p in preds_te.items()}


def umbral_youden(y: np.ndarray, p: np.ndarray) -> float:
    """Umbral que maximiza sensibilidad + especificidad - 1."""
    fpr, tpr, umbrales = roc_curve(y, p)
    return umbrales[np.argmax(tpr - fpr)]


def tabla_metricas_prueba(y_tr, y_te, ajuste: dict, auc_boot: dict, suf: str) -> pd.DataFrame:
    preds_te, oof_tr, auc_cv = ajuste["preds_te"], ajuste["oof_tr"], ajuste["auc_cv"]
    auc_ref = roc_auc_score(y_te, preds_te[REF])

    filas = []
    for k, p in preds_te.items():
        conjunto, alg = separar(k)
        m = metricas(y_te, p)
        intercepto, pendiente = calibracion(y_te, p)

        u = umbral_youden(y_tr, oof_tr[k])
        tn, fp, fn, tp = confusion_matrix(y_te, (p >= u).astype(int)).ravel()

        lo, hi = np.percentile(auc_boot[k], [2.5, 97.5])
        dif_npi = auc_boot[k] - auc_boot[REF]
        base = clave(BASE, alg)
        con_base = base in auc_boot and conjunto not in SIN_BASE
        dif_base = auc_boot[k] - auc_boot[base] if con_base else None

        filas.append({
            "conjunto": conjunto, "algoritmo": alg,
            "AUC_CV": auc_cv[k], "AUC": m["AUC"], "AUC_IC95": f"{lo:.3f}-{hi:.3f}",
            "AUPRC": m["AUPRC"], "Brier": m["Brier"],
            "cal_intercepto": intercepto, "cal_pendiente": pendiente,
            "umbral": u,
            "sensibilidad": tp / (tp + fn), "especificidad": tn / (tn + fp),
            "VPP": tp / (tp + fp) if tp + fp else np.nan, "VPN": tn / (tn + fn),
            "dAUC_vs_NPI": m["AUC"] - auc_ref,
            "dAUC_vs_NPI_IC95": _ic95(dif_npi),
            # p bilateral bootstrap: proporción de remuestreos en que la diferencia cambia de signo
            "p_vs_NPI": min(1, 2 * min((dif_npi <= 0).mean(), (dif_npi >= 0).mean())),
            "dAUC_vs_CNPI_mismo_alg": (None if dif_base is None
                                       else m["AUC"] - roc_auc_score(y_te, preds_te[base])),
            "dAUC_vs_CNPI_IC95": None if dif_base is None else _ic95(dif_base),
        })

    res = pd.DataFrame(filas)
    res.to_csv(TAB / f"t09_metricas_prueba{suf}.csv", index=False)
    return res


# =============================================================================
# 4. Validación cruzada repetida 5x5 (evaluación principal)
# =============================================================================
def cv_repetida(modelos: dict, X: pd.DataFrame, y: np.ndarray, suf: str) -> dict:
    """Reentrena cada configuración final en las MISMAS 25 particiones y devuelve sus AUC."""
    rcv = RepeatedStratifiedKFold(n_splits=N_PLIEGUES, n_repeats=N_REPETICIONES_CV,
                                  random_state=SEMILLA)
    pliegues = list(rcv.split(X, y))

    auc_rcv = {}
    for k, modelo in modelos.items():
        aucs = []
        for tr, te in pliegues:
            m = clone(modelo).fit(X.iloc[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
        auc_rcv[k] = np.array(aucs)

    pd.DataFrame(auc_rcv).to_csv(RES / f"auc_cv_repetida{suf}.csv", index=False)
    return auc_rcv


def t_corregido(dif: np.ndarray, n_tr: int, n_te: int) -> tuple[float, float]:
    """Contraste t remuestreado corregido de Nadeau y Bengio (2003).

    Corrige la infraestimación de la varianza debida al solapamiento entre los
    conjuntos de entrenamiento de los distintos pliegues. Devuelve (media, p).
    """
    J = len(dif)
    media, var = dif.mean(), dif.var(ddof=1)
    t = media / np.sqrt((1 / J + n_te / n_tr) * var)
    return media, 2 * stats.t.sf(abs(t), J - 1)


def tabla_cv_repetida(auc_rcv: dict, n: int, suf: str) -> pd.DataFrame:
    n_te = n // N_PLIEGUES
    n_tr = n - n_te

    filas = []
    for k, aucs in auc_rcv.items():
        conjunto, alg = separar(k)
        dif_npi, p_npi = (t_corregido(aucs - auc_rcv[REF], n_tr, n_te)
                          if k != REF else (0, np.nan))
        if conjunto not in SIN_BASE:
            dif_base, p_base = t_corregido(aucs - auc_rcv[clave(BASE, alg)], n_tr, n_te)
        else:
            dif_base, p_base = np.nan, np.nan
        filas.append({
            "conjunto": conjunto, "algoritmo": alg,
            "AUC_media": aucs.mean(), "AUC_DE": aucs.std(ddof=1),
            "dAUC_vs_NPI": dif_npi, "p_vs_NPI": p_npi,
            "dAUC_vs_CNPI": dif_base, "p_vs_CNPI": p_base,
        })

    res = pd.DataFrame(filas)
    res.to_csv(TAB / f"t10_cv_repetida{suf}.csv", index=False)
    return res


def tabla_comparaciones(auc_rcv: dict, n: int, suf: str) -> pd.DataFrame:
    n_te = n // N_PLIEGUES
    n_tr = n - n_te

    filas = []
    for a, b in PARES:
        for alg in ALGORITMOS:
            dif, p = t_corregido(auc_rcv[clave(a, alg)] - auc_rcv[clave(b, alg)], n_tr, n_te)
            filas.append({"comparacion": f"{a} vs {b}", "algoritmo": alg, "dAUC": dif, "p": p})

    res = pd.DataFrame(filas)
    res.to_csv(TAB / f"t11_comparaciones_pareadas{suf}.csv", index=False)
    return res


# =============================================================================
# 5. Figuras (solo en el análisis principal)
# =============================================================================
def _guardar_figura(fig: plt.Figure, nombre: str) -> None:
    fig.savefig(FIG / nombre)
    plt.close(fig)


def figura_roc(y_te, preds_te: dict, seleccion: list, colores: dict) -> None:
    """F11. Curvas ROC en prueba del NPI y del mejor algoritmo de cada conjunto."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k in seleccion:
        fpr, tpr, _ = roc_curve(y_te, preds_te[k])
        ax.plot(fpr, tpr, color=colores[separar(k)[0]],
                label=f"{k} (AUC={roc_auc_score(y_te, preds_te[k]):.3f})")
    ax.plot([0, 1], [0, 1], color=GRIS, ls="--", lw=1)
    ax.set_xlabel("1 - Especificidad")
    ax.set_ylabel("Sensibilidad")
    ax.legend(fontsize=8, loc="lower right")
    _guardar_figura(fig, "f11_roc_prueba.png")


def figura_forest(y_te, preds_te: dict, auc_boot: dict, colores: dict) -> None:
    """F12. AUC en prueba con IC 95 % bootstrap de todos los modelos."""
    claves = list(preds_te)[::-1]  # el primer modelo arriba

    fig, ax = plt.subplots(figsize=(7.5, 9))
    for i, k in enumerate(claves):
        lo, hi = np.percentile(auc_boot[k], [2.5, 97.5])
        auc = roc_auc_score(y_te, preds_te[k])
        color = colores[separar(k)[0]]
        ax.plot([lo, hi], [i, i], color=color, lw=2)
        ax.plot(auc, i, "o", color=color, ms=7, mec="white", mew=1.5)
        ax.text(0.905, i, f"{auc:.3f} ({lo:.3f}-{hi:.3f})", va="center", fontsize=8)
    ax.axvline(roc_auc_score(y_te, preds_te[REF]), color=GRIS, ls="--", lw=1)
    ax.set_yticks(range(len(claves)), claves)
    ax.set_xlim(0.6, 0.98)
    ax.set_xlabel("AUC-ROC en el conjunto de prueba (IC 95 % bootstrap)")
    ax.grid(axis="y", visible=False)
    _guardar_figura(fig, "f12_forest_auc.png")


def figura_cv_repetida(auc_rcv: dict, conjuntos: list, colores: dict) -> None:
    """F13. Distribución del AUC en los 25 pliegues por algoritmo y conjunto."""
    ancho = 0.8 / len(conjuntos)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for j, conjunto in enumerate(conjuntos):
        datos = [auc_rcv[clave(conjunto, a)] for a in ALGORITMOS]
        posiciones = np.arange(len(ALGORITMOS)) + (j - (len(conjuntos) - 1) / 2) * ancho
        bp = ax.boxplot(datos, positions=posiciones, widths=ancho * 0.85,
                        patch_artist=True, showfliers=False)
        for caja in bp["boxes"]:
            caja.set_facecolor(colores[conjunto])
            caja.set_alpha(0.8)
        for mediana in bp["medians"]:
            mediana.set_color("#191919")
        ax.plot([], [], "s", color=colores[conjunto], label=conjunto)  # entrada de leyenda
    ax.axhline(auc_rcv[REF].mean(), color=GRIS, ls="--", lw=1, label="NPI (media)")
    ax.set_xticks(range(len(ALGORITMOS)), ALGORITMOS)
    ax.set_ylabel("AUC-ROC (25 pliegues)")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    _guardar_figura(fig, "f13_auc_cv_repetida.png")


def figura_calibracion(y_te, preds_te: dict, seleccion: list, colores: dict) -> None:
    """F14. Curvas de calibración en prueba (8 grupos por cuantiles)."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k in seleccion:
        observada, predicha = calibration_curve(y_te, preds_te[k], n_bins=8, strategy="quantile")
        ax.plot(predicha, observada, "o-", color=colores[separar(k)[0]], ms=5, label=k)
    ax.plot([0, 1], [0, 1], color=GRIS, ls="--", lw=1)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("Probabilidad predicha")
    ax.set_ylabel("Proporción observada de eventos")
    ax.legend(fontsize=8)
    _guardar_figura(fig, "f14_calibracion.png")


def figura_decision(y_te, preds_te: dict, seleccion: list, colores: dict) -> None:
    """F15. Análisis de curvas de decisión (beneficio neto)."""
    umbrales = np.linspace(0.02, 0.6, 59)
    prev = y_te.mean()

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(umbrales, prev - (1 - prev) * umbrales / (1 - umbrales), color=GRIS, lw=1,
            label="Tratar a todas")
    ax.axhline(0, color="#191919", lw=1, label="No tratar a ninguna")
    for k in seleccion:
        ax.plot(umbrales, beneficio_neto(y_te, preds_te[k], umbrales),
                color=colores[separar(k)[0]], label=k)
    ax.set_ylim(-0.03, prev + 0.02)
    ax.set_xlabel("Probabilidad umbral")
    ax.set_ylabel("Beneficio neto")
    ax.legend(fontsize=8)
    _guardar_figura(fig, "f15_curva_decision.png")


def figuras(y_te, ajuste: dict, auc_boot: dict, auc_rcv: dict) -> None:
    preds_te, auc_cv = ajuste["preds_te"], ajuste["auc_cv"]
    conjuntos = list(CONJUNTOS)[1:]  # todos menos NPI
    colores = {c: PALETA[i] for i, c in enumerate(["NPI"] + conjuntos)}

    # Mejor algoritmo de cada conjunto según el AUC de CV en ENTRENAMIENTO (no en prueba)
    mejor_alg = {c: max([k for k in ajuste["modelos"] if k.startswith(c + " |")],
                        key=lambda k: auc_cv[k])
                 for c in conjuntos}
    seleccion = [REF] + [mejor_alg[c] for c in conjuntos]
    _guardar_json(mejor_alg, "mejor_por_conjunto.json")

    figura_roc(y_te, preds_te, seleccion, colores)
    figura_forest(y_te, preds_te, auc_boot, colores)
    figura_cv_repetida(auc_rcv, conjuntos, colores)
    figura_calibracion(y_te, preds_te, seleccion, colores)
    figura_decision(y_te, preds_te, seleccion, colores)


# =============================================================================
# Ejecución
# =============================================================================
def main() -> None:
    warnings.filterwarnings("ignore")
    estilo()

    escenario = sys.argv[1] if len(sys.argv) > 1 else "principal"
    suf = "" if escenario == "principal" else "_sens"

    # --- 1. Datos y partición ---
    X, y = cargar_datos(escenario)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TAMANO_PRUEBA, stratify=y,
                                              random_state=SEMILLA)
    print(f"[{escenario}] Entrenamiento: {len(y_tr)} ({y_tr.sum()} eventos) | "
          f"Prueba: {len(y_te)} ({y_te.sum()} eventos)")
    guardar_particion(y_tr, y_te, suf)

    # --- 2. Ajuste ---
    ajuste = ajustar_modelos(X_tr, y_tr, X_te, y_te)
    joblib.dump({"modelos": ajuste["modelos"], "X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te},
                RES / f"modelos{suf}.joblib")
    _guardar_json(ajuste["hiperparametros"], f"hiperparametros{suf}.json", default=str)

    # --- 3. Prueba ---
    auc_boot = bootstrap_auc(y_te, ajuste["preds_te"])
    np.save(RES / f"auc_bootstrap{suf}.npy", auc_boot, allow_pickle=True)
    t9 = tabla_metricas_prueba(y_tr, y_te, ajuste, auc_boot, suf)
    print(t9[["conjunto", "algoritmo", "AUC_CV", "AUC", "AUC_IC95", "Brier", "cal_pendiente",
              "dAUC_vs_NPI", "p_vs_NPI", "dAUC_vs_CNPI_mismo_alg", "dAUC_vs_CNPI_IC95"]]
          .round(3).to_string())

    # --- 4. CV repetida ---
    auc_rcv = cv_repetida(ajuste["modelos"], X, y, suf)
    t10 = tabla_cv_repetida(auc_rcv, len(y), suf)
    t11 = tabla_comparaciones(auc_rcv, len(y), suf)
    print(t11.round(4).to_string())
    print(t10.round(4).to_string())

    # --- 5. Figuras y predicciones (solo análisis principal) ---
    if escenario != "principal":
        return
    figuras(y_te, ajuste, auc_boot, auc_rcv)
    pd.DataFrame(ajuste["preds_te"]).assign(y=y_te).to_csv(RES / "predicciones_prueba.csv", index=False)


if __name__ == "__main__":
    main()
