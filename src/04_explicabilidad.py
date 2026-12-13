"""Paso 4. Explicabilidad de los modelos.

Tres técnicas complementarias:
    1. SHAP exacto (TreeExplainer) de los modelos XGBoost: beeswarm, importancia por variable
       y por bloque, dependencia y explicaciones individuales (waterfall).
    2. Coeficientes de la regresión logística (lasso) sobre variables estandarizadas.
    3. Importancia por permutación agrupada por bloques (descenso del AUC en prueba).

Requiere haber ejecutado antes 03_modelado.py.

Salidas:
    reports/figures/f16_shap_beeswarm_*.png ... f20_importancia_permutacion.png
    reports/tables/t12_shap_importancia_*.csv ... t15_permutacion_*.csv
    results/casos_waterfall_*.json

Uso:
    cd src
    python 04_explicabilidad.py
"""
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score

from config import EXPR, FIG, FIRMAS_CAT, FIRMAS_NUM, MUT, RES, SEMILLA, TAB
from utils import PALETA, estilo

# Modelos que se explican: (clave del modelo, sufijo de los ficheros)
MODELOS_SHAP = [("C-NPI+Gen | XGB", "gen"), ("C-NPI+Clin+Gen | XGB", "todo")]
MODELOS_LR = [("C-NPI | LR", "cnpi"), ("C-NPI+Gen | LR", "gen"), ("C-NPI+Expr | LR", "expr")]
MODELOS_PERMUTACION = ["C-NPI+Gen | XGB", "C-NPI+Gen | LR"]
N_PERMUTACIONES = 30

# Nombre legible de cada variable original
ETIQUETAS = {
    "tamano_tumor_mm": "Tamaño tumoral", "ganglios_positivos": "Ganglios positivos",
    "grado_histologico": "Grado histológico", "n_mutaciones": "N.º mutaciones", "edad": "Edad",
    "pam50": "PAM50", "intclust": "IntClust", "her2_snp6": "HER2 (SNP6)",
    "clasif_3genes": "Clasif. 3 genes", "receptor_estrogeno": "RE", "receptor_progesterona": "RP",
    "her2_estado": "HER2", "menopausia": "Menopausia", "subtipo_histologico": "Histología",
    "celularidad": "Celularidad",
}
# Se recorren de la más larga a la más corta para que "her2_snp6" se detecte antes que "her2"
_ETIQUETAS_POR_LONGITUD = sorted(ETIQUETAS, key=len, reverse=True)

# Bloque de cada variable (por su etiqueta legible); lo que no aparece es expresión génica
BLOQUES = {
    "NPI": ("Tamaño tumoral", "Ganglios positivos", "Grado histológico"),
    "Firmas moleculares": ("PAM50", "IntClust", "HER2 (SNP6)", "Clasif. 3 genes", "N.º mutaciones"),
    "Clínica": ("Edad", "RE", "RP", "HER2", "Menopausia", "Histología", "Celularidad"),
}
COLOR_BLOQUE = {
    "NPI": PALETA[0], "Firmas moleculares": PALETA[1], "Expresión ARNm": PALETA[2],
    "Mutaciones": PALETA[6], "Clínica": PALETA[3],
}


# =============================================================================
# Nombres de las variables transformadas
# =============================================================================
def nombre_origen(f: str) -> str:
    """Variable original a la que pertenece una columna transformada (p. ej. 'pam50_Basal' -> 'PAM50')."""
    f = f.replace("missingindicator_", "")
    if f.startswith("expr_"):
        return f[5:].upper()
    if f.startswith("mut_"):
        return f[4:].upper() + " mut."
    for k in _ETIQUETAS_POR_LONGITUD:
        if f == k or f.startswith(k + "_"):
            return ETIQUETAS[k]
    return f


def etiqueta(f: str) -> str:
    """Nombre legible de una columna transformada (p. ej. 'pam50_Basal' -> 'PAM50 = Basal')."""
    ausente = f.startswith("missingindicator_")
    base = f.replace("missingindicator_", "")
    for k in _ETIQUETAS_POR_LONGITUD:
        es_categoria = base.startswith(k + "_") and not base.startswith(("expr_", "mut_"))
        if es_categoria:
            return f"{ETIQUETAS[k]} = {base[len(k) + 1:]}"
    return nombre_origen(base) + (" (ausente)" if ausente else "")


def bloque(v: str) -> str:
    """Bloque al que pertenece una variable original (por su etiqueta legible)."""
    for nombre, variables in BLOQUES.items():
        if v in variables:
            return nombre
    if v.endswith(" mut."):
        return "Mutaciones"
    return "Expresión ARNm"


# =============================================================================
# 1. SHAP
# =============================================================================
def _traducir_ticks(ax, reemplazos: dict) -> None:
    """Traduce al español los textos que SHAP escribe en inglés en el eje Y."""
    textos = []
    for t in ax.get_yticklabels():
        texto = t.get_text()
        for en, es in reemplazos.items():
            texto = texto.replace(en, es)
        textos.append(texto)
    ax.set_yticklabels(textos)


def figura_beeswarm(sv, sufijo: str) -> None:
    """F16. Valores SHAP de las 20 variables más importantes."""
    plt.figure()
    shap.plots.beeswarm(sv, max_display=20, show=False, plot_size=(8, 7.5))
    plt.xlabel("Valor SHAP (impacto en log-odds de muerte por cáncer a 5 años)")
    for ax in plt.gcf().axes:
        if ax.get_ylabel() == "Feature value":
            ax.set_ylabel("Valor de la variable")
        _traducir_ticks(ax, {"Sum of": "Suma de otras", " other features": " variables"})
    plt.savefig(FIG / f"f16_shap_beeswarm_{sufijo}.png")
    plt.close("all")


def importancia_agregada(sv, crudos, nombres: list, sufijo: str) -> tuple[pd.Series, pd.Series]:
    """T12 / T13. Media |SHAP| sumada por variable original y proporción por bloque."""
    imp = pd.DataFrame(np.abs(sv.values), columns=nombres).mean()
    imp.index = [nombre_origen(f) for f in crudos]
    por_variable = imp.groupby(level=0).sum().sort_values(ascending=False)
    por_bloque = por_variable.groupby(por_variable.index.map(bloque)).sum()

    (por_bloque / por_bloque.sum()).sort_values(ascending=False).to_csv(
        TAB / f"t13_shap_por_bloque_{sufijo}.csv", header=["proporcion"])
    por_variable.to_csv(TAB / f"t12_shap_importancia_{sufijo}.csv", header=["media_abs_shap"])
    return por_variable, por_bloque


def figura_importancia(por_variable: pd.Series, por_bloque: pd.Series, sufijo: str) -> None:
    """F17. Importancia de las 20 variables principales y porcentaje por bloque."""
    top = por_variable.head(20).sort_values()
    pct_bloque = (por_bloque / por_bloque.sum() * 100).sort_values()

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})

    axs[0].barh(top.index, top.values, color=[COLOR_BLOQUE[bloque(v)] for v in top.index], height=0.6)
    axs[0].set_xlabel("Media |SHAP| agregada por variable original")
    axs[0].grid(axis="y", visible=False)
    leyenda = [Patch(color=c, label=b) for b, c in COLOR_BLOQUE.items() if b in por_bloque.index]
    axs[0].legend(handles=leyenda, loc="lower right", fontsize=8)

    axs[1].barh(pct_bloque.index, pct_bloque.values,
                color=[COLOR_BLOQUE[b] for b in pct_bloque.index], height=0.6)
    for i, v in enumerate(pct_bloque.values):
        axs[1].text(v + 1, i, f"{v:.0f} %", va="center", fontsize=9)
    axs[1].set_xlabel("% de la importancia SHAP total")
    axs[1].set_xlim(0, max(pct_bloque) * 1.3)
    axs[1].grid(axis="y", visible=False)

    fig.tight_layout()
    fig.savefig(FIG / f"f17_shap_importancia_{sufijo}.png")
    plt.close(fig)


def figura_dependencia(sv, crudos, X_te: pd.DataFrame, por_variable: pd.Series, sufijo: str) -> None:
    """F18. Dependencia SHAP de los componentes del NPI y de los dos genes más importantes."""
    genes = [v for v in por_variable.index if bloque(v) == "Expresión ARNm"][:2]
    paneles = ([("ganglios_positivos", "Ganglios positivos"), ("tamano_tumor_mm", "Tamaño tumoral")]
               + [("expr_" + g.lower(), g) for g in genes])
    crudos = list(crudos)

    fig, axs = plt.subplots(1, len(paneles), figsize=(3.4 * len(paneles), 3.2))
    for ax, (variable, texto) in zip(axs, paneles):
        j = crudos.index(variable)
        ax.scatter(X_te[variable], sv.values[:, j], s=8, alpha=0.6, color=PALETA[0])
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_ylabel("SHAP")
        ax.set_xlabel(texto + (" (z-score)" if variable.startswith("expr_") else ""))
        if variable == "ganglios_positivos":
            ax.set_xscale("symlog")
    fig.tight_layout()
    fig.savefig(FIG / f"f18_shap_dependencia_{sufijo}.png")
    plt.close(fig)


def explicaciones_individuales(pipe, sv, X_te: pd.DataFrame, y_te, sufijo: str) -> None:
    """F19. Waterfall de la paciente de mayor riesgo y de una de riesgo mediano."""
    p = pipe.predict_proba(X_te)[:, 1]
    elegidas = [("alto", int(np.argmax(p))), ("mediano", int(np.argsort(p)[len(p) // 2]))]

    casos = {}
    for nombre, i in elegidas:
        plt.figure()
        shap.plots.waterfall(sv[i], max_display=10, show=False)
        for ax in plt.gcf().axes:
            _traducir_ticks(ax, {" other features": " variables restantes"})
        plt.title(f"Paciente de riesgo {nombre}: p = {p[i]:.2f}".replace(".", ",") + f", desenlace real = {int(y_te[i])}",
                  fontsize=10)
        plt.savefig(FIG / f"f19_shap_waterfall_{nombre}_{sufijo}.png", bbox_inches="tight")
        plt.close("all")

        # Datos de la paciente para describirla en la memoria
        fila = X_te.iloc[i]
        clinicas = {k: (v if isinstance(v, str) else float(v)) for k, v in fila.items()
                    if not str(k).startswith(("expr_", "mut_"))}
        casos[nombre] = {"p": float(p[i]), "y": int(y_te[i]), **clinicas,
                         "mutaciones": [m[4:].upper() for m in MUT if fila[m] == 1]}

    with open(RES / f"casos_waterfall_{sufijo}.json", "w", encoding="utf-8") as f:
        json.dump(casos, f, indent=1, default=str)


def explicar_shap(pipe, X_te: pd.DataFrame, y_te, sufijo: str) -> tuple[pd.Series, pd.Series]:
    """Todas las salidas SHAP de un modelo XGBoost. Devuelve la importancia por variable y por bloque."""
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    crudos = prep.get_feature_names_out()
    nombres = [etiqueta(f) for f in crudos]
    Xt = pd.DataFrame(prep.transform(X_te), columns=nombres)
    sv = shap.TreeExplainer(clf)(Xt)

    figura_beeswarm(sv, sufijo)
    por_variable, por_bloque = importancia_agregada(sv, crudos, nombres, sufijo)
    figura_importancia(por_variable, por_bloque, sufijo)
    figura_dependencia(sv, crudos, X_te, por_variable, sufijo)
    explicaciones_individuales(pipe, sv, X_te, y_te, sufijo)
    return por_variable, por_bloque / por_bloque.sum()


# =============================================================================
# 2. Coeficientes de la regresión logística
# =============================================================================
def coeficientes_lr(pipe, sufijo: str) -> pd.DataFrame:
    """T14. Coeficientes y odds ratio (por desviación estándar), ordenados por magnitud."""
    nombres = [etiqueta(f) for f in pipe.named_steps["prep"].get_feature_names_out()]
    coef = pipe.named_steps["clf"].coef_[0]
    t = pd.DataFrame({"variable": nombres, "coef": coef, "OR": np.exp(coef)})
    t = t.reindex(t["coef"].abs().sort_values(ascending=False).index)
    t.round(4).to_csv(TAB / f"t14_coef_lr_{sufijo}.csv", index=False)
    return t


# =============================================================================
# 3. Importancia por permutación agrupada por bloques
# =============================================================================
def grupos_permutacion() -> dict:
    """Bloques de columnas que se permutan juntas (con variables correlacionadas, permutar
    un gen aislado apenas cambia la predicción porque otros genes lo suplen)."""
    return {
        "Ganglios positivos": ["ganglios_positivos"],
        "Tamaño tumoral": ["tamano_tumor_mm"],
        "Grado histológico": ["grado_histologico"],
        "Firmas moleculares": FIRMAS_NUM + FIRMAS_CAT,
        f"Expresión ARNm ({len(EXPR)} genes)": EXPR,
        f"Mutaciones ({len(MUT)} genes)": MUT,
    }


def importancia_permutacion(modelo, X_te: pd.DataFrame, y_te, rng) -> pd.DataFrame:
    """Descenso medio (y DE) del AUC en prueba al permutar a la vez las columnas de cada bloque."""
    auc_base = roc_auc_score(y_te, modelo.predict_proba(X_te)[:, 1])
    res = {}
    for grupo, cols in grupos_permutacion().items():
        caidas = []
        for _ in range(N_PERMUTACIONES):
            Xp = X_te.copy()
            orden = rng.permutation(len(Xp))
            Xp[cols] = X_te[cols].values[orden]  # mismas filas permutadas para todo el bloque
            caidas.append(auc_base - roc_auc_score(y_te, modelo.predict_proba(Xp)[:, 1]))
        res[grupo] = (np.mean(caidas), np.std(caidas))
    return pd.DataFrame(res, index=["m", "s"]).T.sort_values("m")


def figura_permutacion(modelos: dict, X_te: pd.DataFrame, y_te) -> None:
    """F20 / T15. Importancia por permutación de los modelos XGBoost y LR con C-NPI+Gen."""
    rng = np.random.default_rng(SEMILLA)  # un único generador para los dos modelos

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, k in zip(axs, MODELOS_PERMUTACION):
        s = importancia_permutacion(modelos[k], X_te, y_te, rng)
        s.round(4).to_csv(TAB / f"t15_permutacion_{k.split(' | ')[1]}.csv")
        ax.barh(s.index, s["m"], xerr=s["s"], color=PALETA[0], height=0.6,
                error_kw=dict(lw=1, ecolor="#666666"))
        ax.set_title(k)
        ax.set_xlabel("Descenso medio del AUC al permutar el grupo")
        ax.grid(axis="y", visible=False)
        print(k, s.round(4).to_dict())
    fig.tight_layout()
    fig.savefig(FIG / "f20_importancia_permutacion.png")
    plt.close(fig)


# =============================================================================
# Ejecución
# =============================================================================
def main() -> None:
    warnings.filterwarnings("ignore")
    estilo()

    guardado = joblib.load(RES / "modelos.joblib")
    modelos, X_te, y_te = guardado["modelos"], guardado["X_te"], guardado["y_te"]

    # --- 1. SHAP ---
    resultados = {suf: explicar_shap(modelos[k], X_te, y_te, suf) for k, suf in MODELOS_SHAP}
    por_variable_gen, por_bloque_gen = resultados["gen"]
    print(por_variable_gen.head(20).round(3))
    print(por_bloque_gen.round(3))
    print(resultados["todo"][1].round(3))

    # --- 2. Regresión logística ---
    for k, suf in MODELOS_LR:
        clf = modelos[k].named_steps["clf"]
        coef = coeficientes_lr(modelos[k], suf)["coef"]
        print(k, "coeficientes no nulos:", int((np.abs(coef) > 1e-8).sum()), "de", len(coef),
              "| l1_ratio:", clf.l1_ratio)

    # --- 3. Permutación ---
    figura_permutacion(modelos, X_te, y_te)


if __name__ == "__main__":
    main()
