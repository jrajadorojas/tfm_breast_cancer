"""Paso 2. Análisis exploratorio de datos (EDA).

Requiere haber ejecutado antes 01_preparacion.py (usa results/cohorte_principal.pkl,
results/flujo.json y results/genes_mutados_seleccionados.txt).

Salidas:
    reports/figures/f01_diagrama_flujo.png ... f10_pca_expresion.png
    reports/tables/t04_ausentes.csv ... t07_auc_univariante_genes.csv

Uso:
    cd src
    python 02_eda.py
"""
import importlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from config import (
    CLINICAS_CAT,
    EXPR,
    FIG,
    GENOMICAS_CAT,
    HORIZONTE_MESES,
    MUT,
    NPI_COMPONENTES,
    RES,
    SEMILLA,
    TAB,
)
from utils import GRIS, PALETA, estilo, kaplan_meier

# El nombre del módulo empieza por un número, así que no se puede usar "import 01_preparacion"
prep = importlib.import_module("01_preparacion")

# Orden de los subtipos PAM50 de mejor a peor pronóstico (leyendas de F05 y F10)
ORDEN_PAM50 = ["LumA", "LumB", "Normal", "Her2", "claudin-low", "Basal"]

ETIQUETAS_NPI = {
    "tamano_tumor_mm": "Tamaño tumoral (mm)",
    "ganglios_positivos": "Ganglios positivos",
    "grado_histologico": "Grado histológico",
    "npi": "NPI",
}
ETIQUETAS_FIRMAS = {
    "pam50": "PAM50 + claudin-low",
    "intclust": "Integrative Cluster",
    "her2_snp6": "HER2 (número de copias, SNP6)",
    "clasif_3genes": "Clasificador de 3 genes",
}

# Grupos pronósticos clásicos del NPI
CORTES_NPI = [0, 2.4, 3.4, 5.4, 10]
GRUPOS_NPI = ["Excelente (≤2,4)", "Bueno (2,41-3,4)", "Moderado (3,41-5,4)", "Pobre (>5,4)"]

ETIQUETA_TASA = "% muerte por cáncer a 5 años"


# =============================================================================
# Utilidades
# =============================================================================
def _guardar(fig: plt.Figure, nombre: str, ajustar: bool = True) -> None:
    """Guarda la figura en reports/figures y la cierra."""
    if ajustar:
        fig.tight_layout()
    fig.savefig(FIG / nombre)
    plt.close(fig)


def _miles(n: int) -> str:
    """Formato español con punto de millar: 1904 -> '1.904'."""
    return f"{n:,}".replace(",", ".")


def _por_desenlace(d: pd.DataFrame, var: str) -> tuple[pd.Series, pd.Series]:
    """Valores no ausentes de var en no eventos (y = 0) y eventos (y = 1)."""
    return d.loc[d.y == 0, var].dropna(), d.loc[d.y == 1, var].dropna()


# =============================================================================
# F01. Diagrama de flujo
# =============================================================================
def figura_flujo(d: pd.DataFrame, flujo: dict) -> None:
    pasos = dict(flujo["principal"])
    n_total = pasos["Registros en el fichero"]
    n_conocidos = pasos["Con tiempo y causa de muerte conocidos"]
    n_vivas_corto = pasos["Excluidas: vivas con seguimiento < 60 meses"]
    n_cohorte = pasos["Cohorte analítica"]
    n_eventos = pasos["  Eventos (muerte por cáncer <= 5 años)"]
    n_no_eventos = pasos["  No eventos"]
    n_otras_causas = int(((d["estado_vital"] == prep.MUERTE_OTRA)
                          & (d["tiempo_meses"] <= HORIZONTE_MESES)).sum())
    pct_eventos = f"{n_eventos / n_cohorte * 100:.1f}".replace(".", ",")

    cajas = [
        (0.5, 0.92, f"Registros METABRIC (clínica + ARNm + mutaciones)\nn = {_miles(n_total)}"),
        (0.5, 0.70, f"Con tiempo de supervivencia y causa de muerte\nn = {_miles(n_conocidos)}"),
        (0.5, 0.45, f"Cohorte analítica (análisis principal)\nn = {_miles(n_cohorte)}"),
        (0.25, 0.15, f"Eventos: muerte por cáncer\nde mama ≤ 5 años\nn = {n_eventos} ({pct_eventos} %)"),
        (0.75, 0.15, f"No eventos\nn = {_miles(n_no_eventos)}\n(incluye {n_otras_causas} muertes por otras\n"
                     "causas ≤ 5 años)"),
    ]
    exclusiones = [
        (0.86, 0.81, f"Excluido: {n_total - n_conocidos} registro sin\ncausa de muerte"),
        (0.86, 0.575, f"Excluidas: {n_vivas_corto} vivas con\nseguimiento < 60 meses"),
    ]
    flecha = dict(arrowstyle="->", color=GRIS)

    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.axis("off")
    for x, y, texto in cajas:
        ax.text(x, y, texto, ha="center", va="center", fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.5", fc="#eef4fc", ec=PALETA[0], lw=1.2))
    for x, y, texto in exclusiones:
        ax.text(x, y, texto, ha="center", va="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.4", fc="#fdf0e9", ec=PALETA[1], lw=1))

    # Flechas verticales del flujo principal
    for y0, y1 in [(0.86, 0.76), (0.64, 0.51)]:
        ax.annotate("", (0.5, y1), (0.5, y0), arrowprops=flecha)
    # Bifurcación eventos / no eventos
    for x in (0.25, 0.75):
        ax.annotate("", (x, 0.24), (0.5, 0.39), arrowprops=flecha)
    # Flechas hacia las cajas de exclusión
    ax.annotate("", (0.70, 0.81), (0.5, 0.81), arrowprops=flecha)
    ax.annotate("", (0.70, 0.575), (0.5, 0.575), arrowprops=flecha)

    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1)
    _guardar(fig, "f01_diagrama_flujo.png", ajustar=False)


# =============================================================================
# F02 / T04. Valores ausentes
# =============================================================================
def figura_ausentes(d: pd.DataFrame) -> None:
    variables = (NPI_COMPONENTES + ["npi", "edad", "n_mutaciones"]
                 + CLINICAS_CAT + GENOMICAS_CAT)
    ausentes = (d[variables].isna().mean() * 100).sort_values()

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(ausentes.index, ausentes.values, color=PALETA[0], height=0.6)
    for i, v in enumerate(ausentes.values):
        ax.text(v + 0.3, i, f"{v:.1f} %", va="center", fontsize=8, color="#191919")
    ax.set_xlabel(f"% de valores ausentes (cohorte analítica, n = {_miles(len(d))})")
    ax.grid(axis="y", visible=False)
    _guardar(fig, "f02_ausentes.png", ajustar=False)

    ausentes.round(2).to_csv(TAB / "t04_ausentes.csv", header=["pct_ausente"])


# =============================================================================
# F03. Componentes del NPI por desenlace
# =============================================================================
def figura_componentes_npi(d: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.2))
    for ax, var in zip(axs, ETIQUETAS_NPI):
        if var == "grado_histologico":
            # Variable ordinal: tasa de eventos por grado
            tasa = pd.crosstab(d[var], d["y"], normalize="index")[1] * 100
            ax.bar(tasa.index.astype(int).astype(str), tasa.values, color=PALETA[1], width=0.6)
            ax.set_ylabel(ETIQUETA_TASA)
            ax.set_xlabel("Grado")
        else:
            bp = ax.boxplot(list(_por_desenlace(d, var)), tick_labels=["No evento", "Evento"],
                            showfliers=False, patch_artist=True, widths=0.5)
            for caja, color in zip(bp["boxes"], PALETA[:2]):
                caja.set_facecolor(color)
                caja.set_alpha(0.75)
            for mediana in bp["medians"]:
                mediana.set_color("#191919")
        ax.set_title(ETIQUETAS_NPI[var])
    _guardar(fig, "f03_componentes_npi.png")


# =============================================================================
# F04. Tasa de eventos por firmas moleculares
# =============================================================================
def figura_firmas(d: pd.DataFrame) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    for ax, var in zip(axs.ravel(), GENOMICAS_CAT):
        g = d.groupby(var)["y"].agg(["mean", "size"]).sort_values("mean")
        ax.barh(g.index.astype(str), g["mean"] * 100, color=PALETA[0], height=0.6)
        for i, (media, n) in enumerate(zip(g["mean"], g["size"])):
            ax.text(media * 100 + 0.5, i, f"{media * 100:.0f} % (n={n})", va="center", fontsize=8)
        ax.axvline(d.y.mean() * 100, color=GRIS, ls="--", lw=1)  # tasa global
        ax.set_title(ETIQUETAS_FIRMAS[var])
        ax.set_xlabel(ETIQUETA_TASA)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(g["mean"] * 100) * 1.45)
    _guardar(fig, "f04_tasa_eventos_genomicas.png")


# =============================================================================
# F05. Kaplan-Meier de supervivencia específica
# =============================================================================
def datos_supervivencia(df_total: pd.DataFrame) -> pd.DataFrame:
    """Todas las pacientes con seguimiento; la muerte por otras causas se trata como censura."""
    km = df_total[df_total["tiempo_meses"].notna() & df_total["estado_vital"].notna()].copy()
    km["evento"] = (km["estado_vital"] == prep.MUERTE_CANCER).astype(int)
    km["grupo_npi"] = pd.cut(km["npi"], CORTES_NPI, labels=GRUPOS_NPI)
    return km


def figura_kaplan_meier(km: pd.DataFrame) -> None:
    paneles = [
        ("grupo_npi", km["grupo_npi"].cat.categories, "Grupos pronósticos del NPI"),
        ("pam50", ORDEN_PAM50, "Subtipo intrínseco PAM50"),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (var, categorias, titulo) in zip(axs, paneles):
        for cat, color in zip(categorias, PALETA):
            s = km[km[var] == cat]
            t, sup = kaplan_meier(s["tiempo_meses"], s["evento"])
            ax.step(t / 12, sup, where="post", color=color, label=f"{cat} (n={len(s)})")
        ax.axvline(HORIZONTE_MESES / 12, color=GRIS, ls="--", lw=1)
        ax.set_xlim(0, 20)
        ax.set_ylim(0.15, 1.01)
        ax.set_xlabel("Años desde el diagnóstico")
        ax.set_ylabel("Supervivencia específica")
        ax.legend(fontsize=8, loc="lower left")
        ax.set_title(titulo)
    _guardar(fig, "f05_km_npi_pam50.png")


# =============================================================================
# F06. Correlaciones de Spearman
# =============================================================================
def figura_correlaciones(d: pd.DataFrame) -> None:
    variables = ["edad", "tamano_tumor_mm", "ganglios_positivos", "grado_histologico",
                 "npi", "n_mutaciones", "y"]
    corr = d[variables].corr(method="spearman")
    n = len(variables)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), variables, rotation=45, ha="right")
    ax.set_yticks(range(n), variables)
    for i in range(n):
        for j in range(n):
            rho = corr.iloc[i, j]
            ax.text(j, i, f"{rho:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(rho) > 0.5 else "#191919")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="ρ de Spearman")
    _guardar(fig, "f06_correlaciones.png", ajustar=False)


# =============================================================================
# F07. Edad y tiempo de seguimiento
# =============================================================================
def figura_edad_seguimiento(d: pd.DataFrame, km: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))

    axs[0].hist(list(_por_desenlace(d, "edad")), bins=25, stacked=True, color=PALETA[:2],
                label=["No evento", "Evento"], edgecolor="white", lw=0.5)
    axs[0].set_xlabel("Edad al diagnóstico (años)")
    axs[0].set_ylabel("Pacientes")
    axs[0].legend()

    axs[1].hist(km["tiempo_meses"] / 12, bins=40, color=PALETA[0], edgecolor="white", lw=0.5)
    axs[1].axvline(HORIZONTE_MESES / 12, color=PALETA[7], ls="--", lw=1.2, label="Horizonte 5 años")
    axs[1].set_xlabel("Tiempo de seguimiento (años)")
    axs[1].set_ylabel("Pacientes")
    axs[1].legend()
    _guardar(fig, "f07_edad_seguimiento.png")


# =============================================================================
# T05. Tabla descriptiva por desenlace
# =============================================================================
def _rango(x: pd.Series) -> str:
    """Mediana [RIC] con un decimal."""
    return f"{x.median():.1f} [{x.quantile(.25):.1f}-{x.quantile(.75):.1f}]"


def tabla_descriptiva(d: pd.DataFrame) -> pd.DataFrame:
    """Numéricas: mediana [RIC] y U de Mann-Whitney. Categóricas: n (%) y χ²."""
    filas = []
    for var in ["edad", "tamano_tumor_mm", "ganglios_positivos", "npi", "n_mutaciones"]:
        sin_evento, con_evento = _por_desenlace(d, var)
        p = stats.mannwhitneyu(sin_evento, con_evento).pvalue
        filas.append([var, "mediana [RIC]", _rango(sin_evento), _rango(con_evento), p])

    for var in ["grado_histologico"] + CLINICAS_CAT + GENOMICAS_CAT:
        ct = pd.crosstab(d[var], d["y"])
        p = stats.chi2_contingency(ct)[1]
        total_0, total_1 = ct[0].sum(), ct[1].sum()
        for i, (nivel, fila) in enumerate(ct.iterrows()):
            primera = i == 0  # la variable y la p solo se escriben en la primera fila
            filas.append([
                var if primera else "",
                str(nivel),
                f"{fila[0]} ({fila[0] / total_0 * 100:.1f} %)",
                f"{fila[1]} ({fila[1] / total_1 * 100:.1f} %)",
                p if primera else np.nan,
            ])

    t5 = pd.DataFrame(filas, columns=["variable", "nivel", "no_evento", "evento", "p"])
    t5.to_csv(TAB / "t05_descriptiva.csv", index=False)
    return t5


# =============================================================================
# F08 / T06. Mutaciones somáticas frecuentes
# =============================================================================
def tabla_mutaciones(d: pd.DataFrame) -> pd.DataFrame:
    """Frecuencia, tasa de eventos en mutadas / no mutadas y p de Fisher de cada gen."""
    fm = pd.DataFrame({
        "frecuencia": d[MUT].mean(),
        "tasa_mutado": [d.loc[d[g] == 1, "y"].mean() for g in MUT],
        "tasa_no_mutado": [d.loc[d[g] == 0, "y"].mean() for g in MUT],
        "p": [stats.fisher_exact(pd.crosstab(d[g], d["y"]))[1] for g in MUT],
    })
    fm.index = [g.replace("mut_", "").upper() for g in fm.index]
    fm.sort_values("frecuencia", ascending=False).round(4).to_csv(TAB / "t06_mutaciones_desenlace.csv")
    return fm


def figura_mutaciones(d: pd.DataFrame, fm: pd.DataFrame) -> None:
    fm = fm.sort_values("frecuencia")
    y_pos = np.arange(len(fm))

    fig, axs = plt.subplots(1, 2, figsize=(11, 6.5), sharey=True)

    # Izquierda: frecuencia de mutación
    axs[0].barh(fm.index, fm["frecuencia"] * 100, color=PALETA[0], height=0.6)
    axs[0].set_xlabel("% de pacientes con el gen mutado")
    axs[0].grid(axis="y", visible=False)

    # Derecha: tasa de eventos en mutadas frente a no mutadas
    axs[1].hlines(y_pos, fm["tasa_no_mutado"] * 100, fm["tasa_mutado"] * 100, color="#bbbbbb", lw=1.5)
    axs[1].plot(fm["tasa_no_mutado"] * 100, y_pos, "o", color=PALETA[0], label="No mutado")
    axs[1].plot(fm["tasa_mutado"] * 100, y_pos, "o", color=PALETA[1], label="Mutado")
    for i, (p, tasa) in enumerate(zip(fm["p"], fm["tasa_mutado"])):
        if p < 0.05:
            axs[1].text(tasa * 100 + 0.8, i, "*" if p >= 0.001 else "***", va="center", fontsize=9)
    axs[1].axvline(d.y.mean() * 100, color=GRIS, ls="--", lw=1)
    axs[1].set_xlabel(ETIQUETA_TASA)
    axs[1].legend(loc="lower right")
    axs[1].grid(axis="y", visible=False)
    _guardar(fig, "f08_mutaciones.png")


# =============================================================================
# F09 / T07. Expresión génica: AUC univariante
# =============================================================================
def auc_univariante(d: pd.DataFrame) -> pd.Series:
    """AUC de cada gen por separado frente al desenlace (> 0,5: más expresión = más riesgo)."""
    auc = pd.Series({g.replace("expr_", "").upper(): roc_auc_score(d["y"], d[g]) for g in EXPR})
    auc.sort_values().to_csv(TAB / "t07_auc_univariante_genes.csv", header=["AUC"])
    return auc


def figura_auc_genes(auc: pd.Series, n_top: int = 20) -> pd.Series:
    """Histograma de los AUC y los n_top genes más alejados de 0,5. Devuelve esos genes."""
    distancia = (auc - 0.5).abs().sort_values(ascending=False)
    top = auc[distancia.index[:n_top]].sort_values()

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    axs[0].hist(auc, bins=40, color=PALETA[0], edgecolor="white", lw=0.5)
    axs[0].axvline(0.5, color=GRIS, ls="--", lw=1)
    axs[0].set_xlabel(f"AUC univariante de cada gen ({len(auc)} genes)")
    axs[0].set_ylabel("N.º de genes")

    colores = [PALETA[1] if v > 0.5 else PALETA[0] for v in top.values]
    axs[1].barh(top.index, top.values - 0.5, left=0.5, color=colores, height=0.6)
    axs[1].axvline(0.5, color=GRIS, lw=1)
    axs[1].set_xlabel("AUC univariante (>0,5: mayor expresión = mayor riesgo)")
    axs[1].grid(axis="y", visible=False)
    axs[1].tick_params(axis="y", labelsize=8)
    _guardar(fig, "f09_expresion_auc.png")
    return top


# =============================================================================
# F10. Expresión génica: PCA
# =============================================================================
def figura_pca(d: pd.DataFrame) -> PCA:
    pca = PCA(n_components=10, random_state=SEMILLA).fit(d[EXPR])
    z = pca.transform(d[EXPR])
    var_exp = pca.explained_variance_ratio_ * 100

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))

    for subtipo, color in zip(ORDEN_PAM50, PALETA):
        m = d["pam50"] == subtipo
        axs[0].scatter(z[m, 0], z[m, 1], s=6, alpha=0.6, color=color, label=subtipo)
    axs[0].legend(fontsize=8, markerscale=2)
    axs[0].set_title("Subtipo PAM50")

    for k, (etiqueta, color) in enumerate([("No evento", PALETA[0]), ("Evento", PALETA[1])]):
        m = d["y"].values == k
        axs[1].scatter(z[m, 0], z[m, 1], s=6, alpha=0.5 if k else 0.3, color=color, label=etiqueta)
    axs[1].legend(fontsize=8, markerscale=2)
    axs[1].set_title("Desenlace a 5 años")

    for ax in axs:
        ax.set_xlabel(f"CP1 ({var_exp[0]:.1f} %)")
        ax.set_ylabel(f"CP2 ({var_exp[1]:.1f} %)")
    _guardar(fig, "f10_pca_expresion.png")
    return pca


# =============================================================================
# Ejecución
# =============================================================================
def main() -> None:
    estilo()

    df_total = prep.cargar_y_limpiar()                      # todas las pacientes (para KM)
    d = pd.read_pickle(RES / "cohorte_principal.pkl")       # cohorte analítica
    with open(RES / "flujo.json", encoding="utf-8") as f:
        flujo = json.load(f)
    km = datos_supervivencia(df_total)

    # --- Clínica ---
    figura_flujo(d, flujo)
    figura_ausentes(d)
    figura_componentes_npi(d)
    figura_firmas(d)
    figura_kaplan_meier(km)
    figura_correlaciones(d)
    figura_edad_seguimiento(d, km)
    print(tabla_descriptiva(d).to_string())

    # --- Mutaciones ---
    fm = tabla_mutaciones(d)
    figura_mutaciones(d, fm)

    # --- Expresión génica ---
    top = figura_auc_genes(auc_univariante(d))
    pca = figura_pca(d)

    print("Varianza explicada CP1-10:", pca.explained_variance_ratio_.round(3),
          pca.explained_variance_ratio_.sum().round(3))
    print(top.round(3).to_dict())
    print(fm.sort_values("p").head(10).round(4).to_string())


if __name__ == "__main__":
    main()
