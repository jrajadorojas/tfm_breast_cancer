"""Paso 1. Carga, limpieza, definición de la cohorte y de la variable objetivo.

Variable objetivo (y = 1): fallecimiento por cáncer de mama dentro de los 60 meses
posteriores al diagnóstico.

Reglas del análisis principal:
    * Muerte por cáncer de mama con tiempo <= 60 meses             -> y = 1
    * Vivas o fallecidas (cualquier causa) con tiempo > 60 meses   -> y = 0
    * Fallecidas por otras causas con tiempo <= 60 meses           -> y = 0  (riesgo competitivo)
    * Vivas con seguimiento < 60 meses                             -> EXCLUIDAS (censura)

Análisis de sensibilidad: se excluyen además las fallecidas por otras causas <= 60 meses.

NPI: la columna "npi" es el NPI recalculado con la fórmula correcta (ver calcular_npi);
el valor original del fichero, que es erróneo, se conserva en "npi_dataset".

Salidas:
    results/cohorte_principal.pkl, results/cohorte_sensibilidad.pkl
    results/genes_mutados_seleccionados.txt, results/flujo.json
    reports/tables/t00_frecuencia_mutaciones.csv ... t03_flujo_sensibilidad.csv
    reports/tables/t03b_npi_correccion.csv, t03c_npi_grupos_fichero_vs_corregido.csv

Uso:
    cd src
    python 01_preparacion.py
"""
import json

import numpy as np
import pandas as pd

from config import (
    DATOS,
    HORIZONTE_MESES,
    N_COLS_CLINICAS,
    N_GENES_EXPR,
    RENOMBRAR,
    RES,
    TAB,
    UMBRAL_MUTACION,
)

# Etiquetas de la columna death_from_cancer (renombrada a "estado_vital")
VIVA = "Living"
MUERTE_CANCER = "Died of Disease"
MUERTE_OTRA = "Died of Other Causes"

# Cada paso del diagrama de flujo es una tupla (descripción, número de pacientes)
Flujo = list[tuple[str, int]]


# =============================================================================
# 1. Carga y limpieza
# =============================================================================
def _mutaciones_binarias(df: pd.DataFrame, cols_mut: list[str]) -> pd.DataFrame:
    """Convierte las mutaciones en indicadores 0/1.

    El fichero guarda "0" si el gen no está mutado o el cambio de aminoácido
    (p. ej. "H1047R") si lo está.
    """
    texto = df[cols_mut].astype(str).apply(lambda s: s.str.strip())
    mut = (texto != "0").astype(int)
    mut.columns = ["mut_" + c.replace("_mut", "") for c in cols_mut]
    return mut


def _expresion(df: pd.DataFrame, cols_expr: list[str]) -> pd.DataFrame:
    """Z-scores de expresión de ARNm con el prefijo expr_."""
    expr = df[cols_expr].astype(float)
    expr.columns = ["expr_" + c for c in cols_expr]
    return expr


def _clinicas(df: pd.DataFrame) -> pd.DataFrame:
    """Variables clínicas renombradas y con las categorías no informativas recodificadas."""
    clin = df.iloc[:, :N_COLS_CLINICAS].rename(columns=RENOMBRAR)

    # Categorías que en realidad son valores ausentes
    clin["pam50"] = clin["pam50"].replace({"NC": np.nan})
    clin["her2_snp6"] = clin["her2_snp6"].replace({"UNDEF": np.nan}).str.capitalize()

    # Agrupación de subtipos muy poco frecuentes y normalización de etiquetas
    clin["subtipo_histologico"] = clin["subtipo_histologico"].replace({
        "Metaplastic": "Other",
        "Tubular/ cribriform": "Tubular/cribriform",
    })

    # IntClust es categórica (1-10, con 4ER+ y 4ER-), no numérica
    clin["intclust"] = clin["intclust"].astype(str)

    # NPI: se conserva el del fichero (erróneo) y se recalcula con la fórmula correcta
    clin = clin.rename(columns={"npi": "npi_dataset"})
    clin["npi"] = calcular_npi(clin)
    return clin


# =============================================================================
# 1b. Nottingham Prognostic Index
# =============================================================================
def estadio_ganglionar(ganglios: pd.Series) -> pd.Series:
    """0 ganglios positivos -> 1; 1 a 3 -> 2; 4 o más -> 3 (NaN si se desconoce)."""
    return pd.Series(
        np.select([ganglios == 0, ganglios <= 3, ganglios > 3], [1, 2, 3], default=np.nan),
        index=ganglios.index,
    )


def calcular_npi(clin: pd.DataFrame) -> pd.Series:
    """NPI = 0,2 x tamaño (cm) + estadio ganglionar (1-3) + grado histológico (1-3).

    Corrige dos errores de la columna nottingham_prognostic_index del fichero:
      1. Escala del tamaño: el fichero usa 0,002 x tamaño_mm en lugar de 0,02 x tamaño_mm,
         de modo que el tamaño pesa 10 veces menos de lo que indica la fórmula.
      2. Componentes ausentes: si falta el tamaño o el grado, el fichero los cuenta como 0
         (p. ej. NPI = 1,07 sin grado, por debajo del mínimo posible de 2). Aquí el NPI queda
         ausente y lo imputa el pipeline con la mediana, igual que a sus componentes.
    """
    tamano_cm = clin["tamano_tumor_mm"] / 10
    return 0.2 * tamano_cm + estadio_ganglionar(clin["ganglios_positivos"]) + clin["grado_histologico"]


def resumen_npi(cohorte: pd.DataFrame) -> pd.DataFrame:
    """Compara el NPI del fichero con el recalculado (para documentar la corrección)."""
    componentes = cohorte[["tamano_tumor_mm", "ganglios_positivos", "grado_histologico"]]
    completos = componentes.notna().all(axis=1)
    c = cohorte[completos]
    npi_escala_fichero = (0.002 * c["tamano_tumor_mm"]
                          + estadio_ganglionar(c["ganglios_positivos"]) + c["grado_histologico"])
    return pd.DataFrame([
        ("Pacientes de la cohorte", len(cohorte)),
        ("Con los tres componentes del NPI", int(completos.sum())),
        ("NPI del fichero presente con algún componente ausente", int((~completos).sum())),
        ("Coincidencia del fichero con 0,002 x tamaño_mm (%)",
         round(float((np.abs(npi_escala_fichero - c["npi_dataset"]) < 0.011).mean() * 100), 1)),
        ("Coincidencia del fichero con 0,02 x tamaño_mm (%)",
         round(float((np.abs(c["npi"] - c["npi_dataset"]) < 0.011).mean() * 100), 1)),
        ("Diferencia media (corregido - fichero)", round(float((c["npi"] - c["npi_dataset"]).mean()), 3)),
    ], columns=["concepto", "valor"])


def concordancia_grupos_npi(cohorte: pd.DataFrame) -> pd.DataFrame:
    """Tabla cruzada de grupos pronósticos: NPI del fichero (filas) frente a NPI corregido."""
    cortes = [0, 2.4, 3.4, 5.4, np.inf]
    grupos = ["Excelente", "Bueno", "Moderado", "Pobre"]
    c = cohorte[cohorte["npi"].notna()]
    return pd.crosstab(pd.cut(c["npi_dataset"], cortes, labels=grupos).rename("npi_fichero"),
                       pd.cut(c["npi"], cortes, labels=grupos).rename("npi_corregido"))


def cargar_y_limpiar() -> pd.DataFrame:
    """Lee el CSV de METABRIC y devuelve clínica + expresión + mutaciones ya limpias.

    Estructura del fichero: 31 columnas clínicas, 489 de expresión y el resto de mutaciones.
    """
    df = pd.read_csv(DATOS, low_memory=False)
    cols = df.columns.tolist()
    cols_expr = cols[N_COLS_CLINICAS:N_COLS_CLINICAS + N_GENES_EXPR]
    cols_mut = cols[N_COLS_CLINICAS + N_GENES_EXPR:]

    return pd.concat(
        [_clinicas(df), _expresion(df, cols_expr), _mutaciones_binarias(df, cols_mut)],
        axis=1,
    )


# =============================================================================
# 2. Cohorte y variable objetivo
# =============================================================================
def definir_cohorte(df: pd.DataFrame,
                    excluir_otras_causas: bool = False) -> tuple[pd.DataFrame, Flujo]:
    """Aplica los criterios de inclusión y construye la variable objetivo y.

    Devuelve la cohorte analítica y los pasos del diagrama de flujo.
    """
    flujo: Flujo = [("Registros en el fichero", len(df))]

    d = df[df["tiempo_meses"].notna() & df["estado_vital"].notna()].copy()
    flujo.append(("Con tiempo y causa de muerte conocidos", len(d)))

    t, estado = d["tiempo_meses"], d["estado_vital"]
    viva_corto = (estado == VIVA) & (t < HORIZONTE_MESES)
    otra_causa_corto = (estado == MUERTE_OTRA) & (t <= HORIZONTE_MESES)

    # Censura: desenlace a 5 años desconocido
    flujo.append(("Excluidas: vivas con seguimiento < 60 meses", int(viva_corto.sum())))
    d = d[~viva_corto]

    # Solo en el análisis de sensibilidad
    if excluir_otras_causas:
        flujo.append(("Excluidas: muerte por otras causas <= 60 meses", int(otra_causa_corto.sum())))
        d = d[~otra_causa_corto.loc[d.index]]

    d["y"] = ((d["estado_vital"] == MUERTE_CANCER)
              & (d["tiempo_meses"] <= HORIZONTE_MESES)).astype(int)

    flujo.append(("Cohorte analítica", len(d)))
    flujo.append(("  Eventos (muerte por cáncer <= 5 años)", int(d["y"].sum())))
    flujo.append(("  No eventos", int((d["y"] == 0).sum())))
    return d, flujo


# =============================================================================
# 3. Selección de genes mutados y tablas descriptivas
# =============================================================================
def seleccionar_mutaciones(cohorte: pd.DataFrame) -> tuple[list[str], pd.Series]:
    """Selección NO supervisada: genes mutados en >= UMBRAL_MUTACION de la cohorte.

    No usa el desenlace, por lo que no introduce fuga de información.
    Devuelve los genes seleccionados y la frecuencia de todos los genes.
    """
    cols_mut = [c for c in cohorte.columns if c.startswith("mut_")]
    frecuencia = cohorte[cols_mut].mean().sort_values(ascending=False)
    seleccion = frecuencia[frecuencia >= UMBRAL_MUTACION].index.tolist()
    return seleccion, frecuencia


def composicion_estado_vital(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla cruzada de estado vital frente a seguimiento (<= / > 60 meses)."""
    seguimiento = np.where(df["tiempo_meses"] <= HORIZONTE_MESES, "<= 60 meses", "> 60 meses")
    return pd.crosstab(df["estado_vital"].fillna("Desconocido"), seguimiento)


def imprimir_flujo(flujo: Flujo, prefijo: str = "") -> None:
    for paso, n in flujo:
        print(f"  {prefijo}{paso}: {n}")


# =============================================================================
# Ejecución
# =============================================================================
def main() -> None:
    df = cargar_y_limpiar()

    # --- Cohortes ---
    cohorte, flujo = definir_cohorte(df)
    cohorte_sens, flujo_sens = definir_cohorte(df, excluir_otras_causas=True)
    print("Diagrama de flujo")
    imprimir_flujo(flujo)
    imprimir_flujo(flujo_sens, prefijo="[sens] ")

    # --- Mutaciones ---
    seleccion, frecuencia = seleccionar_mutaciones(cohorte)
    (RES / "genes_mutados_seleccionados.txt").write_text("\n".join(seleccion), encoding="utf-8")
    frecuencia.rename("frecuencia").to_csv(TAB / "t00_frecuencia_mutaciones.csv")
    print(f"\nGenes con mutación en >= {UMBRAL_MUTACION:.0%}: "
          f"{len(seleccion)} de {len(frecuencia)}")

    # --- Tablas ---
    composicion = composicion_estado_vital(df)
    composicion.to_csv(TAB / "t01_composicion_estado_vital.csv")
    print(f"\n{composicion}")

    pd.DataFrame(flujo, columns=["paso", "n"]).to_csv(
        TAB / "t02_flujo_principal.csv", index=False)
    pd.DataFrame(flujo_sens, columns=["paso", "n"]).to_csv(
        TAB / "t03_flujo_sensibilidad.csv", index=False)

    # --- Corrección del NPI ---
    resumen = resumen_npi(cohorte)
    resumen.to_csv(TAB / "t03b_npi_correccion.csv", index=False)
    grupos = concordancia_grupos_npi(cohorte)
    grupos.to_csv(TAB / "t03c_npi_grupos_fichero_vs_corregido.csv")
    print(f"\nCorrección del NPI\n{resumen.to_string(index=False)}\n\n{grupos}")

    # --- Cohortes para los pasos siguientes ---
    cohorte.to_pickle(RES / "cohorte_principal.pkl")
    cohorte_sens.to_pickle(RES / "cohorte_sensibilidad.pkl")

    # ensure_ascii=True escribe las tildes como \uXXXX: el fichero se lee bien
    # con cualquier codificación (02_eda.py lo abre con la del sistema).
    with open(RES / "flujo.json", "w", encoding="utf-8") as f:
        json.dump({"principal": flujo, "sensibilidad": flujo_sens}, f, indent=1)


if __name__ == "__main__":
    main()
