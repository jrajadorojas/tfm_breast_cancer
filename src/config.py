"""Configuración común del TFM: rutas, semillas y definición de bloques de variables."""
from pathlib import Path
import pandas as pd

# --- Rutas (adaptadas a la estructura de tfm_breast_cancer) ---
RAIZ = Path(__file__).resolve().parents[1]          # raíz del repositorio
DATOS = RAIZ / "data" / "raw" / "METABRIC_RNA_Mutation.csv"
DATOS_PROCESADOS = RAIZ / "data" / "processed"
FIG = RAIZ / "reports" / "figures"
TAB = RAIZ / "reports" / "tables"
RES = RAIZ / "results"
MODELOS_DIR = RAIZ / "models"
for _d in (DATOS_PROCESADOS, FIG, TAB, RES, MODELOS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEMILLA = 42
HORIZONTE_MESES = 60          # 5 años
UMBRAL_MUTACION = 0.05        # genes mutados en >= 5 % de las pacientes de la cohorte
N_COLS_CLINICAS = 31          # las 31 primeras columnas del fichero son clínicas
N_GENES_EXPR = 489            # z-scores de expresión de ARNm

# --- Variables que se conocen DESPUÉS del desenlace (fuga de información) ---
VARS_FUGA = ["overall_survival_months", "overall_survival", "death_from_cancer"]

RENOMBRAR = {
    "age_at_diagnosis": "edad", "tumor_size": "tamano_tumor_mm",
    "lymph_nodes_examined_positive": "ganglios_positivos", "neoplasm_histologic_grade": "grado_histologico",
    "nottingham_prognostic_index": "npi", "mutation_count": "n_mutaciones",
    "pam50_+_claudin-low_subtype": "pam50", "integrative_cluster": "intclust",
    "her2_status_measured_by_snp6": "her2_snp6", "3-gene_classifier_subtype": "clasif_3genes",
    "er_status": "receptor_estrogeno", "pr_status": "receptor_progesterona", "her2_status": "her2_estado",
    "inferred_menopausal_state": "menopausia", "tumor_other_histologic_subtype": "subtipo_histologico",
    "cellularity": "celularidad", "overall_survival_months": "tiempo_meses", "death_from_cancer": "estado_vital",
}

NPI_SCORE = ["npi"]
NPI_COMPONENTES = ["tamano_tumor_mm", "ganglios_positivos", "grado_histologico"]
FIRMAS_NUM = ["n_mutaciones"]
FIRMAS_CAT = ["pam50", "intclust", "her2_snp6", "clasif_3genes"]
GENOMICAS_CAT, GENOMICAS_NUM = FIRMAS_CAT, FIRMAS_NUM  # alias
CLINICAS_NUM = ["edad"]
CLINICAS_CAT = ["receptor_estrogeno", "receptor_progesterona", "her2_estado",
                "menopausia", "subtipo_histologico", "celularidad"]


def columnas_omicas():
    """Devuelve (genes de expresión, genes con mutación frecuente) con sus nombres ya prefijados."""
    cab = pd.read_csv(DATOS, nrows=0).columns.tolist()
    expr = ["expr_" + g for g in cab[N_COLS_CLINICAS:N_COLS_CLINICAS + N_GENES_EXPR]]
    f = RES / "genes_mutados_seleccionados.txt"
    mut = f.read_text().split() if f.exists() else []
    return expr, mut


EXPR, MUT = columnas_omicas()

CONJUNTOS = {
    "NPI": {"num": NPI_SCORE, "cat": []},
    "C-NPI": {"num": NPI_COMPONENTES, "cat": []},
    "C-NPI+Firmas": {"num": NPI_COMPONENTES + FIRMAS_NUM, "cat": FIRMAS_CAT},
    "C-NPI+Expr": {"num": NPI_COMPONENTES + EXPR, "cat": []},
    "C-NPI+Mut": {"num": NPI_COMPONENTES + MUT, "cat": []},
    "C-NPI+Gen": {"num": NPI_COMPONENTES + FIRMAS_NUM + EXPR + MUT, "cat": FIRMAS_CAT},
    "C-NPI+Clin": {"num": NPI_COMPONENTES + CLINICAS_NUM, "cat": CLINICAS_CAT},
    "C-NPI+Clin+Gen": {"num": NPI_COMPONENTES + CLINICAS_NUM + FIRMAS_NUM + EXPR + MUT,
                        "cat": CLINICAS_CAT + FIRMAS_CAT},
}
BLOQUE_GEN = ["C-NPI+Firmas", "C-NPI+Expr", "C-NPI+Mut", "C-NPI+Gen"]

# --- Alias en inglés (compatibilidad con los notebooks de aprendizaje) ---
ROOT = RAIZ
DATA_RAW = DATOS
DATA_PROCESSED = DATOS_PROCESADOS
FIGURES = FIG
MODELS = MODELOS_DIR
RANDOM_STATE = SEMILLA
HORIZON_MONTHS = HORIZONTE_MESES