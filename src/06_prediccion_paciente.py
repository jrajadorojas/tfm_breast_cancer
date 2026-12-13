"""Paso 6. Simulación de uso: informe de riesgo explicado para pacientes del conjunto de prueba.

Carga el modelo final (C-NPI+Gen | XGBoost), estima la probabilidad de muerte por cáncer de
mama a 5 años, la compara con el grupo pronóstico del NPI y lista los factores que más la
modifican (SHAP). Como ejemplo se eligen dos pacientes de prueba con el MISMO valor de NPI y
la mayor diferencia de riesgo predicho.

Requiere haber ejecutado antes 03_modelado.py.

Salidas:
    results/ejemplo_prediccion.txt

Uso:
    cd src
    python 06_prediccion_paciente.py
"""
import joblib
import numpy as np
import pandas as pd
import shap

from config import RES

MODELO = "C-NPI+Gen | XGB"
N_FACTORES = 6

# Límite superior de cada grupo pronóstico del NPI; por encima de 5,4 el grupo es "Pobre"
GRUPOS_NPI = [(2.4, "Excelente"), (3.4, "Bueno"), (5.4, "Moderado")]


# =============================================================================
# Informe de una paciente
# =============================================================================
def grupo_npi(npi: float) -> str:
    """Grupo pronóstico clásico del NPI ("Desconocido" si falta algún componente)."""
    if pd.isna(npi):
        return "Desconocido"
    for limite, nombre in GRUPOS_NPI:
        if npi <= limite:
            return nombre
    return "Pobre"


def legible(f: str) -> str:
    """Nombre legible de una columna transformada (p. ej. 'expr_mapt' -> 'expresión MAPT')."""
    f = f.replace("missingindicator_", "")
    if f.startswith("expr_"):
        return f"expresión {f[5:].upper()}"
    if f.startswith("mut_"):
        return f"mutación {f[4:].upper()}"
    return f


class Predictor:
    """Modelo final + explicador SHAP, listo para generar informes de pacientes."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.prep = pipe.named_steps["prep"]
        self.explicador = shap.TreeExplainer(pipe.named_steps["clf"])
        self.nombres = self.prep.get_feature_names_out()

    def informe(self, X: pd.DataFrame, n_factores: int = N_FACTORES) -> str:
        """Informe en texto para una paciente (X con una sola fila)."""
        p = self.pipe.predict_proba(X)[0, 1]
        sv = self.explicador(self.prep.transform(X)).values[0]
        x = X.iloc[0]

        lineas = [
            f"Datos clínicos: tumor {x.tamano_tumor_mm:.0f} mm, {x.ganglios_positivos:.0f} "
            f"{'ganglio positivo' if x.ganglios_positivos == 1 else 'ganglios positivos'}, "
            f"grado {x.grado_histologico:.0f}; PAM50 {x.pam50}, IntClust {x.intclust}",
            (f"NPI: {x.npi:.2f}".replace(".", ",") if pd.notna(x.npi) else "NPI: no disponible") + f" (grupo {grupo_npi(x.npi)})",
            f"Probabilidad estimada de muerte por cáncer de mama a 5 años: {p * 100:.1f} %".replace(".", ","),
            "Factores que más modifican el riesgo (SHAP, log-odds):",
        ]
        for i in np.argsort(-np.abs(sv))[:n_factores]:
            flecha = "↑" if sv[i] > 0 else "↓"
            lineas.append(f"  {flecha} {legible(self.nombres[i])}: {sv[i]:+.2f}".replace(".", ","))
        return "\n".join(lineas)


# =============================================================================
# Ejemplo: dos pacientes con el mismo NPI
# =============================================================================
def par_mismo_npi(X_te: pd.DataFrame, p: np.ndarray) -> tuple:
    """Dentro del grupo moderado del NPI, el par de pacientes con el mismo NPI (redondeado a
    0,01) y la mayor diferencia de probabilidad predicha. Devuelve (índice menor, índice mayor)."""
    df = X_te.assign(p=p)
    moderado = df[(df.npi > 3.4) & (df.npi <= 5.4)]

    mejor = None  # (diferencia, índice de menor riesgo, índice de mayor riesgo)
    for _, g in moderado.groupby(moderado.npi.round(2)):
        if len(g) >= 2 and (mejor is None or g.p.max() - g.p.min() > mejor[0]):
            mejor = (g.p.max() - g.p.min(), g.p.idxmin(), g.p.idxmax())
    return mejor[1], mejor[2]


def main() -> None:
    guardado = joblib.load(RES / "modelos.joblib")
    X_te, y_te = guardado["X_te"], guardado["y_te"]
    predictor = Predictor(guardado["modelos"][MODELO])

    p = predictor.pipe.predict_proba(X_te)[:, 1]
    desenlace = pd.Series(y_te, index=X_te.index)
    idx_a, idx_b = par_mismo_npi(X_te, p)

    salida = []
    for nombre, idx in [("Paciente A", idx_a), ("Paciente B", idx_b)]:
        real = "muerte por cáncer" if desenlace[idx] else "sin evento"
        salida.append(f"=== {nombre} (desenlace real: {real} a 5 años) ===\n"
                      f"{predictor.informe(X_te.loc[[idx]])}\n")

    texto = "\n".join(salida)
    print(texto)
    # utf-8 explícito: las flechas ↑/↓ no existen en la codificación por defecto de Windows
    (RES / "ejemplo_prediccion.txt").write_text(texto, encoding="utf-8")


if __name__ == "__main__":
    main()
