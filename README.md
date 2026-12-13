# Predicción explicable de la mortalidad específica por cáncer de mama a 5 años (METABRIC)

Código del Trabajo Fin de Máster de Jesús Rajado Rojas (Máster en Aplicaciones de IA en Sanidad, CEMP).

Se compara el *Nottingham Prognostic Index* (NPI) con modelos de aprendizaje automático (regresión logística, *random forest*, XGBoost y perceptrón multicapa) y se cuantifica el valor añadido de los datos genómicos (firmas moleculares, expresión de 489 genes y mutaciones) para predecir la muerte por cáncer de mama en los cinco años siguientes al diagnóstico.

## Datos

El fichero `METABRIC_RNA_Mutation.csv` no se incluye en el repositorio. Descárgalo de Kaggle ("Breast Cancer Gene Expression Profiles (METABRIC)") y guárdalo en:

```
data/raw/METABRIC_RNA_Mutation.csv
```

## Instalación

```
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Ejecución

Los scripts se ejecutan desde `src/` y en este orden:

| Paso | Script | Qué hace | Tiempo aprox. |
|---|---|---|---|
| 1 | `01_preparacion.py` | Limpieza, cohorte, variable objetivo, NPI recalculado, selección de mutaciones | < 1 min |
| 2 | `02_eda.py` | Análisis exploratorio (tablas t04-t07, figuras f01-f10) | 1-2 min |
| 3 | `03_modelado.py` | Ajuste de 29 modelos, evaluación en prueba y validación cruzada repetida 5×5 | ~60 min |
| 3b | `03b_sensibilidad.py` | Sensibilidad excluyendo las muertes por otras causas | ~45 min |
| 4 | `04_explicabilidad.py` | SHAP, coeficientes lasso e importancia por permutación | 2-3 min |
| 5 | `05_cox.py` | Sensibilidad con un modelo de Cox de causa específica | 2-3 min |
| 6 | `06_prediccion_paciente.py` | Informe de riesgo explicado para dos pacientes de ejemplo | < 1 min |

```
cd src
python 01_preparacion.py
python 02_eda.py
python 03_modelado.py
python 03b_sensibilidad.py
python 04_explicabilidad.py
python 05_cox.py
python 06_prediccion_paciente.py
```

## Estructura

```
src/                código del análisis (config.py, utils.py, modelos.py y los pasos 01-06)
data/raw/           datos originales (no versionados)
results/            cohortes, modelos entrenados, hiperparámetros y AUC por pliegue
reports/tables/     tablas (t00-t16)
reports/figures/    figuras (f01-f20)
notebooks/          cuadernos de aprendizaje
```

## Notas metodológicas

- **Variable objetivo:** muerte por cáncer de mama a ≤ 60 meses = 1. Las pacientes vivas con < 60 meses de seguimiento se excluyen; las muertes por otras causas cuentan como 0 (con análisis de sensibilidad que las excluye).
- **NPI:** la columna `nottingham_prognostic_index` del fichero usa 0,002 × tamaño (mm) en lugar de 0,2 × tamaño (cm) y trata como 0 los componentes ausentes. El NPI se recalcula con la fórmula original en `01_preparacion.py` (el valor del fichero se conserva como `npi_dataset`, solo para documentar la corrección).
- **Fuga de información:** se excluyen el tiempo y el estado de supervivencia, la causa de muerte, los tratamientos y la cohorte. Todo el preprocesado está dentro de un `Pipeline` de scikit-learn.
- **Validación:** los hiperparámetros se eligen con el 75 % de entrenamiento y la validación cruzada repetida 5×5 no está anidada (limitación descrita en la memoria).
- Semilla fija (42). Con otras versiones de XGBoost los AUC pueden variar en la tercera cifra decimal.
