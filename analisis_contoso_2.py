
"""
Proyecto Contoso Sales
Paso 1.2: Clasificación y estadística descriptiva.
Se utilizan los resultados del procesamiento anterior.
"""

from pathlib import Path

try:
    # Importación dinámica para evitar avisos del editor si el entorno
    # todavía no tiene pandas configurado como dependencia.
    import importlib

    pd = importlib.import_module("pandas")
except ModuleNotFoundError as error:
    raise SystemExit(
        "Error: pandas no está instalado en el entorno de Python activo. "
        "Instálelo con 'python -m pip install pandas'."
    ) from error

# Carpeta de resultados del análisis anterior
CARPETA = Path(__file__).resolve().parent
RESULTADOS = CARPETA / "Resultados_Paso1"

# Cargar las tablas previamente generadas
columnas = pd.read_csv(
    RESULTADOS / "02_descripcion_columnas.csv",
    sep=";", decimal=",", encoding="utf-8-sig"
)

frecuencias = pd.read_csv(
    RESULTADOS / "03_frecuencias.csv",
    sep=";", decimal=",", encoding="utf-8-sig"
)

estadisticas = pd.read_csv(
    RESULTADOS / "04_estadisticas_variables.csv",
    sep=";", decimal=",", encoding="utf-8-sig"
)

# -------------------------------------------------
# 1. Clasificación de variables por tabla
# -------------------------------------------------

print("\n=== CLASIFICACIÓN DE VARIABLES ===")

for tabla in columnas["Tabla"].unique():

    print(f"\nTABLA: {tabla}")

    seleccion = columnas[
        columnas["Tabla"] == tabla
    ]

    print(seleccion[
        ["Columna", "Tipo_Python",
         "Naturaleza", "Valores_faltantes"]
    ].to_string(index=False))


# -------------------------------------------------
# 2. Frecuencias de variables categóricas
# -------------------------------------------------

print("\n=== FRECUENCIAS CATEGÓRICAS ===")

variables = [
    "Devolución",
    "Venta_type",
    "Devolución_type"
]

for variable in variables:

    tabla = frecuencias[
        frecuencias["Variable"] == variable
    ].copy()

    tabla["Porcentaje"] = (
        tabla["Probabilidad"] * 100
    )

    print(f"\nVariable: {variable}")

    print(tabla[
        ["Valor", "Frecuencia", "Porcentaje"]
    ].to_string(index=False))


# -------------------------------------------------
# 3. Estadística descriptiva
# -------------------------------------------------

print("\n=== ESTADÍSTICA DESCRIPTIVA ===")

columnas_estadisticas = [
    "Variable",
    "Media",
    "Mediana",
    "Varianza_poblacional",
    "Desviacion_estandar",
    "Asimetria",
    "Curtosis_exceso"
]

print(
    estadisticas[columnas_estadisticas]
    .round(4)
    .to_string(index=False)
)

print("\nANÁLISIS 1.2 COMPLETADO")
