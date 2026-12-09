
"""
IE0405 - Proyecto 01: Contoso Sales
PASO 2: Distribuciones empíricas de probabilidad.
"""

from pathlib import Path
from collections import Counter

import pandas as pd  # type: ignore[reportMissingModuleSource]
import numpy as np
import matplotlib.pyplot as plt

# Configuración de carpetas
BASE = Path(__file__).resolve().parent
TXT = sorted(BASE.glob("FactSales*.txt"))[0]

ANTERIOR = BASE / "Resultados_Paso1"
SALIDA = BASE / "Resultados_Paso2"
SALIDA.mkdir(exist_ok=True)

# Cargar mínimos y máximos del análisis anterior
estad = pd.read_csv(
    ANTERIOR / "04_estadisticas_variables.csv",
    sep=";", decimal=",", encoding="utf-8-sig"
).set_index("Variable")

continuas = ["Precio_unitario", "Ingresos"]

# Intervalos de amplitud variable para representar
# mejor los valores pequeños y los valores extremos
bordes = {}

for col in continuas:
    minimo = float(estad.loc[col, "Minimo"])
    maximo = float(estad.loc[col, "Maximo"])

    bordes[col] = np.geomspace(
        minimo, maximo * (1 + 1e-8), 65
    )

conteos = {
    col: np.zeros(64, dtype=np.int64)
    for col in continuas
}

frecuencia_cantidad = Counter()


def convertir_numero(serie):
    """Convierte los importes al formato numérico."""
    texto = serie.astype("string")

    for caracter in ["\u00a0", "\u202f", " "]:
        texto = texto.str.replace(
            caracter, "", regex=False
        )

    texto = texto.str.replace(
        ",", ".", regex=False
    )

    return pd.to_numeric(texto, errors="coerce")


# --------------------------------------------
# Lectura por bloques de FactSales
# --------------------------------------------

for numero, bloque in enumerate(
    pd.read_csv(
        TXT,
        sep="\t",
        encoding="utf-8-sig",
        dtype="string",
        chunksize=100_000,
        usecols=[
            "Cantidad_total",
            "Precio_unitario",
            "Ingresos"
        ]
    ),
    start=1
):

    cantidad = pd.to_numeric(
        bloque["Cantidad_total"]
    ).astype(int)

    frecuencia_cantidad.update(
        cantidad.value_counts().to_dict()
    )

    for col in continuas:
        valores = convertir_numero(
            bloque[col]
        ).to_numpy(dtype=float)

        conteos[col] += np.histogram(
            valores, bins=bordes[col]
        )[0]

    print(f"Bloque {numero} procesado")


# --------------------------------------------
# 1. Distribución discreta de Cantidad_total
# --------------------------------------------

N = sum(frecuencia_cantidad.values())

pmf = pd.DataFrame(
    sorted(frecuencia_cantidad.items()),
    columns=["Cantidad_total", "Frecuencia"]
)

pmf["Probabilidad"] = pmf["Frecuencia"] / N

pmf.to_csv(
    SALIDA / "pmf_cantidad.csv",
    index=False
)

print("\n=== CANTIDAD TOTAL ===")
print("Suma de probabilidades:",
      pmf["Probabilidad"].sum())

# Mostrar los 15 valores más frecuentes
top = pmf.nlargest(15, "Probabilidad")
top = top.sort_values("Cantidad_total")

plt.figure(figsize=(10, 5))
plt.bar(
    top["Cantidad_total"].astype(str),
    top["Probabilidad"]
)

plt.xlabel("Cantidad total")
plt.ylabel("Probabilidad")
plt.title("15 cantidades más frecuentes")
plt.tight_layout()

plt.savefig(
    SALIDA / "pmf_cantidad.png",
    dpi=200
)
plt.close()


# --------------------------------------------
# 2. Densidades de Precio e Ingresos
# --------------------------------------------

for col in continuas:

    limites = bordes[col]
    ancho = np.diff(limites)

    frecuencias = conteos[col]
    probabilidades = frecuencias / N

    # Densidad = probabilidad / ancho
    densidad = probabilidades / ancho

    resultados = pd.DataFrame({
        "Limite_inferior": limites[:-1],
        "Limite_superior": limites[1:],
        "Frecuencia": frecuencias,
        "Probabilidad": probabilidades,
        "Densidad": densidad
    })

    resultados.to_csv(
        SALIDA / f"densidad_{col}.csv",
        index=False
    )

    centros = np.sqrt(
        limites[:-1] * limites[1:]
    )

    plt.figure(figsize=(10, 5))
    plt.plot(centros, densidad)

    plt.xscale("log")
    plt.xlabel(f"{col} (escala logarítmica)")
    plt.ylabel("Densidad de probabilidad")
    plt.title(f"Densidad empírica: {col}")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        SALIDA / f"densidad_{col}.png",
        dpi=200
    )
    plt.close()

    integral = np.sum(densidad * ancho)

    print(f"\n=== {col} ===")
    print("Integral de la densidad:", integral)

print("\nPASO 2 COMPLETADO")
print("Resultados guardados en:", SALIDA)
