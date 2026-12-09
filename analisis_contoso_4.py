
"""
IE0405 - Proyecto Contoso Sales
PASO 2.2: Momentos y dependencia estadística.

Variables:
X = Cantidad_total
Y = Precio_unitario
Z = Ingresos
"""

from pathlib import Path
import numpy as np

try:
    import pandas as pd  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "Falta la dependencia 'pandas'. Instálala en el mismo entorno de Python "
        "que usa VS Code con: python -m pip install pandas"
    ) from exc

BASE = Path(__file__).resolve().parent
TXT = sorted(BASE.glob("FactSales*.txt"))[0]

SALIDA = BASE / "Resultados_Paso2"
SALIDA.mkdir(exist_ok=True)

variables = [
    "Cantidad_total",
    "Precio_unitario",
    "Ingresos"
]

# Acumuladores para momentos y productos cruzados
N = 0
suma = np.zeros(3)
suma_cuadrados = np.zeros(3)
suma_productos = np.zeros((3, 3))


def limpiar_numero(serie):
    """Convierte números con formato decimal español."""
    serie = serie.astype("string")

    for simbolo in ["\u00a0", "\u202f", " "]:
        serie = serie.str.replace(
            simbolo, "", regex=False
        )

    serie = serie.str.replace(
        ",", ".", regex=False
    )

    return pd.to_numeric(serie, errors="raise")


# ------------------------------------------
# Lectura de los registros
# ------------------------------------------

for i, bloque in enumerate(
    pd.read_csv(
        TXT,
        sep="\t",
        encoding="utf-8-sig",
        usecols=variables,
        dtype="string",
        chunksize=100_000
    ),
    start=1
):

    # Matriz con las tres variables
    matriz = np.column_stack([
        limpiar_numero(
            bloque[v]
        ).to_numpy(dtype=float)
        for v in variables
    ])

    N += len(matriz)

    # Primer momento: suma de valores
    suma += np.sum(matriz, axis=0)

    # Segundo momento: suma de cuadrados
    suma_cuadrados += np.sum(
        matriz**2, axis=0
    )

    # Productos cruzados entre variables
    suma_productos += matriz.T @ matriz

    print(f"Bloque {i} procesado")


# ------------------------------------------
# 1. Momentos estadísticos
# ------------------------------------------

media = suma / N

segundo_momento = suma_cuadrados / N

varianza = segundo_momento - media**2

desviacion = np.sqrt(varianza)

print("\n=== MOMENTOS ESTADÍSTICOS ===")

momentos = pd.DataFrame({
    "Variable": variables,
    "E[X]": media,
    "E[X^2]": segundo_momento,
    "Varianza": varianza,
    "Desviacion": desviacion
})

print(momentos.to_string(index=False))


# ------------------------------------------
# 2. Covarianzas
# ------------------------------------------

# E[Xi Xj]
esperanza_productos = suma_productos / N

# Cov(Xi,Xj) = E[Xi Xj] - E[Xi]E[Xj]
covarianza = (
    esperanza_productos
    - np.outer(media, media)
)

tabla_cov = pd.DataFrame(
    covarianza,
    index=variables,
    columns=variables
)

print("\n=== MATRIZ DE COVARIANZA ===")
print(tabla_cov.round(4))


# ------------------------------------------
# 3. Correlación de Pearson
# ------------------------------------------

# rho = Cov(X,Y)/(sigma_X * sigma_Y)
denominador = np.outer(
    desviacion, desviacion
)

correlacion = covarianza / denominador

tabla_corr = pd.DataFrame(
    correlacion,
    index=variables,
    columns=variables
)

print("\n=== MATRIZ DE CORRELACIÓN ===")
print(tabla_corr.round(6))


# ------------------------------------------
# 4. Comprobación de los ingresos
# ------------------------------------------

EX, EY, EZ = media

EXY = esperanza_productos[0, 1]
COV_XY = covarianza[0, 1]

verificacion = EX * EY + COV_XY

print("\n=== COMPROBACIÓN MATEMÁTICA ===")

print(f"E[X] = {EX:.8f}")
print(f"E[Y] = {EY:.8f}")
print(f"E[Z] = {EZ:.8f}")
print(f"E[XY] = {EXY:.8f}")

print(f"Cov(X,Y) = {COV_XY:.8f}")

print(
    "E[X]E[Y] + Cov(X,Y) =",
    f"{verificacion:.8f}"
)

print(
    "Diferencia =",
    f"{abs(EZ - verificacion):.12f}"
)


# ------------------------------------------
# 5. Exportación de resultados
# ------------------------------------------

momentos.to_csv(
    SALIDA / "06_momentos_segundo_orden.csv",
    index=False,
    sep=";",
    decimal=",",
    encoding="utf-8-sig"
)

tabla_cov.to_csv(
    SALIDA / "07_covarianzas.csv",
    sep=";",
    decimal=",",
    encoding="utf-8-sig"
)

tabla_corr.to_csv(
    SALIDA / "08_correlaciones.csv",
    sep=";",
    decimal=",",
    encoding="utf-8-sig"
)

print("\nANÁLISIS DE DEPENDENCIA COMPLETADO")
