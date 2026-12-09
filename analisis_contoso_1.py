"""
IE0405 - Proyecto 01: Contoso Sales
PASO 1: Exploración y validación de los datos.

Colocar este archivo .py en la misma carpeta que:
    - Contoso Sales.xlsx
    - FactSales.txt
Los archivos también pueden tener sufijos como (2).

Requiere: pandas, numpy y openpyxl.
    conda install pandas numpy openpyxl
    o
    pip install pandas numpy openpyxl

Las salidas se guardan en 'Resultados_Paso1'.
"""

from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import importlib

try:
    pd = importlib.import_module("pandas")
except ModuleNotFoundError as error:
    if error.name == "pandas":
        raise RuntimeError(
            " pandas is required. Install it with: pip install pandas"
        ) from error
    raise

CARPETA = Path(__file__).resolve().parent
SALIDA = CARPETA / "Resultados_Paso1"
SALIDA.mkdir(exist_ok=True)
TAM_BLOQUE = 100_000


def encontrar_archivo(patron):
    archivos = sorted(CARPETA.glob(patron))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontró {patron} en {CARPETA}. "
            "Copiar ambos archivos de datos a la carpeta del script."
        )
    if len(archivos) > 1:
        print(f"Aviso: se encontraron varios {patron}. Se utilizará {archivos[0].name}.")
    return archivos[0]


def clasificar_variable(nombre, datos):
    """Clasificación conceptual: los ID son categóricos, aunque sean enteros."""
    identificadores = {
        "OrderID", "ChannelKey", "channelKey", "StoreKey", "ProductKey",
        "PromotionKey", "GeographyKey", "ProductCategoryKey",
        "ProductSubcategoryKey", "ClassID", "ColorID", "PromotionLabel",
    }
    discretas = {"SalesQuantity", "ReturnQuantity", "Cantidad_total", "EmployeeCount", "Promo_days"}
    continuas = {"Precio_unitario", "Ingresos", "UnitPrice", "UnitCost", "Weight", "SellingAreaSize", "DiscountPercent"}
    if "Date" in nombre or nombre.endswith("Fecha"):
        return "Temporal"
    if nombre in identificadores or nombre.endswith("Key"):
        return "Categórica (identificador)"
    if nombre in discretas:
        return "Cuantitativa discreta"
    if nombre in continuas:
        return "Cuantitativa continua"
    if pd.api.types.is_numeric_dtype(datos):
        return "Cuantitativa (revisar significado)"
    return "Categórica o texto"


def guardar_csv(tabla, nombre):
    """Separador ; para facilitar la apertura en Excel en español."""
    tabla.to_csv(SALIDA / nombre, index=False, sep=";", decimal=",", encoding="utf-8-sig")


def limpiar_numero(columna):
    """Convierte '1\u00a0980' en 1980 y '186,9' en 186.9."""
    texto = columna.astype("string")
    texto = (texto.str.replace("\u00a0", "", regex=False)
                  .str.replace("\u202f", "", regex=False)
                  .str.replace(" ", "", regex=False)
                  .str.replace(",", ".", regex=False))
    return pd.to_numeric(texto, errors="coerce")


def estadisticas_desde_frecuencias(frec):
    """Medidas poblacionales sin cargar 2.28 millones de filas en memoria."""
    x = np.fromiter(frec.keys(), dtype=float)
    w = np.fromiter(frec.values(), dtype=float)
    n = float(w.sum())
    media = float(np.dot(x, w) / n)
    central = x - media
    varianza = float(np.dot(w, central**2) / n)
    sigma = float(np.sqrt(varianza))
    orden = np.argsort(x)
    xo, wo = x[orden], w[orden]
    acumulada = np.cumsum(wo)
    # Mediana exacta de observaciones, incluidos casos con N par.
    mediana_izq = xo[np.searchsorted(acumulada, (n + 1) // 2)]
    mediana_der = xo[np.searchsorted(acumulada, (n + 2) // 2)]
    mediana = float((mediana_izq + mediana_der) / 2)
    asimetria = float(np.dot(w, central**3) / (n * sigma**3)) if sigma else np.nan
    curtosis = float(np.dot(w, central**4) / (n * sigma**4) - 3) if sigma else np.nan
    return {
        "N": int(n), "Media": media, "Mediana": mediana,
        "Varianza_poblacional": varianza, "Desviacion_estandar": sigma,
        "Asimetria": asimetria, "Curtosis_exceso": curtosis,
        "Minimo": float(x.min()), "Maximo": float(x.max()),
        "Valores_distintos": len(frec),
    }


# 1) EXTRACCIÓN Y PERFIL DE LAS TABLAS DIMENSIONALES
excel = encontrar_archivo("Contoso Sales*.xlsx")
txt = encontrar_archivo("FactSales*.txt")
dimensiones = pd.read_excel(excel, sheet_name=None)
resumen = []
columnas = []
claves_dimensiones = {}

print(f"Archivo Excel: {excel.name}")
for nombre, df in dimensiones.items():
    # Celdas vacías y textos formados solo por espacios cuentan como faltantes.
    df = df.replace(r"^\s*$", np.nan, regex=True)
    dimensiones[nombre] = df
    faltantes = int(df.isna().sum().sum())
    resumen.append({
        "Tabla": nombre, "Filas": len(df), "Columnas": len(df.columns),
        "Celdas_faltantes": faltantes, "Filas_duplicadas": int(df.duplicated().sum()),
    })
    for col in df.columns:
        columnas.append({
            "Tabla": nombre, "Columna": col,
            "Tipo_Python": str(df[col].dtype),
            "Naturaleza": clasificar_variable(col, df[col]),
            "Valores_faltantes": int(df[col].isna().sum()),
            "Valores_distintos": int(df[col].nunique(dropna=True)),
        })
    clave = df.columns[0]
    claves_dimensiones[nombre] = set(pd.to_numeric(df[clave], errors="coerce").dropna().astype(int))
    print(f"  {nombre}: {len(df):,} filas, {len(df.columns)} columnas, {faltantes} faltantes")

# 2) EXTRACCIÓN POR BLOQUES DE FACTSALES
print(f"\nArchivo de ventas: {txt.name}")
frec_categoricas = defaultdict(Counter)
frec_numericas = {v: Counter() for v in ["Cantidad_total", "Precio_unitario", "Ingresos"]}
ausentes = Counter()
conversiones_fallidas = Counter()
fallos = Counter()
fecha_min = None
fecha_max = None
filas = 0
ventas_unidades = 0
devoluciones_unidades = 0
ingresos_totales = 0.0
sum_xy = 0.0
ordenes_vistas = set()

campos_numericos = [
    "OrderID", "channelKey", "StoreKey", "ProductKey", "PromotionKey",
    "SalesQuantity", "ReturnQuantity", "Cantidad_total",
    "Precio_unitario", "Ingresos",
]
mapa_claves = {
    "channelKey": "DimChannel", "StoreKey": "DimStores",
    "ProductKey": "DimProduct", "PromotionKey": "DimPromotion",
}

for numero_bloque, bloque in enumerate(
    pd.read_csv(txt, sep="\t", encoding="utf-8-sig", dtype="string", chunksize=TAM_BLOQUE),
    start=1,
):
    filas += len(bloque)
    ausentes.update(bloque.isna().sum().to_dict())

    # Conversión explícita de todos los importes con coma decimal.
    for col in campos_numericos:
        limpio = limpiar_numero(bloque[col])
        conversiones_fallidas[col] += int((bloque[col].notna() & limpio.isna()).sum())
        bloque[col] = limpio

    # Las fechas del archivo original están en formato día/mes/año.
    fechas = pd.to_datetime(bloque["DateKey"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    conversiones_fallidas["DateKey"] += int((bloque["DateKey"].notna() & fechas.isna()).sum())
    minimo, maximo = fechas.min(), fechas.max()
    if pd.notna(minimo):
        fecha_min = minimo if fecha_min is None else min(fecha_min, minimo)
        fecha_max = maximo if fecha_max is None else max(fecha_max, maximo)

    for nombre in ["Devolución", "Venta_type", "Devolución_type", "channelKey", "SalesQuantity", "ReturnQuantity"]:
        frec_categoricas[nombre].update(bloque[nombre].value_counts(dropna=True).to_dict())

    for nombre in frec_numericas:
        frec_numericas[nombre].update(bloque[nombre].value_counts(dropna=True).to_dict())

    ventas_unidades += int(bloque["SalesQuantity"].sum())
    devoluciones_unidades += int(bloque["ReturnQuantity"].sum())
    ingresos_totales += float(bloque["Ingresos"].sum())
    sum_xy += float((bloque["Cantidad_total"] * bloque["Precio_unitario"]).sum())

    # Control de integridad matemática y de claves foráneas.
    fallos["Cantidad_total distinta a ventas - devoluciones"] += int(
        (bloque["Cantidad_total"] != bloque["SalesQuantity"] - bloque["ReturnQuantity"]).sum()
    )
    diferencia = (bloque["Ingresos"] - bloque["Cantidad_total"] * bloque["Precio_unitario"]).abs()
    fallos["Ingresos distintos a cantidad x precio"] += int((diferencia > 0.01).sum())
    fallos["Devoluciones superiores a unidades vendidas"] += int(
        (bloque["ReturnQuantity"] > bloque["SalesQuantity"]).sum()
    )
    for fk, dimension in mapa_claves.items():
        fallos[f"Clave no encontrada: {fk}"] += int((~bloque[fk].isin(claves_dimensiones[dimension])).sum())

    # Verificación de duplicados de OrderID entre bloques; emplea memoria adicional.
    identificadores = set(bloque["OrderID"].dropna().astype(int))
    fallos["OrderID duplicados"] += int(bloque["OrderID"].duplicated().sum())
    fallos["OrderID repetidos entre bloques"] += len(identificadores & ordenes_vistas)
    ordenes_vistas.update(identificadores)

    print(f"  Bloque {numero_bloque:02d}: {filas:,} filas acumuladas")

# 3) EXPORTACIÓN DE TABLAS PARA EL INFORME
resumen.append({
    "Tabla": "FactSales", "Filas": filas, "Columnas": 14,
    "Celdas_faltantes": sum(ausentes.values()),
    "Filas_duplicadas": "No calculado; se comprobaron los OrderID",
})
for nombre in [
    "OrderID", "DateKey", "channelKey", "StoreKey", "ProductKey", "PromotionKey",
    "SalesQuantity", "ReturnQuantity", "Cantidad_total", "Devolución", "Venta_type",
    "Devolución_type", "Precio_unitario", "Ingresos",
]:
    columnas.append({
        "Tabla": "FactSales", "Columna": nombre,
        "Tipo_Python": "datetime" if nombre == "DateKey" else
                        "float64" if nombre in {"Precio_unitario", "Ingresos"} else
                        "int64" if nombre in campos_numericos else "string",
        "Naturaleza": clasificar_variable(nombre, pd.Series([], dtype="object")),
        "Valores_faltantes": int(ausentes[nombre]),
        "Valores_distintos": int(len(frec_numericas[nombre])) if nombre in frec_numericas else "—",
    })

guardar_csv(pd.DataFrame(resumen), "01_estructura_tablas.csv")
guardar_csv(pd.DataFrame(columnas), "02_descripcion_columnas.csv")

filas_frecuencia = []
for variable, cuenta in frec_categoricas.items():
    n = sum(cuenta.values())
    for valor, frecuencia in cuenta.most_common():
        filas_frecuencia.append({
            "Variable": variable, "Valor": valor, "Frecuencia": frecuencia,
            "Probabilidad": frecuencia / n,
        })
guardar_csv(pd.DataFrame(filas_frecuencia), "03_frecuencias.csv")

estadisticas = []
for variable, cuenta in frec_numericas.items():
    estadisticas.append({"Variable": variable, **estadisticas_desde_frecuencias(cuenta)})
guardar_csv(pd.DataFrame(estadisticas), "04_estadisticas_variables.csv")

# Contraste probabilístico: E[Z] = E[XY] = E[X]E[Y] + Cov(X,Y).
mx = estadisticas[0]["Media"]
my = estadisticas[1]["Media"]
mz = estadisticas[2]["Media"]
exy = sum_xy / filas
covxy = exy - mx * my

with open(SALIDA / "05_resumen_validaciones.txt", "w", encoding="utf-8") as f:
    print(f"Registros FactSales: {filas:,}", file=f)
    print(f"Fechas: {fecha_min.date()} a {fecha_max.date()}", file=f)
    print(f"Unidades vendidas: {ventas_unidades:,}", file=f)
    print(f"Unidades devueltas: {devoluciones_unidades:,}", file=f)
    print(f"Ingresos totales: {ingresos_totales:,.2f}", file=f)
    print(f"E[X] = {mx:.8f}; E[Y] = {my:.8f}; E[Z] = {mz:.8f}", file=f)
    print(f"E[XY] = {exy:.8f}; Cov(X,Y) = {covxy:.8f}", file=f)
    print(f"E[X]*E[Y] + Cov(X,Y) = {mx * my + covxy:.8f}", file=f)
    print("\nFaltantes en FactSales:", dict(ausentes), file=f)
    print("Conversiones fallidas:", dict(conversiones_fallidas), file=f)
    print("Verificaciones e inconsistencias:", dict(fallos), file=f)

print("\nPROCESO COMPLETADO")
print(f"Ingresos totales: {ingresos_totales:,.2f}")
print(f"E[Ingresos]: {mz:.4f} | E[Cantidad x Precio]: {exy:.4f}")
print(f"Los archivos CSV y el resumen se encuentran en: {SALIDA}")
 