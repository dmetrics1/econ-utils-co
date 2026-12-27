"""Contrasta la librería con la hoja "Errores relativos" del anexo de la GEIH.

Compara, para el último mes y el último trimestre del anexo, el valor, el margen de
error y la significancia del cambio anual de seis indicadores. Los microdatos no se
distribuyen con el paquete.

Uso: python scripts/validar_geih.py anexo.xlsx año mes base.csv [base.csv ...]
     python scripts/validar_geih.py anex-GEIH-dic2024.xlsx 2024 12 geih_2023.csv geih_2024.csv

Requiere polars y openpyxl. Las bases son las anuales, con los módulos ya unidos, y
deben incluir el trimestre de ``año`` y el del año anterior.
"""

import sys

import openpyxl
import polars as pl

from econ_utils_co import Encuesta

COLUMNAS = ["PER", "MES", "DPTO", "AREA", "CLASE", "DIRECTORIO", "FEX_C18", "OCI", "FT"]
INDICADORES = {
    "(tgp)": "tgp", "(to)": "to", "(td)": "td", "población ocupada": "ocupados",
    "población desocupada": "desocupados", "fuera de la fuerza": "fuera_ft",
}  # fmt: skip
DOMINIOS = {
    "TOTAL NACIONAL": None,
    "TOTAL CABECERAS": "cabeceras",
    "TOTAL CENTROS POBLADOS Y RURAL DISPERSO": "rural",
    "TOTAL 13 CIUDADES Y ÁREAS METROPOLITANAS": "13 ciudades",
}


def leer(ruta: str) -> pl.DataFrame:
    if ruta.endswith(".parquet"):
        return pl.read_parquet(ruta)
    with open(ruta, "rb") as f:
        separador = ";" if b";" in f.readline() else ","
    return pl.read_csv(ruta, separator=separador, infer_schema=False, encoding="utf8-lossy")


def preparar(d: pl.DataFrame) -> pl.DataFrame:
    edad = "PET" if "PET" in d.columns else "P6040"
    texto = [pl.col(c).cast(pl.String).str.strip_chars() for c in [*COLUMNAS, edad]]
    return d.select(texto).with_columns(
        pl.col("FEX_C18").str.replace(",", ".", literal=True),
        pl.col("PER").cast(pl.Float64).cast(pl.Int64),
        pl.col("MES").cast(pl.Float64).cast(pl.Int64),
    )


def errores(anexo: str):
    """Filas (dominio, es trimestre, indicador, significativa, inferior, superior)."""
    dominio, trimestre = None, False
    libro = openpyxl.load_workbook(anexo, read_only=True, data_only=True)
    for fila in libro["Errores relativos"].iter_rows(values_only=True):
        f = [c for c in fila if c is not None]
        if len(f) == 1 and str(f[0]).strip().upper() in DOMINIOS:
            dominio = str(f[0]).strip().upper()
        elif len(f) > 1 and isinstance(f[0], str) and "20" in f[0]:
            trimestre = "-" in f[0]
        elif len(f) == 6 and dominio:
            nombre = next((v for k, v in INDICADORES.items() if k in str(f[1]).lower()), None)
            if nombre:
                yield dominio, trimestre, nombre, str(f[2]).strip().upper() == "SI", f[3], f[4]


def main(anexo: str, anio: str, mes: str, *bases: str) -> None:
    a, m = int(anio), int(mes)
    d = pl.concat([preparar(leer(b)) for b in bases])
    d = d.filter(pl.col("PER").is_in([a - 1, a]), pl.col("MES").is_between(m - 2, m))
    encuestas = {True: Encuesta.geih(d), False: Encuesta.geih(d.filter(pl.col("MES") == m))}
    iguales, razones, diferencias = 0, [], []
    for dominio, trimestre, nombre, significativa, inferior, superior in errores(anexo):
        c = encuestas[trimestre].comparar(nombre, "PER", a - 1, a, donde=DOMINIOS[dominio])
        escala = 1 if nombre in ("tgp", "to", "td") else 1000  # el anexo va en miles
        oficial, valor = (inferior + superior) / 2, c.actual.valor / escala
        razones.append(c.actual.margen_error / escala / ((superior - inferior) / 2))
        diferencias.append(abs(valor / oficial - 1))
        iguales += c.significativa == significativa
        print(
            f"{dominio[:20]:21}{'trimestre' if trimestre else 'mes':10}{nombre:12}"
            f"{valor:11.3f} DANE {oficial:11.3f}  error propio/DANE {razones[-1]:.2f}  "
            f"p={c.valor_p:.3f} {'' if c.significativa == significativa else '<- difiere del DANE'}"
        )
    print(f"\nDiferencia relativa máxima del valor: {max(diferencias):.1e}")
    print(f"Error propio / DANE: de {min(razones):.2f} a {max(razones):.2f}")
    print(f"Significancia: {iguales} de {len(razones)} iguales al DANE")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
