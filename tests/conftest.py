import csv
from pathlib import Path

import pytest

DATOS = Path(__file__).parent / "datos"


def leer_columnas(nombre):
    with open(DATOS / nombre, newline="") as f:
        filas = list(csv.DictReader(f))
    return {c: [fila[c] for fila in filas] for c in filas[0]}


@pytest.fixture(scope="session")
def muestra():
    """Muestra sintética estratificada y por conglomerados; el estrato 6 tiene uno solo."""
    return {c: [float(x) for x in v] for c, v in leer_columnas("muestra.csv").items()}


@pytest.fixture(scope="session")
def casos_informalidad():
    """600 casos sintéticos clasificados por la traducción original en Polars."""
    return leer_columnas("informalidad.csv")
