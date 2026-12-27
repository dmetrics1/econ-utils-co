"""Tests de la regla oficial de informalidad."""

import numpy as np
import pytest

from econ_utils_co import VARIABLES_INFORMALIDAD, clasificar_formalidad


def persona(**codigos):
    fila = {c: [None] for c in VARIABLES_INFORMALIDAD}
    fila |= {"OCI": [1], "PER": [2025]}
    return fila | {c: [v] for c, v in codigos.items()}


def test_coincide_con_la_traduccion_validada(casos_informalidad):
    # Esa traducción reproduce el anexo estadístico del DANE; ver el módulo.
    datos = {**casos_informalidad, "OCI": [1] * len(casos_informalidad["EI"])}
    esperado = [float(x) if x else np.nan for x in casos_informalidad["EI"]]
    np.testing.assert_array_equal(clasificar_formalidad(datos), esperado)
    assert {0.0, 1.0} <= set(esperado)


ASALARIADO_FORMAL = {"P6430": 1, "P6100": 1, "P6110": 1, "P6920": 1, "P6930": 1, "P6940": 1}


@pytest.mark.parametrize(
    ("codigos", "esperado"),
    [
        (ASALARIADO_FORMAL, 1),
        (ASALARIADO_FORMAL | {"P6920": 2}, 0),  # no cotiza a pensión
        (ASALARIADO_FORMAL | {"P6100": 3}, 0),  # salud subsidiada
        ({"P6430": 2}, 1),  # empleado del gobierno
        ({"P6430": 6}, 0),  # familiar sin remuneración
        ({"P6430": 1, "RAMA2D_R4": "84"}, 1),  # administración pública
        # Negocio con registro mercantil: cuenta si se renovó desde el año anterior.
        ({"P6430": 4, "P6765": 7, "P3067": 1, "P3067S1": 1, "P3067S2": 2024}, 1),
        ({"P6430": 4, "P6765": 7, "P3067": 1, "P3067S1": 1, "P3067S2": 2023}, 0),
        # Sin información, decide el oficio. "0110" llega como 110 en los CSV.
        ({"P6430": 4, "P6765": 1, "P3065": 9, "P3066": 9, "OFICIO_C8": 110}, 1),
        ({"P6430": 4, "P6765": 1, "P3065": 9, "P3066": 9, "OFICIO_C8": "5223"}, 0),
    ],
)
def test_casos_tipicos(codigos, esperado):
    assert clasificar_formalidad(persona(**codigos))[0] == esperado


def test_no_ocupados_quedan_sin_clasificar():
    assert np.isnan(clasificar_formalidad(persona(OCI=None, P6430=2))[0])


def test_columnas_faltantes():
    with pytest.raises(KeyError, match="P3068"):
        clasificar_formalidad({c: [1] for c in VARIABLES_INFORMALIDAD if c != "P3068"})


def test_acepta_dataframe():
    pd = pytest.importorskip("pandas")
    assert clasificar_formalidad(pd.DataFrame(persona(P6430=2))).tolist() == [1.0]
