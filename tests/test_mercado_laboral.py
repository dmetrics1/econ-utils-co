"""Tests de indicadores del mercado laboral."""

import math

import numpy as np
import pytest

from econ_utils_co import (
    medida_compuesta_subutilizacion,
    porcentaje_pet,
    resumen_mercado_laboral,
    tasa_bruta_participacion,
    tasa_combinada_desempleo_ftp,
    tasa_combinada_subocupacion_desempleo,
    tasa_desempleo,
    tasa_global_participacion,
    tasa_informalidad,
    tasa_ocupacion,
    tasa_subocupacion,
    td,
    tgp,
    to,
)


def test_tasa_desempleo():
    # 10 desocupados de una PEA de 100 → TD = 10%
    assert tasa_desempleo(desocupados=10, pea=100) == pytest.approx(10.0)


def test_tasa_ocupacion():
    assert tasa_ocupacion(ocupados=90, pet=200) == pytest.approx(45.0)


def test_tgp():
    assert tasa_global_participacion(pea=100, pet=200) == pytest.approx(50.0)


def test_alias_cortos_equivalen():
    assert td(10, 100) == tasa_desempleo(10, 100)
    assert to(90, 200) == tasa_ocupacion(90, 200)
    assert tgp(100, 200) == tasa_global_participacion(100, 200)


def test_denominador_cero_es_nan():
    assert math.isnan(tasa_desempleo(10, 0))
    assert math.isnan(tasa_ocupacion(90, 0))
    assert math.isnan(tasa_global_participacion(100, 0))


def test_relacion_coherente():
    # PEA = ocupados + desocupados; TGP >= TO siempre (PEA >= ocupados).
    ocupados, desocupados, pet = 90, 10, 200
    pea = ocupados + desocupados
    assert tgp(pea, pet) >= to(ocupados, pet)


def test_tasas_complementarias():
    assert porcentaje_pet(pet=80, pt=100) == 80.0
    assert tasa_bruta_participacion(ft=50, pt=100) == 50.0
    assert tasa_subocupacion(subocupados=8, ft=100) == 8.0
    assert tasa_combinada_subocupacion_desempleo(sih=5, desocupados=10, ft=100) == 15.0
    assert tasa_combinada_desempleo_ftp(desocupados=15, ftp=25, ft=100) == 32.0
    assert medida_compuesta_subutilizacion(sih=5, desocupados=10, ftp=25, ft=100) == 32.0


@pytest.mark.parametrize(
    ("ocupados", "informales", "publicada"),
    [(22032.2, 12766.2, 57.9), (22788.4, 12844.1, 56.4), (23036.0, 12877.8, 55.9)],
)
def test_informalidad_nacional_2022_2024(ocupados, informales, publicada):
    assert round(tasa_informalidad(informales, ocupados), 1) == publicada


def test_tasas_con_arrays():
    np.testing.assert_array_equal(td([1, 2], [10, 0]), [10.0, np.nan])


def test_tasas_con_pandas_alinean_por_indice():
    pd = pytest.importorskip("pandas")
    ds = pd.Series({"Magdalena": 1, "Cesar": 4, "Vaupés": 0})
    ft = pd.Series({"Vaupés": 0, "Cesar": 20, "Magdalena": 10})
    tasa = td(ds, ft)
    assert tasa["Magdalena"] == 10.0
    assert tasa["Cesar"] == 20.0
    assert math.isnan(tasa["Vaupés"])


def test_resumen_desde_microdatos():
    datos = {
        "ocupado": [1, None, None, None],
        "desocupado": [None, 1, None, None],
        "edad": [30, 40, 70, 8],
        "fex": [900, 100, 1000, 500],
    }
    mes = resumen_mercado_laboral(**datos)
    assert (mes.poblacion_total, mes.pet, mes.fuerza_trabajo) == (2500, 2000, 1000)
    assert mes.fuera_fuerza_trabajo == 1000
    anio = resumen_mercado_laboral(**datos, periodos=12)
    assert anio.ocupados == pytest.approx(75)
    assert (anio.td, anio.to, anio.tgp) == pytest.approx((mes.td, mes.to, mes.tgp))


def test_resumen_rechaza_doble_condicion():
    with pytest.raises(ValueError, match="ocupadas y desocupadas"):
        resumen_mercado_laboral([1], [1], [30], [1])
    with pytest.raises(ValueError, match="periodos"):
        resumen_mercado_laboral([1], [0], [30], [1], periodos=0)
