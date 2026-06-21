"""Tests de indicadores del mercado laboral."""

import math

import pytest

from econ_utils_co import (
    tasa_desempleo,
    tasa_global_participacion,
    tasa_ocupacion,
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
