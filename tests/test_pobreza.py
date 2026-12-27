"""Tests de pobreza monetaria, desigualdad e IPM."""

import math

import numpy as np
import pytest

from econ_utils_co import (
    PESOS_IPM,
    brecha_pobreza,
    fgt,
    gini,
    incidencia_pobreza,
    pobreza_multidimensional,
    puntaje_privaciones,
    severidad_pobreza,
)

# ── FGT ──────────────────────────────────────────────────────────────────────


def test_fgt_a_mano():
    y, w = [50, 80, 200], [1, 1, 2]
    assert incidencia_pobreza(y, 100, w) == pytest.approx(50)
    assert brecha_pobreza(y, 100, w) == pytest.approx((0.5 + 0.2) / 4 * 100)
    assert severidad_pobreza(y, 100, w) == pytest.approx((0.25 + 0.04) / 4 * 100)


def test_quien_iguala_la_linea_no_es_pobre():
    assert incidencia_pobreza([100], 100, [1]) == 0


def test_linea_por_persona():
    assert incidencia_pobreza([90, 90], [100, 80], [1, 3]) == 25.0


def test_fgt_faltantes_y_errores():
    assert incidencia_pobreza([50, np.nan], 100, [1, 9]) == 100
    assert math.isnan(incidencia_pobreza([], 100, []))
    with pytest.raises(ValueError, match="linea"):
        incidencia_pobreza([1], 0, [1])
    with pytest.raises(ValueError, match="alpha"):
        fgt([1], 1, [1], alpha=-1)


# ── Gini ─────────────────────────────────────────────────────────────────────


def test_gini_coincide_con_su_definicion(muestra):
    # Mitad de la diferencia media relativa entre todos los pares de personas.
    y, w = np.array(muestra["ingreso"]), np.array(muestra["fex"])
    media = np.average(y, weights=w)
    pares = np.sum(np.abs(y[:, None] - y) * w[:, None] * w)
    assert gini(y, w) == pytest.approx(pares / (2 * w.sum() ** 2 * media))


def test_gini_invariante_a_escala_orden_y_empates(muestra):
    y, w = np.array(muestra["ingreso"]), np.array(muestra["fex"])
    base = gini(y, w)
    assert gini(y * 1000, w / 12) == pytest.approx(base)
    assert gini(y[::-1], w[::-1]) == pytest.approx(base)
    assert gini(np.r_[y, y], np.r_[w, w] / 2) == pytest.approx(base)


def test_gini_bordes():
    assert gini([5, 5], [1, 7]) == 0
    assert math.isnan(gini([0, 0], [1, 1]))
    with pytest.raises(ValueError, match="negativos"):
        gini([-1, 2], [1, 1])


# ── IPM ──────────────────────────────────────────────────────────────────────


def hogares(*privados):
    """Un hogar por argumento, con el conjunto de indicadores en privación."""
    return {n: [int(n in p) for p in privados] for n in PESOS_IPM}


def test_pesos_oficiales():
    assert len(PESOS_IPM) == 15
    assert sum(PESOS_IPM.values()) == pytest.approx(1)


def test_puntaje_y_umbral():
    # 0,3 no alcanza 5/15; 0,34 sí.
    tres = {"logro_educativo", "analfabetismo", "empleo_formal"}
    datos = hogares(tres, tres | {"pisos"})
    np.testing.assert_allclose(puntaje_privaciones(datos), [0.3, 0.34])
    r = pobreza_multidimensional(datos, [3, 1])
    assert r.incidencia == 25
    assert r.intensidad == pytest.approx(34)
    assert r.incidencia_ajustada == pytest.approx(0.25 * 0.34)
    assert sum(r.contribuciones.values()) == pytest.approx(100)
    assert r.contribuciones["pisos"] == pytest.approx(0.04 / 0.34 * 100)


def test_umbral_exacto_pese_al_redondeo():
    # Un puntaje que queda por debajo del umbral solo por el último bit debe contar.
    pesos = {f"x{i}": 0.1 for i in range(10)}
    datos = {f"x{i}": [int(i < 8)] for i in range(10)}
    umbral = float(np.nextafter(puntaje_privaciones(datos, pesos)[0], 1))
    assert pobreza_multidimensional(datos, [1], pesos=pesos, umbral=umbral).incidencia == 100


def test_ipm_sin_pobres_o_sin_poblacion():
    r = pobreza_multidimensional(hogares(set()), [1])
    assert (r.incidencia, r.incidencia_ajustada) == (0, 0)
    assert math.isnan(r.intensidad)
    assert math.isnan(pobreza_multidimensional(hogares(set()), [0]).incidencia)


def test_ipm_valida_entradas():
    datos = hogares(set())
    with pytest.raises(KeyError, match="pisos"):
        pobreza_multidimensional({k: v for k, v in datos.items() if k != "pisos"}, [1])
    with pytest.raises(ValueError, match="pisos"):
        pobreza_multidimensional(datos | {"pisos": [None]}, [1])
    with pytest.raises(ValueError, match="sumar 1"):
        pobreza_multidimensional({"a": [1]}, [1], pesos={"a": 0.5})
    with pytest.raises(ValueError, match="fex"):
        pobreza_multidimensional(datos, [1, 2])
    with pytest.raises(ValueError, match="umbral"):
        pobreza_multidimensional(datos, [1], umbral=0)
