"""Tests de precisión contra el paquete ``survey`` de R.

Los valores de referencia salen de ``tests/datos/referencia_survey.R``.
"""

import math

import numpy as np
import pytest

from econ_utils_co import (
    Estimacion,
    clasificar_cv,
    estimar_media,
    estimar_proporcion,
    estimar_razon,
    estimar_total,
)

REFERENCIA = {
    "ajustar": {
        "total ds": (7286.5964, 1569.3669820138),
        "media ingreso": (506786.9233169698, 48395.7473841602),
        "td": (0.1928031517, 0.0431047529),
        "td mujeres": (0.2110147811, 0.0768240825),
        "total ingreso mujeres": (16578777416.3017368317, 3273767144.3418397903),
        "media ingreso mujeres": (589685.3040112640, 94759.0383031879),
    },
    "omitir": {
        "total ds": (7286.5964, 1569.3669820138),
        "media ingreso": (506786.9233169698, 46286.7378283621),
        "td": (0.1928031517, 0.0428085309),
        "td mujeres": (0.2110147811, 0.0767868673),
        "total ingreso mujeres": (16578777416.3017368317, 2808276998.2785143852),
        "media ingreso mujeres": (589685.3040112640, 90419.7807838669),
    },
}


@pytest.mark.parametrize("estrato_unico", REFERENCIA)
def test_coincide_con_survey_de_r(muestra, estrato_unico):
    m = muestra
    diseno = {
        "estratos": m["estrato"],
        "conglomerados": m["conglomerado"],
        "estrato_unico": estrato_unico,
    }
    mujeres = {**diseno, "dominio": m["mujer"]}
    obtenido = {
        "total ds": estimar_total(m["ds"], m["fex"], **diseno),
        "media ingreso": estimar_media(m["ingreso"], m["fex"], **diseno),
        "td": estimar_razon(m["ds"], m["ft"], m["fex"], **diseno),
        "td mujeres": estimar_razon(m["ds"], m["ft"], m["fex"], **mujeres),
        "total ingreso mujeres": estimar_total(m["ingreso"], m["fex"], **mujeres),
        "media ingreso mujeres": estimar_media(m["ingreso"], m["fex"], **mujeres),
    }
    for nombre, (valor, error) in REFERENCIA[estrato_unico].items():
        assert obtenido[nombre].valor == pytest.approx(valor, rel=1e-8), nombre
        assert obtenido[nombre].error_estandar == pytest.approx(error, rel=1e-8), nombre


def test_sin_diseno_coincide_con_survey_de_r(muestra):
    e = estimar_media(muestra["ingreso"], muestra["fex"])
    assert e.error_estandar == pytest.approx(49442.4333204556, rel=1e-8)


def test_estratos_combinados_y_faltantes():
    # Una tupla equivale a la combinación; los faltantes forman su propio estrato.
    mes, area = [1, 1, 1, 1, 2, 2], [5, 5, None, None, 5, 5]
    y, fex = [1, 0, 1, 1, 0, 1], [1, 2, 3, 4, 5, 6]
    combinado = estimar_media(y, fex, estratos=(mes, area))
    directo = estimar_media(y, fex, estratos=["a", "a", "b", "b", "c", "c"])
    assert combinado == directo


def test_proporcion_en_porcentaje(muestra):
    p = estimar_proporcion(muestra["ds"], muestra["fex"], dominio=muestra["ft"])
    r = estimar_razon(muestra["ds"], muestra["ft"], muestra["fex"], escala=100)
    assert p.valor == pytest.approx(r.valor)
    assert p.error_estandar == pytest.approx(r.error_estandar)
    with pytest.raises(ValueError, match="condicion"):
        estimar_proporcion([1, 2], [1, 1])


def test_estrato_unico():
    args = {"y": [1, 2, 3], "fex": [1, 1, 1], "estratos": [1, 1, 2]}
    with pytest.raises(ValueError, match="un solo conglomerado"):
        estimar_total(**args, estrato_unico="error")
    with pytest.raises(ValueError, match="estrato_unico"):
        estimar_total(**args, estrato_unico="otro")


def test_sin_informacion_suficiente():
    assert math.isnan(estimar_media([1, 2], [1, 1], conglomerados=[1, 1]).error_estandar)
    vacia = estimar_media([1, 2], [1, 1], dominio=[0, 0])
    assert vacia.n == 0
    assert math.isnan(vacia.valor)


def test_validaciones():
    with pytest.raises(ValueError, match="confianza"):
        estimar_total([1], [1], confianza=95)
    with pytest.raises(ValueError, match="estratos"):
        estimar_total([1, 2], [1, 1], estratos=[1])
    with pytest.raises(ValueError, match="misma forma"):
        estimar_total([1, 2], [1])


def test_propiedades_de_la_estimacion():
    e = Estimacion(valor=10.0, error_estandar=0.4, n=500)
    assert e.cv == pytest.approx(4)
    assert e.calidad == "excelente"
    assert e.margen_error == pytest.approx(1.959964 * 0.4)
    assert e.intervalo == pytest.approx((10 - e.margen_error, 10 + e.margen_error))
    assert math.isnan(Estimacion(0.0, 1.0, 5).cv)


@pytest.mark.parametrize(
    ("cv", "calidad"),
    [(4.9, "excelente"), (5, "buena"), (10, "buena"), (15, "aceptable"),
     (15.1, "poco confiable"), (np.nan, "indeterminada")],
)  # fmt: skip
def test_clasificar_cv(cv, calidad):
    assert clasificar_cv(cv) == calidad
