"""Tests de estadística ponderada."""

import math

import numpy as np
import pytest

from econ_utils_co import (
    cuantil_ponderado,
    desviacion_ponderada,
    media_ponderada,
    mediana_ponderada,
    proporcion_ponderada,
    total_ponderado,
    varianza_ponderada,
)

# ── Mediana ponderada (portados del proyecto original, validados a mano) ──────


def test_mediana_ponderada_pesos_iguales():
    v = np.array([1, 2, 3, 4, 5], dtype=float)
    w = np.array([1, 1, 1, 1, 1], dtype=float)
    assert mediana_ponderada(v, w) == 3.0


def test_mediana_ponderada_peso_concentrado():
    # El peso enorme en el valor 10 arrastra la mediana hacia él.
    v = np.array([1, 10], dtype=float)
    w = np.array([1, 1000], dtype=float)
    assert mediana_ponderada(v, w) == 10.0


def test_mediana_ponderada_todos_nan():
    v = np.array([np.nan, np.nan], dtype=float)
    w = np.array([1, 1], dtype=float)
    assert math.isnan(mediana_ponderada(v, w))


def test_mediana_acepta_listas():
    assert mediana_ponderada([1, 2, 3, 4, 5], [1, 1, 1, 1, 1]) == 3.0


# ── Media ponderada ───────────────────────────────────────────────────────────


def test_media_ponderada():
    # (10*1 + 20*3) / (1+3) = 70/4 = 17.5
    assert media_ponderada([10, 20], [1, 3]) == 17.5


def test_media_ponderada_ignora_pesos_cero_y_nan():
    assert media_ponderada([10, 20, 999], [1, 3, 0]) == 17.5
    assert media_ponderada([10, 20, np.nan], [1, 3, 5]) == 17.5


def test_media_ponderada_vacia_es_nan():
    assert math.isnan(media_ponderada([], []))


# ── Cuantil ponderado ─────────────────────────────────────────────────────────


def test_cuantil_extremos():
    v = [1, 2, 3, 4, 5]
    w = [1, 1, 1, 1, 1]
    assert cuantil_ponderado(v, w, 0.0) == 1.0
    assert cuantil_ponderado(v, w, 1.0) == 5.0


def test_cuantil_05_es_mediana():
    v = [3, 1, 4, 1, 5, 9, 2]
    w = [1, 1, 1, 1, 1, 1, 1]
    assert cuantil_ponderado(v, w, 0.5) == mediana_ponderada(v, w)


def test_cuantil_q_invalido():
    with pytest.raises(ValueError):
        cuantil_ponderado([1, 2], [1, 1], 1.5)


def test_formas_distintas_error():
    with pytest.raises(ValueError):
        mediana_ponderada([1, 2, 3], [1, 1])


@pytest.mark.parametrize("n", range(2, 40))
def test_cuantil_exacto_con_pesos_decimales(n):
    # Regresión: el redondeo de la suma acumulada hacía saltar al valor siguiente.
    for k in range(1, n + 1):
        assert cuantil_ponderado(range(1, n + 1), [0.1] * n, k / n) == k


def test_cuantil_coincide_con_svyquantile(muestra):
    # R: svyquantile(..., qrule = "math")
    obtenido = [cuantil_ponderado(muestra["ingreso"], muestra["fex"], q) for q in (0.1, 0.5, 0.9)]
    assert obtenido == [142279.13, 390843.72, 1039261.94]


# ── Totales, proporciones y dispersión ───────────────────────────────────────


def test_total_y_periodos():
    assert total_ponderado([1, 0, 1], [100, 200, 300]) == 400.0
    assert total_ponderado([1, 0, 1], [100, 200, 300], periodos=4) == 100.0
    with pytest.raises(ValueError):
        total_ponderado([1], [1], periodos=0)


def test_proporcion():
    assert proporcion_ponderada([1, 0, np.nan], [1, 3, 50]) == 25.0
    with pytest.raises(ValueError):
        proporcion_ponderada([1, 2], [1, 1])


def test_varianza_equivale_a_repetir_observaciones():
    v, w = [3.0, 7.0, 20.0], [2, 5, 1]
    repetida = np.repeat(v, w)
    assert varianza_ponderada(v, w) == pytest.approx(repetida.var())
    assert desviacion_ponderada(v, w) == pytest.approx(repetida.std())
    assert math.isnan(varianza_ponderada([], []))


# ── Entradas ─────────────────────────────────────────────────────────────────


def test_texto_y_faltantes_del_dane():
    assert media_ponderada(["10", " 20 ", ".", "", None], [1, 3, 9, 9, 9]) == 17.5


def test_texto_no_numerico_da_error_claro():
    with pytest.raises(ValueError, match="values.*'abc'"):
        media_ponderada(["abc"], [1])


def test_pandas_con_enteros_anulables():
    pd = pytest.importorskip("pandas")
    v = pd.Series([10, 20, None], dtype="Int64")
    assert media_ponderada(v, pd.Series([1, 3, 5])) == 17.5
