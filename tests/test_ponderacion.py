"""Tests de estadística ponderada."""

import math

import numpy as np
import pytest

from econ_utils_co import cuantil_ponderado, media_ponderada, mediana_ponderada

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
