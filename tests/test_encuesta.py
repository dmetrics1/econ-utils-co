"""Tests de Encuesta. Las referencias de R salen de ``tests/datos/referencia_survey.R``."""

import warnings

import numpy as np
import pytest

from econ_utils_co import (
    CIUDADES_13,
    CIUDADES_23,
    VARIABLES_INFORMALIDAD,
    Encuesta,
    Estimacion,
    comparar,
    estimar_razon,
    estimar_total,
    resumen_mercado_laboral,
)


@pytest.fixture
def como_geih(muestra):
    """La muestra de referencia con nombres de la GEIH."""
    n = len(muestra["fex"])
    ft, ds = np.array(muestra["ft"]), np.array(muestra["ds"])
    return {
        "FEX_C18": muestra["fex"], "DPTO": muestra["estrato"], "CLASE": [1] * n,
        "MES": [1] * n, "DIRECTORIO": muestra["conglomerado"], "P6040": [30] * n,
        "OCI": ft - ds, "FT": ft, "P3271": [2 if m else 1 for m in muestra["mujer"]],
    }  # fmt: skip


@pytest.fixture
def dos_anios():
    """24 meses sintéticos de la GEIH, con más desempleo en 2025."""
    azar = np.random.default_rng(7)
    n = 24 * 400
    anio = np.repeat([2024, 2025], n // 2)
    edad = azar.integers(0, 80, n)
    pet = edad >= 15
    ft = pet & (azar.random(n) < 0.65)
    ds = ft & (azar.random(n) < np.where(anio == 2024, 0.08, 0.16))
    return {
        "PER": anio, "MES": np.tile(np.repeat(np.arange(1, 13), 400), 2),
        "DPTO": azar.choice([5, 11, 47, 81], n), "CLASE": azar.integers(1, 3, n),
        "AREA": azar.choice([5, 11, 47, 81], n), "DIRECTORIO": np.arange(n) // 3,
        "FEX_C18": azar.uniform(100, 900, n), "P6040": edad,
        "OCI": np.where(ft & ~ds, 1, np.nan), "DSI": np.where(ds, 1, np.nan),
        "FT": np.where(ft, 1, np.nan),
    }  # fmt: skip


def test_comparar_grupos_coincide_con_r(como_geih):
    c = Encuesta.geih(como_geih).comparar("td", "P3271", 1, 2)
    assert c.diferencia == pytest.approx(3.56480002, rel=1e-8)
    assert c.error_estandar == pytest.approx(12.59997817, rel=1e-8)
    # Hay covarianza: no es la suma de las dos varianzas.
    assert c.error_estandar != pytest.approx(comparar(c.base, c.actual).error_estandar, rel=1e-3)


def test_total_con_base_conocida_coincide_con_r(muestra):
    diseno = {"estratos": muestra["estrato"], "conglomerados": muestra["conglomerado"]}
    libre = estimar_total(muestra["ds"], muestra["fex"], **diseno)
    con_base = estimar_total(muestra["ds"], muestra["fex"], base=muestra["ft"], **diseno)
    assert con_base.valor == libre.valor
    assert con_base.error_estandar == pytest.approx(1629.055, rel=1e-6)
    total_base = estimar_total(muestra["ft"], muestra["fex"], base=muestra["ft"], **diseno)
    assert total_base.error_estandar == pytest.approx(0, abs=1e-9)


def test_indicadores_coinciden_con_el_resumen(dos_anios):
    enc = Encuesta.geih(dos_anios)
    d = dos_anios
    r = resumen_mercado_laboral(d["OCI"], d["DSI"], d["P6040"], d["FEX_C18"], periodos=24)
    esperado = {
        "poblacion": r.poblacion_total, "pet": r.pet, "ft": r.fuerza_trabajo,
        "ocupados": r.ocupados, "desocupados": r.desocupados,
        "fuera_ft": r.fuera_fuerza_trabajo, "tgp": r.tgp, "to": r.to, "td": r.td,
    }  # fmt: skip
    for nombre, valor in esperado.items():
        assert enc.indicador(nombre).valor == pytest.approx(valor), nombre
    # El error relativo de los ocupados es el de la TO, como en los anexos del DANE.
    assert enc.indicador("ocupados").cv == pytest.approx(enc.indicador("to").cv)


def test_tabla_es_estimacion_por_dominio(dos_anios):
    d = dos_anios
    tabla = Encuesta.geih(d).indicador("td", por="DPTO")
    assert [f["DPTO"] for f in tabla] == [5, 11, 47, 81]
    e = estimar_razon(
        np.nan_to_num(d["DSI"]), np.nan_to_num(d["FT"]), d["FEX_C18"], escala=100,
        estratos=(d["PER"], d["MES"], d["DPTO"], d["CLASE"]), conglomerados=d["DIRECTORIO"],
        dominio=d["DPTO"] == 47,
    )  # fmt: skip
    assert tabla[2]["valor"] == pytest.approx(e.valor)
    assert tabla[2]["error_estandar"] == pytest.approx(e.error_estandar)
    assert tabla[2]["n"] == int(np.nansum(d["FT"][d["DPTO"] == 47]))


def test_totales_por_anio_y_por_mes_son_promedios(dos_anios):
    enc = Encuesta.geih(dos_anios)
    d = dos_anios
    peso = np.where(np.isfinite(d["OCI"]), d["FEX_C18"], 0)
    por_anio = enc.indicador("ocupados", por="PER")
    assert por_anio[1]["valor"] == pytest.approx(peso[d["PER"] == 2025].sum() / 12)
    por_mes = enc.indicador("ocupados", por=["PER", "MES"])
    assert len(por_mes) == 24
    assert por_mes[0]["valor"] == pytest.approx(
        peso[(d["PER"] == 2024) & (d["MES"] == 1)].sum()
    )
    # Los departamentos suman el total nacional.
    por_dpto = enc.indicador("ocupados", por="DPTO").a_dict()["valor"]
    assert sum(por_dpto) == pytest.approx(enc.indicador("ocupados").valor)


def test_categoria_rara_se_promedia_entre_todos_los_meses():
    datos = {"mes": [1, 1, 2, 2], "sector": ["a", "raro", "a", "a"], "w": [10, 4, 10, 10]}
    enc = Encuesta(datos, "w", periodo="mes")
    uno = [1, 1, 1, 1]
    assert enc.total(uno, por="sector").a_dict()["valor"] == [15.0, 2.0]
    # Un filtro de meses completos cambia el divisor sin avisar.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert enc.total(uno, donde=[1, 1, 0, 0]).valor == 14.0
    with pytest.warns(UserWarning, match="1 de 2 periodos"):
        assert enc.total(uno, donde=[0, 1, 0, 0]).valor == 4.0


def test_comparar_anios(dos_anios):
    enc = Encuesta.geih(dos_anios)
    c = enc.comparar("td", "PER", "2024", 2025)  # el tipo del valor no importa
    assert c.significativa and c.diferencia > 0 and c.valor_p < 0.001
    assert c.intervalo[0] > 0
    # Años en estratos distintos: la diferencia es la de dos muestras independientes.
    assert c.error_estandar == pytest.approx(comparar(c.base, c.actual).error_estandar)
    oc = enc.comparar("ocupados", "PER", 2024, 2025)
    assert oc.actual.valor == pytest.approx(enc.indicador("ocupados", por="PER")[1]["valor"])
    tabla = enc.comparar("td", "PER", 2024, 2025, por="DPTO")
    assert len(tabla) == 4
    assert tabla[0]["diferencia"] == pytest.approx(tabla[0]["actual"] - tabla[0]["base"])
    assert "sí" in str(tabla)
    with pytest.raises(ValueError, match="2030"):
        enc.comparar("td", "PER", 2024, 2030)


def test_comparacion_casos_limite():
    c = comparar(Estimacion(0.0, 0.0, 1), Estimacion(0.0, 0.0, 1))
    assert np.isnan(c.valor_p) and np.isnan(c.variacion) and not c.significativa
    assert comparar(Estimacion(8.0, 1, 9), Estimacion(10.0, 1, 9)).variacion == 25.0
    casi = Estimacion(10.0, 1.0, 9), Estimacion(12.5, 1.0, 9)  # z = 1,77
    assert not comparar(*casi).significativa
    assert comparar(*casi, confianza=0.90).significativa


def test_usa_ft_si_falta_dsi_en_un_mes(dos_anios):
    completo = Encuesta.geih(dos_anios).indicador("td").valor
    dos_anios["DSI"] = np.where(dos_anios["MES"] == 3, np.nan, dos_anios["DSI"])
    assert Encuesta.geih(dos_anios).indicador("td").valor == completo
    del dos_anios["FT"]
    with pytest.warns(UserWarning, match="sin ningún desocupado"):
        Encuesta.geih(dos_anios)


def test_dominios_de_ciudades(dos_anios):
    enc = Encuesta.geih(dos_anios)
    assert (len(CIUDADES_13), len(CIUDADES_23)) == (13, 23)
    area, w = dos_anios["AREA"], dos_anios["FEX_C18"]
    trece = enc.indicador("poblacion", donde="13 ciudades").valor
    assert trece == pytest.approx(w[np.isin(area, [5, 11])].sum() / 24)
    # Arauca (81) tiene AREA, pero no está en las 23 ciudades.
    veintitres = enc.indicador("poblacion", donde="23 ciudades").valor
    assert veintitres == pytest.approx(w[area != 81].sum() / 24)
    urbano = enc.indicador("poblacion", donde="cabeceras").valor
    rural = enc.indicador("poblacion", donde="rural").valor
    assert urbano + rural == pytest.approx(enc.indicador("poblacion").valor)
    with pytest.raises(ValueError, match="Dominio desconocido"):
        enc.indicador("td", donde="costa")


def test_informalidad(como_geih):
    n = len(como_geih["OCI"])
    datos = {c: [None] * n for c in VARIABLES_INFORMALIDAD} | como_geih
    datos["PER"] = [2025] * n
    datos["P6430"] = [2 if i % 2 else 6 for i in range(n)]  # gobierno o familiar sin pago
    enc = Encuesta.geih(datos)
    oc, w = datos["OCI"] == 1, np.array(datos["FEX_C18"])
    par = np.arange(n) % 2 == 0
    esperado = w[oc & par].sum() / w[oc].sum() * 100
    tasa = enc.indicador("informalidad")
    assert tasa.valor == pytest.approx(esperado)
    assert tasa.n == oc.sum()
    assert enc.indicador("informales").valor == pytest.approx(w[oc & par].sum())


def test_media_proporcion_razon_y_grupos():
    datos = {
        "g": ["b", "a", None, "a"], "h": [1, 1, 1, 2], "y": [1.0, 2.0, 3.0, None],
        "w": [1, 1, 1, 1],
    }  # fmt: skip
    enc = Encuesta(datos, "w")
    assert enc.media("y").valor == 2.0
    assert enc.proporcion([1, 0, 0, 0]).valor == 25.0
    assert enc.razon("y", "h").valor == 2.0
    tabla = enc.media("y", por=["g", "h"])  # sin el grupo faltante; ("a", 2) sin datos
    assert [(f["g"], f["h"], f["n"]) for f in tabla] == [("a", 1, 1), ("a", 2, 0), ("b", 1, 1)]
    assert len(tabla[:2]) == 2
    assert str(tabla).splitlines()[0].split()[:3] == ["g", "h", "valor"]
    with pytest.raises(ValueError, match="0/1"):
        enc.proporcion("y")


def test_tabla_a_dataframe():
    enc = Encuesta({"g": [1, 2], "w": [3, 4]}, "w")
    tabla = enc.total([1, 1], por="g")
    pd = pytest.importorskip("pandas")
    assert isinstance(tabla.a_pandas(), pd.DataFrame)
    pl = pytest.importorskip("polars")
    assert tabla.a_polars().shape == (2, 8)
    assert Encuesta(pl.DataFrame({"w": [3, 4]}), "w").total([1, 1]).valor == 7


def test_errores_claros(como_geih):
    enc = Encuesta({"w": [1, 2]}, "w")
    with pytest.raises(ValueError, match="Encuesta.geih"):
        enc.indicador("td")
    with pytest.raises(KeyError, match="ingreso"):
        enc.media("ingreso")
    with pytest.raises(ValueError, match="misma forma"):
        enc.media([1, 2, 3])
    with pytest.raises(ValueError, match="sin periodo"):
        Encuesta({"w": [1, 2], "mes": [1, None]}, "w", periodo="mes")
    with pytest.raises(KeyError, match="P6040 o PET"):
        Encuesta.geih({c: v for c, v in como_geih.items() if c != "P6040"})
    sin_ft = {c: v for c, v in como_geih.items() if c != "FT"} | {"DSI": como_geih["OCI"]}
    with pytest.raises(ValueError, match="a la vez"):
        Encuesta.geih(sin_ft)
    geih = Encuesta.geih(como_geih)
    assert "td" in geih.indicadores and "1 periodos" in repr(geih)
