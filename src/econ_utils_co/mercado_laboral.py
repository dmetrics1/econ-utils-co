"""Indicadores del mercado laboral según la metodología del DANE / OIT.

Las tasas reciben agregados (conteos ya expandidos por el factor de expansión) y
devuelven porcentajes. Admiten escalares, arrays y columnas de pandas, de modo que
sirven igual para un total nacional que para una tabla por departamento.
:func:`resumen_mercado_laboral` las calcula directamente desde los microdatos.

Siglas, como en la metodología general de la GEIH (DSO-GEIH-MET-001, V11):

- **PT**: población total. **PET**: población en edad de trabajar (15 años y más).
- **FT**: fuerza de trabajo = ocupados + desocupados. Es la antigua **PEA**.
- **FTP**: fuerza de trabajo potencial.
- **SIH**: subocupados por insuficiencia de horas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from econ_utils_co._validacion import a_float, misma_forma, pesos_validos

__all__ = [
    "tasa_desempleo",
    "tasa_ocupacion",
    "tasa_global_participacion",
    "tasa_bruta_participacion",
    "porcentaje_pet",
    "tasa_subocupacion",
    "tasa_informalidad",
    "tasa_combinada_subocupacion_desempleo",
    "tasa_combinada_desempleo_ftp",
    "medida_compuesta_subutilizacion",
    "td",
    "to",
    "tgp",
    "ResumenLaboral",
    "resumen_mercado_laboral",
]


def _es_pandas(x: Any) -> bool:
    return hasattr(x, "where") and hasattr(x, "index") and hasattr(x, "iloc")


def _tasa(numerador: Any, denominador: Any) -> Any:
    """Cociente en porcentaje; ``nan`` donde el denominador es 0."""
    # Las columnas de pandas se dejan como están: así se alinean por índice.
    num = numerador if _es_pandas(numerador) else a_float(numerador, "numerador")
    if _es_pandas(denominador):
        den = denominador.where(denominador != 0)
    else:
        den = a_float(denominador, "denominador")
        den = np.where(den == 0, np.nan, den)
    tasa = num / den * 100.0
    return float(tasa) if np.ndim(tasa) == 0 else tasa


def tasa_desempleo(desocupados: Any, pea: Any) -> Any:
    """Tasa de Desempleo (TD) = Desocupados / PEA × 100.

    ``pea`` es la fuerza de trabajo (FT) en la terminología vigente del DANE.

    Examples
    --------
    >>> tasa_desempleo(desocupados=10, pea=100)
    10.0
    """
    return _tasa(desocupados, pea)


def tasa_ocupacion(ocupados: Any, pet: Any) -> Any:
    """Tasa de Ocupación (TO) = Ocupados / PET × 100."""
    return _tasa(ocupados, pet)


def tasa_global_participacion(pea: Any, pet: Any) -> Any:
    """Tasa Global de Participación (TGP) = PEA / PET × 100."""
    return _tasa(pea, pet)


def tasa_bruta_participacion(ft: Any, pt: Any) -> Any:
    """Tasa Bruta de Participación (TBP) = FT / PT × 100."""
    return _tasa(ft, pt)


def porcentaje_pet(pet: Any, pt: Any) -> Any:
    """Porcentaje de población en edad de trabajar (% PET) = PET / PT × 100."""
    return _tasa(pet, pt)


def tasa_subocupacion(subocupados: Any, ft: Any) -> Any:
    """Tasa de Subocupación (TS) = Subocupados / FT × 100.

    Con los subocupados por insuficiencia de horas, por competencias o por
    ingresos se obtienen, en ese orden, la TSIH, la TSC y la TSI.
    """
    return _tasa(subocupados, ft)


def tasa_informalidad(informales: Any, ocupados: Any) -> Any:
    """Proporción de ocupados informales = Informales / Ocupados × 100.

    Para clasificar a cada ocupado, ver :mod:`econ_utils_co.informalidad`.

    Examples
    --------
    Colombia, promedio de 2025 (miles de personas):

    >>> round(tasa_informalidad(informales=13276.4, ocupados=23827.4), 1)
    55.7
    """
    return _tasa(informales, ocupados)


def tasa_combinada_subocupacion_desempleo(sih: Any, desocupados: Any, ft: Any) -> Any:
    """TCSIHD = (SIH + Desocupados) / FT × 100.

    Examples
    --------
    >>> tasa_combinada_subocupacion_desempleo(sih=5, desocupados=10, ft=100)
    15.0
    """
    return _tasa(np.add(sih, desocupados), ft)


def tasa_combinada_desempleo_ftp(desocupados: Any, ftp: Any, ft: Any) -> Any:
    """TCDFTP = (Desocupados + FTP) / (FT + FTP) × 100.

    Examples
    --------
    >>> tasa_combinada_desempleo_ftp(desocupados=15, ftp=25, ft=100)
    32.0
    """
    return _tasa(np.add(desocupados, ftp), np.add(ft, ftp))


def medida_compuesta_subutilizacion(sih: Any, desocupados: Any, ftp: Any, ft: Any) -> Any:
    """MCSFT = (SIH + Desocupados + FTP) / (FT + FTP) × 100.

    Examples
    --------
    >>> medida_compuesta_subutilizacion(sih=5, desocupados=10, ftp=25, ft=100)
    32.0
    """
    return _tasa(np.add(np.add(sih, desocupados), ftp), np.add(ft, ftp))


# Alias cortos de uso frecuente
td = tasa_desempleo
to = tasa_ocupacion
tgp = tasa_global_participacion


@dataclass(frozen=True)
class ResumenLaboral:
    """Poblaciones expandidas (personas) y tasas (%) de un dominio."""

    poblacion_total: float
    pet: float
    fuerza_trabajo: float
    ocupados: float
    desocupados: float
    fuera_fuerza_trabajo: float
    tgp: float
    to: float
    td: float


def resumen_mercado_laboral(
    ocupado: Any,
    desocupado: Any,
    edad: Any,
    fex: Any,
    *,
    periodos: int = 1,
    edad_minima: int = 15,
) -> ResumenLaboral:
    """Calcula poblaciones y tasas a partir de los microdatos, una fila por persona.

    Parameters
    ----------
    ocupado, desocupado : array-like
        Indicadoras 0/1. En la GEIH son ``OCI`` y ``DSI``; los faltantes cuentan
        como 0, porque el DANE deja vacías esas columnas para quien no aplica.
    edad : array-like
        Edad en años cumplidos (``P6040``).
    fex : array-like
        Factor de expansión (``FEX_C18``).
    periodos : int
        Meses apilados en los datos (12 para un año). Solo afecta a las
        poblaciones; en las tasas se cancela.
    edad_minima : int
        Edad desde la que se cuenta la PET: 15 años en el marco 2018.

    Examples
    --------
    >>> r = resumen_mercado_laboral(
    ...     ocupado=[1, None, None, None], desocupado=[None, 1, None, None],
    ...     edad=[30, 40, 70, 8], fex=[900, 100, 1000, 500],
    ... )
    >>> r.td, r.to, r.tgp, r.pet
    (10.0, 45.0, 50.0, 2000.0)
    """
    if not periodos > 0:
        raise ValueError(f"`periodos` debe ser mayor que 0, se recibió {periodos}")
    oc = a_float(ocupado, "ocupado")
    ds = a_float(desocupado, "desocupado")
    e = a_float(edad, "edad")
    w = a_float(fex, "fex")
    misma_forma(ocupado=oc, desocupado=ds, edad=e, fex=w)
    w = pesos_validos(w) / periodos
    en_pet = e >= edad_minima
    es_oc, es_ds = (oc == 1) & en_pet, (ds == 1) & en_pet
    if (es_oc & es_ds).any():
        raise ValueError("Hay personas marcadas como ocupadas y desocupadas a la vez")
    pt, pet = float(w.sum()), float(w[en_pet].sum())
    n_oc, n_ds = float(w[es_oc].sum()), float(w[es_ds].sum())
    ft = n_oc + n_ds
    return ResumenLaboral(
        poblacion_total=pt,
        pet=pet,
        fuerza_trabajo=ft,
        ocupados=n_oc,
        desocupados=n_ds,
        fuera_fuerza_trabajo=pet - ft,
        tgp=tgp(ft, pet),
        to=to(n_oc, pet),
        td=td(n_ds, ft),
    )
