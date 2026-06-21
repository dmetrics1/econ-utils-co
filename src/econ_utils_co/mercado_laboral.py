"""Indicadores del mercado laboral según la metodología del DANE / OIT.

Las funciones reciben agregados (conteos, idealmente ya expandidos por el
factor de expansión) y devuelven las tasas en porcentaje. Definiciones:

- **PET** — Población en Edad de Trabajar.
- **PEA** — Población Económicamente Activa = Ocupados + Desocupados.
- **TGP** — Tasa Global de Participación = PEA / PET.
- **TO**  — Tasa de Ocupación = Ocupados / PET.
- **TD**  — Tasa de Desempleo = Desocupados / PEA.
"""

from __future__ import annotations

__all__ = [
    "tasa_desempleo",
    "tasa_ocupacion",
    "tasa_global_participacion",
    "td",
    "to",
    "tgp",
]


def _tasa(numerador: float, denominador: float) -> float:
    """Cociente en porcentaje; ``nan`` si el denominador es 0."""
    if denominador == 0:
        return float("nan")
    return numerador / denominador * 100.0


def tasa_desempleo(desocupados: float, pea: float) -> float:
    """Tasa de Desempleo (TD) = Desocupados / PEA × 100.

    Examples
    --------
    >>> tasa_desempleo(desocupados=10, pea=100)
    10.0
    """
    return _tasa(desocupados, pea)


def tasa_ocupacion(ocupados: float, pet: float) -> float:
    """Tasa de Ocupación (TO) = Ocupados / PET × 100."""
    return _tasa(ocupados, pet)


def tasa_global_participacion(pea: float, pet: float) -> float:
    """Tasa Global de Participación (TGP) = PEA / PET × 100."""
    return _tasa(pea, pet)


# Alias cortos de uso frecuente
td = tasa_desempleo
to = tasa_ocupacion
tgp = tasa_global_participacion
