"""Error estándar, coeficiente de variación e intervalos con diseño complejo.

Una estimación con factor de expansión necesita su medida de precisión. Este módulo
usa el método que describe la metodología de la GEIH (DSO-GEIH-MET-001, V11):
**conglomerado último** para totales (Hansen, Hurwitz y Madow, 1953) y
**linealización de Taylor** para razones, con intervalos de la normal.

El resultado depende de los estratos y conglomerados que se entreguen. Los
microdatos públicos de la GEIH no incluyen los segmentos de muestreo; usar la
vivienda (``DIRECTORIO``) como conglomerado es una aproximación. Sin
``conglomerados``, cada fila se trata como independiente, lo que tiende a subestimar
el error. No se aplica corrección por finitud.

Los resultados coinciden con los del paquete ``survey`` de R (``svytotal``,
``svymean`` y ``svyratio``).
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

from econ_utils_co._validacion import a_float, codificar, misma_forma, pesos_validos

__all__ = [
    "Comparacion",
    "Estimacion",
    "clasificar_cv",
    "comparar",
    "estimar_total",
    "estimar_media",
    "estimar_proporcion",
    "estimar_razon",
]


def clasificar_cv(cv: float) -> str:
    """Calidad de una estimación según su coeficiente de variación (en %).

    La metodología de la GEIH llama *excelente* a un CV menor de 5 %, *buena* entre
    5 % y 10 % y *aceptable* entre 10 % y 15 %. Por encima no define una categoría:
    aquí se devuelve ``"poco confiable"``. Si el CV no está definido,
    ``"indeterminada"``.

    Examples
    --------
    >>> clasificar_cv(3.2)
    'excelente'
    """
    if np.isnan(cv):
        return "indeterminada"
    if cv < 5:
        return "excelente"
    if cv <= 10:
        return "buena"
    if cv <= 15:
        return "aceptable"
    return "poco confiable"


@dataclass(frozen=True)
class Estimacion:
    """Estimación puntual con su precisión.

    Attributes
    ----------
    valor, error_estandar : float
        En la misma unidad de la estimación.
    n : int
        Observaciones (sin expandir) que la sustentan.
    confianza : float
        Nivel del intervalo.
    """

    valor: float
    error_estandar: float
    n: int
    confianza: float = 0.95

    @property
    def cv(self) -> float:
        """Coeficiente de variación, en porcentaje (``nan`` si el valor es 0)."""
        if self.valor == 0:
            return float("nan")
        return abs(self.error_estandar / self.valor) * 100.0

    @property
    def margen_error(self) -> float:
        """Semiamplitud del intervalo de confianza."""
        return NormalDist().inv_cdf(0.5 + self.confianza / 2) * self.error_estandar

    @property
    def intervalo(self) -> tuple[float, float]:
        """Límites inferior y superior del intervalo de confianza."""
        return self.valor - self.margen_error, self.valor + self.margen_error

    @property
    def calidad(self) -> str:
        """Lectura del CV; ver :func:`clasificar_cv`."""
        return clasificar_cv(self.cv)


@dataclass(frozen=True)
class Comparacion:
    """Diferencia entre dos estimaciones, con su prueba de significancia.

    Attributes
    ----------
    base, actual : Estimacion
        Las dos estimaciones; la diferencia es ``actual - base``.
    error_estandar : float
        Error estándar de la diferencia.
    confianza : float
        Nivel del intervalo y de la prueba.
    """

    base: Estimacion
    actual: Estimacion
    error_estandar: float
    confianza: float = 0.95

    @property
    def diferencia(self) -> float:
        """Cambio absoluto: en puntos porcentuales si se comparan tasas."""
        return self.actual.valor - self.base.valor

    @property
    def variacion(self) -> float:
        """Cambio relativo, en porcentaje del valor base (``nan`` si es 0)."""
        if self.base.valor == 0:
            return float("nan")
        return self.diferencia / abs(self.base.valor) * 100.0

    @property
    def margen_error(self) -> float:
        """Semiamplitud del intervalo de confianza de la diferencia."""
        return NormalDist().inv_cdf(0.5 + self.confianza / 2) * self.error_estandar

    @property
    def intervalo(self) -> tuple[float, float]:
        """Límites del intervalo de confianza de la diferencia."""
        return self.diferencia - self.margen_error, self.diferencia + self.margen_error

    @property
    def valor_p(self) -> float:
        """Valor p bilateral de la hipótesis de que no hay diferencia (normal)."""
        if not self.error_estandar > 0:
            return float("nan")
        return 2 * NormalDist().cdf(-abs(self.diferencia) / self.error_estandar)

    @property
    def significativa(self) -> bool:
        """Si la diferencia es distinta de 0 al nivel ``confianza``."""
        return self.valor_p < 1 - self.confianza


def comparar(base: Estimacion, actual: Estimacion, *, confianza: float = 0.95) -> Comparacion:
    """Compara dos estimaciones **independientes**, como las de dos años distintos.

    Para grupos de una misma encuesta (hombres y mujeres del mismo hogar, por ejemplo)
    use :meth:`econ_utils_co.Encuesta.comparar`, que tiene en cuenta su covarianza.

    Examples
    --------
    >>> c = comparar(Estimacion(10.0, 0.3, 5000), Estimacion(9.0, 0.4, 5000))
    >>> c.diferencia, round(c.error_estandar, 2), c.significativa
    (-1.0, 0.5, True)
    """
    validar_confianza(confianza)
    ee = float(np.hypot(base.error_estandar, actual.error_estandar))
    return Comparacion(base, actual, ee, confianza)


def _codigos(x: Any, n: int, nombre: str) -> np.ndarray:
    """Códigos enteros de una variable o de la combinación de una tupla de variables."""
    partes = x if isinstance(x, tuple) else (x,)
    codigos = np.zeros(n, dtype=np.int64)
    for parte in partes:
        c = codificar(parte)
        if c.shape != (n,):
            raise ValueError(f"`{nombre}` debe tener {n} valores, tiene {len(c)}")
        _, codigos = np.unique(codigos * (c.max(initial=0) + 1) + c, return_inverse=True)
    return codigos


class Diseno:
    """Estratos y conglomerados ya codificados, para reutilizarlos en muchas estimaciones."""

    def __init__(self, n: int, estratos: Any, conglomerados: Any, estrato_unico: str) -> None:
        if estrato_unico not in ("ajustar", "omitir", "error"):
            raise ValueError("`estrato_unico` debe ser 'ajustar', 'omitir' o 'error'")
        h = np.zeros(n, dtype=np.int64) if estratos is None else _codigos(estratos, n, "estratos")
        if conglomerados is None:
            c = np.arange(n)
        else:
            # El conglomerado se anida en su estrato: el mismo código en dos estratos son dos.
            c = _codigos(conglomerados, n, "conglomerados")
            c = np.unique(h * (c.max(initial=0) + 1) + c, return_inverse=True)[1]
        self.conglomerado = c
        self.estrato = np.zeros(c.max(initial=-1) + 1, dtype=np.int64)  # el de cada conglomerado
        self.estrato[c] = h
        self.tamano = np.bincount(self.estrato)
        self.ajustar = estrato_unico == "ajustar"
        self.unico = self.tamano[self.estrato] == 1
        if len(self.estrato) > 1 and self.unico.any() and estrato_unico == "error":
            raise ValueError(f"Hay {int(self.unico.sum())} estratos con un solo conglomerado")

    def error_estandar(self, z: np.ndarray) -> float:
        """Error estándar del total de ``z`` (ya expandida) por conglomerado último."""
        if len(self.estrato) < 2:  # con un solo conglomerado no se puede medir la varianza
            return float("nan")
        totales = np.bincount(self.conglomerado, weights=z)
        media = np.bincount(self.estrato, weights=totales) / np.maximum(self.tamano, 1)
        desvio = totales - media[self.estrato]
        n_h = self.tamano[self.estrato]
        factor = np.where(self.unico, 1.0, n_h / np.maximum(n_h - 1, 1))
        if self.ajustar:
            desvio[self.unico] = totales[self.unico]
        return float(np.sqrt(np.sum(factor * desvio**2)))


def linealizar(
    y: np.ndarray, x: np.ndarray | None, w: np.ndarray, dentro: np.ndarray, *, base: bool = False
) -> tuple[float, np.ndarray, int]:
    """Valor, variable linealizada y número de casos de un total o de una razón.

    Sin ``x``, el total de ``y``. Con ``x``, la razón ``y / x``; si ``base`` es cierto,
    el total de ``y`` tomando el de ``x`` como conocido: ``X · (y / x)``.
    """
    dentro = dentro & np.isfinite(y) & (w > 0)
    if x is not None:
        dentro = dentro & np.isfinite(x)
    # Lo que queda fuera del dominio aporta 0, pero sigue en el diseño muestral.
    w = np.where(dentro, w, 0.0)
    y = np.where(dentro, y, 0.0)
    n = int(dentro.sum())
    total = float(np.sum(w * y))
    if x is None:
        return total, w * y, n
    x = np.where(dentro, x, 0.0)
    total_x = float(np.sum(w * x))
    if n == 0 or total_x == 0:
        return float("nan"), np.full(len(w), np.nan), n
    z = w * (y - total / total_x * x)
    return (total, z, n) if base else (total / total_x, z / total_x, n)


def validar_confianza(confianza: float) -> None:
    if not 0 < confianza < 1:
        raise ValueError(f"`confianza` debe estar entre 0 y 1, se recibió {confianza}")


def _estimar(
    y: Any,
    x: Any,
    fex: Any,
    estratos: Any,
    conglomerados: Any,
    dominio: Any,
    escala: float,
    confianza: float,
    estrato_unico: str,
    base: bool = False,
) -> Estimacion:
    """Total de ``y`` (si ``x`` es ``None``), razón ``y / x`` o total con base conocida."""
    validar_confianza(confianza)
    y, w = a_float(y, "y"), a_float(fex, "fex")
    den = None if x is None else a_float(x, "x")
    d = np.ones(y.shape) if dominio is None else a_float(dominio, "dominio")
    misma_forma(y=y, x=y if den is None else den, fex=w, dominio=d)
    if y.ndim != 1:
        raise ValueError("Las entradas deben ser de una dimensión")
    diseno = Diseno(len(y), estratos, conglomerados, estrato_unico)
    valor, z, n = linealizar(y, den, pesos_validos(w), d == 1, base=base)
    return Estimacion(valor * escala, diseno.error_estandar(z) * abs(escala), n, confianza)


def estimar_total(
    y: Any,
    fex: Any,
    *,
    base: Any = None,
    estratos: Any = None,
    conglomerados: Any = None,
    dominio: Any = None,
    confianza: float = 0.95,
    estrato_unico: str = "ajustar",
) -> Estimacion:
    """Total poblacional ``Σ w·y`` con su error estándar.

    Para un promedio mensual con varios meses apilados, entregue ``fex / meses``.

    Parameters
    ----------
    y : array-like
        Variable por persona (o 0/1 para contar personas).
    fex : array-like
        Factor de expansión.
    base : array-like, opcional
        Variable cuyo total se toma como conocido, sin error de muestreo. El factor de
        la GEIH está calibrado a las proyecciones de población, y para los totales el
        DANE publica el error relativo de la tasa sobre la población en edad de
        trabajar: para igualarlo, entregue aquí la indicadora 0/1 de la PET. No cambia
        el total, solo su error; ``y`` debe ser parte de la base.
    estratos, conglomerados : array-like o tupla de array-like, opcional
        Diseño muestral. Una tupla se combina: ``(mes, dpto, area, clase)``.
    dominio : array-like booleano, opcional
        Subpoblación de interés. Use este argumento en lugar de filtrar las filas:
        al filtrar se pierden conglomerados y el error queda mal calculado.
    confianza : float
        Nivel del intervalo.
    estrato_unico : {"ajustar", "omitir", "error"}
        Qué hacer con los estratos de un solo conglomerado: sumar el cuadrado de su
        total sin centrar (conservador, igual que ``lonely.psu = "adjust"`` en R), no
        sumarles varianza, o lanzar un error.

    Examples
    --------
    >>> e = estimar_total([1, 0, 1, 1], [10, 10, 10, 10])
    >>> e.valor, round(e.error_estandar, 6)
    (30.0, 10.0)
    """
    return _estimar(
        y, base, fex, estratos, conglomerados, dominio, 1.0, confianza, estrato_unico,
        base=base is not None,
    )  # fmt: skip


def estimar_media(
    y: Any,
    fex: Any,
    *,
    estratos: Any = None,
    conglomerados: Any = None,
    dominio: Any = None,
    confianza: float = 0.95,
    estrato_unico: str = "ajustar",
) -> Estimacion:
    """Media ponderada con su error estándar. Parámetros: ver :func:`estimar_total`."""
    unos = np.ones(np.shape(y))
    return _estimar(
        y, unos, fex, estratos, conglomerados, dominio, 1.0, confianza, estrato_unico
    )


def estimar_proporcion(
    condicion: Any,
    fex: Any,
    *,
    estratos: Any = None,
    conglomerados: Any = None,
    dominio: Any = None,
    confianza: float = 0.95,
    estrato_unico: str = "ajustar",
) -> Estimacion:
    """Porcentaje que cumple una condición 0/1, con su error estándar (en puntos).

    Parámetros: ver :func:`estimar_total`.

    Examples
    --------
    >>> estimar_proporcion([1, 0, 1, 0], [5, 5, 5, 5]).valor
    50.0
    """
    c = a_float(condicion, "condicion")
    if not np.isin(c[np.isfinite(c)], (0.0, 1.0)).all():
        raise ValueError("`condicion` solo admite 0/1, booleanos o faltantes")
    return _estimar(
        c, np.ones(c.shape), fex, estratos, conglomerados, dominio, 100.0, confianza,
        estrato_unico,
    )  # fmt: skip


def estimar_razon(
    numerador: Any,
    denominador: Any,
    fex: Any,
    *,
    estratos: Any = None,
    conglomerados: Any = None,
    dominio: Any = None,
    escala: float = 1.0,
    confianza: float = 0.95,
    estrato_unico: str = "ajustar",
) -> Estimacion:
    """Razón de dos totales, ``escala × Σ w·y / Σ w·x``, con su error estándar.

    Con ``escala=100`` da las tasas del mercado laboral: la de desempleo es la razón
    entre desocupados y fuerza de trabajo, ambos 0/1 y sin faltantes. Una fila con
    faltante en cualquiera de las dos variables se excluye de la estimación.
    Los demás parámetros están en :func:`estimar_total`.

    Examples
    --------
    >>> desocupado, ft = [1, 0, 0, 0], [1, 1, 0, 0]
    >>> estimar_razon(desocupado, ft, [10, 30, 20, 20], escala=100).valor
    25.0
    """
    return _estimar(
        numerador, denominador, fex, estratos, conglomerados, dominio, escala, confianza,
        estrato_unico,
    )  # fmt: skip
