"""Una encuesta con su diseño muestral, para pedirle indicadores por grupo.

:class:`Encuesta` guarda los datos, el factor de expansión, los estratos y los
conglomerados. Cada estimación sale con su error estándar, y las tablas por grupo
tratan cada grupo como un dominio, sin filtrar filas.

:meth:`Encuesta.geih` trae ese diseño y los indicadores oficiales ya configurados para
los microdatos de la GEIH (marco 2018).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import numpy as np

from econ_utils_co._validacion import a_float, misma_forma, pesos_validos
from econ_utils_co.informalidad import clasificar_formalidad
from econ_utils_co.precision import (
    Comparacion,
    Diseno,
    Estimacion,
    linealizar,
    validar_confianza,
)

__all__ = ["CIUDADES_13", "CIUDADES_23", "Encuesta", "Tabla"]

#: Las 13 ciudades y áreas metropolitanas del DANE: código de ``AREA`` y nombre.
CIUDADES_13: dict[int, str] = {
    5: "Medellín A.M.", 8: "Barranquilla A.M.", 11: "Bogotá D.C.", 13: "Cartagena",
    17: "Manizales A.M.", 23: "Montería", 50: "Villavicencio", 52: "Pasto",
    54: "Cúcuta A.M.", 66: "Pereira A.M.", 68: "Bucaramanga A.M.", 73: "Ibagué",
    76: "Cali A.M.",
}  # fmt: skip

#: Las 23 ciudades. ``AREA`` trae 32: las otras nueve son capitales que el DANE no
#: incluye en este total.
CIUDADES_23: dict[int, str] = CIUDADES_13 | {
    15: "Tunja", 18: "Florencia", 19: "Popayán", 20: "Valledupar", 27: "Quibdó",
    41: "Neiva", 44: "Riohacha", 47: "Santa Marta", 63: "Armenia", 70: "Sincelejo",
}  # fmt: skip


class Tabla(Sequence[dict[str, Any]]):
    """Resultado por grupo: una secuencia de filas (``dict``) que se imprime como tabla.

    Se convierte con ``a_pandas()``, ``a_polars()`` o ``a_dict()``.
    """

    def __init__(self, filas: Sequence[dict[str, Any]], columnas: Sequence[str]) -> None:
        self._filas = list(filas)
        self.columnas = tuple(columnas)

    def __len__(self) -> int:
        return len(self._filas)

    def __getitem__(self, i: Any) -> Any:
        return Tabla(self._filas[i], self.columnas) if isinstance(i, slice) else self._filas[i]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._filas)

    def a_dict(self) -> dict[str, list[Any]]:
        """Un diccionario de columnas, que acepta cualquier librería de tablas."""
        return {c: [f[c] for f in self._filas] for c in self.columnas}

    def a_pandas(self) -> Any:
        """``DataFrame`` de pandas (debe estar instalado)."""
        return import_module("pandas").DataFrame(self.a_dict())

    def a_polars(self) -> Any:
        """``DataFrame`` de Polars (debe estar instalado)."""
        return import_module("polars").DataFrame(self.a_dict())

    def __repr__(self) -> str:
        celdas = [list(self.columnas)] + [
            [_formato(f[c]) for c in self.columnas] for f in self._filas
        ]
        anchos = [max(map(len, col)) for col in zip(*celdas, strict=True)]
        return "\n".join(
            "  ".join(t.rjust(a) for t, a in zip(fila, anchos, strict=True)) for fila in celdas
        )


def _formato(v: Any) -> str:
    if isinstance(v, bool):
        return "sí" if v else "no"
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.2f}"
    return str(v)


@dataclass(frozen=True)
class _Indicador:
    numerador: str
    denominador: str | None
    es_tasa: bool


# Los totales llevan como denominador la base que el DANE toma como conocida.
_INDICADORES_GEIH = {
    "poblacion": _Indicador("pt", "pt", False),
    "pet": _Indicador("pet", "pet", False),
    "ft": _Indicador("ft", "pet", False),
    "ocupados": _Indicador("oc", "pet", False),
    "desocupados": _Indicador("ds", "pet", False),
    "fuera_ft": _Indicador("fft", "pet", False),
    "informales": _Indicador("informal", "oc", False),
    "tgp": _Indicador("ft", "pet", True),
    "to": _Indicador("oc", "pet", True),
    "td": _Indicador("ds", "ft", True),
    "informalidad": _Indicador("informal", "oc", True),
}


def _nombres(datos: Any) -> set[str]:
    return set(datos.columns if hasattr(datos, "columns") else datos)


class Encuesta:
    """Microdatos con su factor de expansión y su diseño muestral.

    Parameters
    ----------
    datos : DataFrame de pandas o Polars, o dict de columnas
        Una fila por persona (u hogar).
    fex : str
        Columna del factor de expansión.
    estratos, conglomerados : str o lista de str, opcional
        Columnas del diseño. Una lista se combina. Los conglomerados se anidan en los
        estratos; si hay varios meses apilados, incluya el mes en los estratos.
    periodo : str o lista de str, opcional
        Columnas que identifican cada levantamiento apilado (por ejemplo ``["PER",
        "MES"]``). Los **totales** se dividen por el número de periodos que cubre cada
        grupo, para que sean un promedio y no una suma.
    estrato_unico : {"ajustar", "omitir", "error"}
        Ver :func:`econ_utils_co.estimar_total`.

    Notes
    -----
    En los métodos, ``y`` es el nombre de una columna o un array; ``por``, una o varias
    columnas para agrupar (las filas sin dato en ellas no entran en la tabla); y
    ``donde``, un array booleano que delimita la población. Sin ``por`` devuelven una
    :class:`Estimacion`; con ``por``, una :class:`Tabla`.

    Examples
    --------
    >>> enc = Encuesta(
    ...     {"sexo": ["H", "H", "M", "M"], "ingreso": [10, 20, 10, 40], "w": [1, 1, 1, 1]},
    ...     fex="w",
    ... )
    >>> enc.media("ingreso").valor
    20.0
    >>> enc.media("ingreso", por="sexo").a_dict()["valor"]
    [15.0, 25.0]
    """

    def __init__(
        self,
        datos: Any,
        fex: str,
        *,
        estratos: str | Sequence[str] | None = None,
        conglomerados: str | Sequence[str] | None = None,
        periodo: str | Sequence[str] | None = None,
        estrato_unico: str = "ajustar",
    ) -> None:
        self.datos = datos
        self._cache: dict[str, tuple[list[Any], np.ndarray]] = {}
        self._w = pesos_validos(a_float(self._columna(fex), fex))
        if self._w.ndim != 1:
            raise ValueError("El factor de expansión debe ser de una dimensión")
        self._diseno = Diseno(
            len(self._w), self._varias(estratos), self._varias(conglomerados), estrato_unico
        )
        self._periodo = np.zeros(len(self._w), dtype=np.int64)
        if periodo is not None:
            self._periodo = self._grupos(self._lista(periodo))[1]
            if (self._periodo < 0).any():
                raise ValueError("Hay filas sin periodo")
        self._indicadores: Mapping[str, _Indicador] = {}
        self._variables: dict[str, np.ndarray] = {}
        self._perezosas: dict[str, Callable[[], np.ndarray]] = {}
        self._dominios: dict[str, Callable[[], np.ndarray]] = {}

    @classmethod
    def geih(cls, datos: Any) -> Encuesta:
        """Encuesta con el diseño y los indicadores de la GEIH, marco 2018.

        Necesita ``FEX_C18``, ``MES``, ``DPTO``, ``CLASE``, ``DIRECTORIO``, ``OCI``,
        ``FT`` o ``DSI``, y ``P6040`` o ``PET``. Si está ``PER`` (el año), se usa para
        separar años apilados. La informalidad necesita además las columnas de
        :data:`econ_utils_co.VARIABLES_INFORMALIDAD`, y los dominios de ciudades,
        ``AREA``.

        Los microdatos públicos no traen los segmentos de muestreo: se usan
        ``DPTO × CLASE`` por mes como estratos y la vivienda como conglomerado. Es una
        aproximación al error estándar que publica el DANE.

        Los indicadores son ``poblacion``, ``pet``, ``ft``, ``ocupados``,
        ``desocupados``, ``fuera_ft``, ``informales`` (personas, promedio mensual),
        ``tgp``, ``to``, ``td`` e ``informalidad`` (%). ``donde`` acepta también
        ``"13 ciudades"``, ``"23 ciudades"``, ``"cabeceras"`` y ``"rural"``.
        """
        nombres = _nombres(datos)
        faltan = {"FEX_C18", "MES", "DPTO", "CLASE", "DIRECTORIO", "OCI"} - nombres
        faltan |= {"FT o DSI"} if not nombres & {"FT", "DSI"} else set()
        faltan |= {"P6040 o PET"} if not nombres & {"P6040", "PET"} else set()
        if faltan:
            raise KeyError(f"Faltan columnas de la GEIH: {', '.join(sorted(faltan))}")
        periodo = ["PER", "MES"] if "PER" in nombres else ["MES"]
        enc = cls(
            datos, "FEX_C18", estratos=[*periodo, "DPTO", "CLASE"],
            conglomerados="DIRECTORIO", periodo=periodo,
        )  # fmt: skip

        def uno(columna: str) -> np.ndarray:
            return np.asarray(a_float(datos[columna], columna) == 1)

        pet = a_float(datos["P6040"], "P6040") >= 15 if "P6040" in nombres else uno("PET")
        oc = uno("OCI") & pet
        # FT va primero: hay bases a las que les falta DSI en algún mes.
        ds = (uno("FT") & ~oc if "FT" in nombres else uno("DSI")) & pet
        if (oc & ds).any():
            raise ValueError("Hay personas marcadas como ocupadas y desocupadas a la vez")
        if (np.bincount(enc._periodo, weights=ds) == 0).any():
            warnings.warn("Hay meses sin ningún desocupado: revise FT o DSI", stacklevel=2)
        enc._indicadores = _INDICADORES_GEIH
        enc._variables = {
            "pt": np.ones(len(pet)), "pet": pet * 1.0, "oc": oc * 1.0, "ds": ds * 1.0,
            "ft": (oc | ds) * 1.0, "fft": (pet & ~oc & ~ds) * 1.0,
        }  # fmt: skip
        # Un ocupado sin clasificar queda como faltante, no como formal.
        enc._perezosas = {
            "informal": lambda: np.where(oc, 1.0 - clasificar_formalidad(datos), 0.0)
        }
        enc._dominios = {
            "13 ciudades": lambda: np.isin(a_float(datos["AREA"], "AREA"), list(CIUDADES_13)),
            "23 ciudades": lambda: np.isin(a_float(datos["AREA"], "AREA"), list(CIUDADES_23)),
            "cabeceras": lambda: uno("CLASE"),
            "rural": lambda: a_float(datos["CLASE"], "CLASE") > 1,
        }
        return enc

    @property
    def indicadores(self) -> tuple[str, ...]:
        """Nombres que acepta :meth:`indicador`."""
        return tuple(self._indicadores)

    def __len__(self) -> int:
        return len(self._w)

    def __repr__(self) -> str:
        d = self._diseno
        return (
            f"Encuesta({len(self):,} filas, {len(d.tamano):,} estratos, "
            f"{len(d.estrato):,} conglomerados, {self._periodo.max(initial=0) + 1} periodos)"
        )

    # --- estimaciones -----------------------------------------------------------------

    def total(
        self, y: Any, *, base: Any = None, por: Any = None, donde: Any = None,
        confianza: float = 0.95,
    ) -> Any:  # fmt: skip
        """Total de ``y``: promedio de los periodos. ``base``: ver :func:`estimar_total`."""
        b = None if base is None else self._valores(base)
        return self._tabla(self._valores(y), b, False, 1.0, por, donde, confianza)

    def media(
        self, y: Any, *, por: Any = None, donde: Any = None, confianza: float = 0.95
    ) -> Any:
        """Media ponderada de ``y``; las filas sin dato no cuentan."""
        v = self._valores(y)
        return self._tabla(v, np.ones(len(v)), True, 1.0, por, donde, confianza)

    def proporcion(
        self, condicion: Any, *, por: Any = None, donde: Any = None, confianza: float = 0.95
    ) -> Any:
        """Porcentaje que cumple una condición 0/1; las filas sin dato no cuentan."""
        c = self._valores(condicion)
        if not np.isin(c[np.isfinite(c)], (0.0, 1.0)).all():
            raise ValueError("`condicion` solo admite 0/1, booleanos o faltantes")
        return self._tabla(c, np.ones(len(c)), True, 100.0, por, donde, confianza)

    def razon(
        self, numerador: Any, denominador: Any, *, escala: float = 1.0, por: Any = None,
        donde: Any = None, confianza: float = 0.95,
    ) -> Any:  # fmt: skip
        """Razón de dos totales, multiplicada por ``escala``."""
        x = self._valores(denominador)
        return self._tabla(
            self._valores(numerador), x, True, escala, por, donde, confianza
        )

    def indicador(
        self, nombre: str, *, por: Any = None, donde: Any = None, confianza: float = 0.95
    ) -> Any:
        """Indicador oficial por su nombre; ver :attr:`indicadores`."""
        y, x, es_tasa, escala = self._definicion(nombre)
        return self._tabla(y, x, es_tasa, escala, por, donde, confianza)

    def comparar(
        self, nombre: str, columna: str, base: Any, actual: Any, *, por: Any = None,
        donde: Any = None, confianza: float = 0.95,
    ) -> Any:  # fmt: skip
        """Compara un indicador entre dos valores de una columna.

        ``enc.comparar("td", "PER", 2024, 2025)`` dice cuánto cambió la tasa y si el
        cambio es estadísticamente significativo. También sirve entre grupos, como
        ``("P3271", 1, 2)``: el cálculo incluye la covarianza de las personas que
        comparten conglomerado.

        Devuelve una :class:`Comparacion`, o una :class:`Tabla` si se usa ``por``.
        """
        validar_confianza(confianza)
        y, x, es_tasa, escala = self._definicion(nombre)
        valores, codigos = self._codigos(columna)
        lados = []
        for v in (base, actual):
            iguales = [i for i, e in enumerate(valores) if _mismo(e, v)]
            if not iguales:
                raise ValueError(f"`{columna}` no tiene el valor {v!r}")
            lados.append(np.isin(codigos, iguales))
        dominio = self._mascara(donde)
        columnas = [] if por is None else self._lista(por)
        periodos = None if es_tasa else self._periodos(dominio, [columna, *columnas])

        def una(m: np.ndarray) -> Comparacion:
            (v0, z0, n0), (v1, z1, n1) = (
                self._una(y, x, es_tasa, escala, m & lado, periodos) for lado in lados
            )
            ee = self._diseno.error_estandar
            return Comparacion(
                Estimacion(v0, ee(z0), n0, confianza), Estimacion(v1, ee(z1), n1, confianza),
                ee(z1 - z0), confianza,
            )  # fmt: skip

        if por is None:
            return una(dominio)
        filas = []
        for clave, m in self._cada_grupo(columnas, dominio):
            c = una(m)
            filas.append(
                dict(zip(columnas, clave, strict=True))
                | {
                    "base": c.base.valor, "actual": c.actual.valor,
                    "diferencia": c.diferencia, "error_estandar": c.error_estandar,
                    "inferior": c.intervalo[0], "superior": c.intervalo[1],
                    "valor_p": c.valor_p, "significativa": c.significativa,
                }
            )  # fmt: skip
        return Tabla(
            filas,
            [*columnas, "base", "actual", "diferencia", "error_estandar", "inferior",
             "superior", "valor_p", "significativa"],
        )  # fmt: skip

    # --- detalles ---------------------------------------------------------------------

    def _columna(self, nombre: str) -> Any:
        if nombre not in _nombres(self.datos):
            raise KeyError(f"Los datos no tienen la columna `{nombre}`")
        return self.datos[nombre]

    @staticmethod
    def _lista(x: str | Sequence[str]) -> list[str]:
        return [x] if isinstance(x, str) else list(x)

    def _varias(self, x: str | Sequence[str] | None) -> tuple[Any, ...] | None:
        return None if x is None else tuple(self._columna(c) for c in self._lista(x))

    def _valores(self, y: Any) -> np.ndarray:
        v = a_float(self._columna(y), y) if isinstance(y, str) else a_float(y, "y")
        misma_forma(y=v, fex=self._w)
        return v

    def _mascara(self, donde: Any) -> np.ndarray:
        if donde is None:
            return np.ones(len(self), dtype=bool)
        if isinstance(donde, str):
            if donde not in self._dominios:
                raise ValueError(
                    f"Dominio desconocido: {donde!r}. Disponibles: {', '.join(self._dominios)}"
                )
            return self._dominios[donde]()
        m = a_float(donde, "donde")
        misma_forma(donde=m, fex=self._w)
        return np.asarray(m == 1)

    def _definicion(self, nombre: str) -> tuple[np.ndarray, np.ndarray | None, bool, float]:
        if nombre not in self._indicadores:
            disponibles = ", ".join(self._indicadores) or "ninguno (use Encuesta.geih)"
            raise ValueError(f"Indicador desconocido: {nombre!r}. Disponibles: {disponibles}")
        i = self._indicadores[nombre]
        x = None if i.denominador is None else self._variable(i.denominador)
        return self._variable(i.numerador), x, i.es_tasa, 100.0 if i.es_tasa else 1.0

    def _variable(self, nombre: str) -> np.ndarray:
        if nombre not in self._variables:
            self._variables[nombre] = self._perezosas[nombre]()
        return self._variables[nombre]

    def _codigos(self, columna: str) -> tuple[list[Any], np.ndarray]:
        """Valores ordenados de una columna y el código de cada fila (-1 si falta)."""
        if columna not in self._cache:
            vistos: dict[Any, int] = {}
            valores = np.asarray(self._columna(columna)).tolist()
            crudos = np.array([vistos.setdefault(v, len(vistos)) for v in valores], dtype=np.int64)
            validos = sorted(
                (v for v in vistos if not _falta(v)), key=lambda v: (isinstance(v, str), v)
            )
            nuevo = np.full(len(vistos) + 1, -1, dtype=np.int64)
            for j, v in enumerate(validos):
                nuevo[vistos[v]] = j
            # pandas pasa los enteros con faltantes a decimales: 1.0 se rotula como 1.
            etiquetas = [
                int(v) if isinstance(v, float) and v.is_integer() else v for v in validos
            ]
            self._cache[columna] = etiquetas, nuevo[crudos]
        return self._cache[columna]

    def _grupos(self, columnas: Sequence[str]) -> tuple[list[tuple[Any, ...]], np.ndarray]:
        """Combinaciones ordenadas de varias columnas y el código de cada fila."""
        partes = [self._codigos(c) for c in columnas]
        combinado = np.zeros(len(self), dtype=np.int64)
        for valores, codigos in partes:
            combinado = np.where(
                (combinado < 0) | (codigos < 0), -1, combinado * max(len(valores), 1) + codigos
            )
        distintos, filas, inverso = np.unique(combinado, return_index=True, return_inverse=True)
        faltan = int((distintos < 0).sum())  # 0 o 1: el código -1 queda de primero
        etiquetas = [tuple(v[c[i]] for v, c in partes) for i in filas[faltan:]]
        return etiquetas, inverso - faltan

    def _cada_grupo(
        self, columnas: Sequence[str], dominio: np.ndarray
    ) -> Iterator[tuple[tuple[Any, ...], np.ndarray]]:
        etiquetas, codigos = self._grupos(columnas)
        for j, clave in enumerate(etiquetas):
            m = dominio & (codigos == j)
            if m.any():
                yield clave, m

    def _periodos(self, dominio: np.ndarray, columnas: Sequence[str]) -> np.ndarray:
        """Entre cuántos periodos se promedia el total de un grupo, según su periodo.

        Un grupo se promedia entre todos los periodos del dominio, aunque en alguno no
        tenga casos. Las columnas de tiempo (constantes dentro de cada periodo, como el
        año o el trimestre) sí lo limitan a los periodos que les corresponden.
        """
        n = int(self._periodo.max(initial=-1)) + 1
        filas = np.bincount(self._periodo, minlength=n)
        dentro = np.bincount(self._periodo[dominio], minlength=n)
        incluidos = dentro > 0
        if not incluidos.all() and (dentro[incluidos] < filas[incluidos]).any():
            warnings.warn(
                f"`donde` no tiene casos en {int((~incluidos).sum())} de {n} periodos: el total "
                f"se promedia entre los {int(incluidos.sum())} restantes",
                stacklevel=4,
            )
        tiempo = np.zeros(n, dtype=np.int64)
        for c in columnas:
            codigos = self._codigos(c)[1]
            primero, ultimo = np.full(n, len(self) + 1), np.full(n, -2)
            np.minimum.at(primero, self._periodo, codigos)
            np.maximum.at(ultimo, self._periodo, codigos)
            if (primero == ultimo).all():
                tiempo = np.unique(np.stack([tiempo, primero]), axis=1, return_inverse=True)[
                    1
                ].reshape(-1)
        return np.array([int((incluidos & (tiempo == t)).sum()) for t in tiempo], dtype=np.int64)

    def _una(
        self, y: np.ndarray, x: np.ndarray | None, es_tasa: bool, escala: float,
        m: np.ndarray, periodos: np.ndarray | None,
    ) -> tuple[float, np.ndarray, int]:  # fmt: skip
        valor, z, n = linealizar(y, x, self._w, m, base=not es_tasa)
        if x is not None:  # la muestra es la del denominador: ocupados, no todas las personas
            n = int((m & np.isfinite(y) & np.isfinite(x) & (x != 0) & (self._w > 0)).sum())
        if periodos is not None and m.any():
            escala = escala / int(periodos[self._periodo[int(np.argmax(m))]])
        return valor * escala, z * escala, n

    def _tabla(
        self, y: np.ndarray, x: np.ndarray | None, es_tasa: bool, escala: float,
        por: Any, donde: Any, confianza: float,
    ) -> Any:  # fmt: skip
        validar_confianza(confianza)
        dominio = self._mascara(donde)
        columnas = [] if por is None else self._lista(por)
        periodos = None if es_tasa else self._periodos(dominio, columnas)

        def una(m: np.ndarray) -> Estimacion:
            valor, z, n = self._una(y, x, es_tasa, escala, m, periodos)
            return Estimacion(valor, self._diseno.error_estandar(z), n, confianza)

        if por is None:
            return una(dominio)
        filas = []
        for clave, m in self._cada_grupo(columnas, dominio):
            e = una(m)
            filas.append(
                dict(zip(columnas, clave, strict=True))
                | {
                    "valor": e.valor, "error_estandar": e.error_estandar, "cv": e.cv,
                    "inferior": e.intervalo[0], "superior": e.intervalo[1],
                    "calidad": e.calidad, "n": e.n,
                }
            )  # fmt: skip
        return Tabla(
            filas,
            [*columnas, "valor", "error_estandar", "cv", "inferior", "superior", "calidad", "n"],
        )


def _falta(v: Any) -> bool:
    return v is None or v != v or str(v).strip() in ("", ".", "<NA>", "NaT")


def _mismo(a: Any, b: Any) -> bool:
    """Igualdad que no distingue ``2024`` de ``"2024"`` ni ``"05"`` de ``5``."""
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False
