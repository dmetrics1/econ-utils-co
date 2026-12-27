"""Clasificación de la ocupación informal con la regla oficial del DANE.

Traduce la sintaxis de Stata que el DANE publica en el anexo estadístico
"Ocupación informal y seguridad social" (hoja ``Código_STATA``), basada en la
17.ª CIET de la OIT. En Stata, ``replace`` sucesivos hacen que gane la última
condición que se cumple, y un faltante es *mayor* que cualquier número: ambas
reglas se respetan aquí.

La versión original de esta traducción, en el proyecto ``informalidad-colombia``
del mismo autor, reproduce el anexo del DANE para el total nacional, zona, sexo,
posición ocupacional, tamaño de empresa, rama y 23 ciudades en todos los
trimestres móviles de enero de 2022 a agosto de 2026.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from econ_utils_co._validacion import a_float, misma_forma

__all__ = ["VARIABLES_INFORMALIDAD", "clasificar_formalidad"]

#: Columnas de la GEIH que necesita la regla.
VARIABLES_INFORMALIDAD: tuple[str, ...] = (
    "OCI", "PER", "P6430", "P6100", "P6110", "P6450", "P6920", "P6930", "P6940",
    "RAMA2D_R4", "OFICIO_C8", "P3045S1", "P3046", "P3069", "P6765", "P3065",
    "P3066", "P3067", "P3067S1", "P3067S2", "P6775", "P3068",
)  # fmt: skip


def _ge(x: np.ndarray, k: Any) -> np.ndarray:
    """``x >= k`` de Stata: un faltante es mayor que cualquier número."""
    return np.asarray(np.isnan(x) | (x >= k))


def clasificar_formalidad(datos: Any) -> np.ndarray:
    """Clasifica a cada ocupado como formal o informal (variable ``EI`` del DANE).

    Parameters
    ----------
    datos : DataFrame de pandas o Polars, o dict de columnas
        Microdatos de la GEIH (marco 2018) con las columnas de
        :data:`VARIABLES_INFORMALIDAD`, una fila por persona. Los códigos pueden
        venir como número o como texto; ``PER`` es el año de la encuesta.

    Returns
    -------
    numpy.ndarray
        ``1.0`` formal, ``0.0`` informal y ``nan`` para quien no está ocupado
        (``OCI`` distinto de 1) o no se puede clasificar.

    Examples
    --------
    Un empleado del gobierno, un familiar sin remuneración y una persona no ocupada:

    >>> datos = {c: [None, None, None] for c in VARIABLES_INFORMALIDAD}
    >>> datos |= {"OCI": [1, 1, None], "P6430": [2, 6, None], "PER": [2025] * 3}
    >>> clasificar_formalidad(datos).tolist()
    [1.0, 0.0, nan]
    """
    disponibles = set(datos.columns if hasattr(datos, "columns") else datos)
    faltan = [c for c in VARIABLES_INFORMALIDAD if c not in disponibles]
    if faltan:
        raise KeyError(f"Faltan columnas para la regla de informalidad: {', '.join(faltan)}")
    c = {n: a_float(datos[n], n) for n in VARIABLES_INFORMALIDAD}
    misma_forma(**c)

    pos = c["P6430"]
    gobierno_u_org_internacional = np.isin(c["RAMA2D_R4"], (84, 99))
    asalariado = np.isin(pos, (1, 7))
    propia, patron = pos == 4, pos == 5
    independiente = propia | patron

    # Evidencia de tamaño y de oficio, para cuando la empresa no informa registro.
    grande = _ge(c["P3069"], 4)  # Stata: un faltante cuenta como grande
    # OFICIO_C8 tiene 4 dígitos, pero al leerse como número pierde el cero inicial.
    oficio = np.floor(c["OFICIO_C8"] / 100)
    oficio_alto = (oficio >= 0) & (oficio <= 20)
    oficio_otro = _ge(oficio, 21)

    formal = np.full(pos.shape, np.nan)

    def regla(cond: np.ndarray, valor: float) -> None:
        formal[cond] = valor

    def segun_tamano_u_oficio(cond: np.ndarray) -> None:
        """Sin información directa: tamaño para patrones, oficio para cuenta propia."""
        regla(cond & patron & grande, 1)
        regla(cond & patron & ~grande, 0)
        regla(cond & propia & oficio_alto, 1)
        regla(cond & propia & oficio_otro, 0)

    regla(pos == 6, 0)
    regla(gobierno_u_org_internacional, 1)
    regla(pos == 8, 0)

    # Asalariados: registro de la empresa, luego contabilidad, luego tamaño.
    regla(pos == 2, 1)
    regla(asalariado & (c["P3045S1"] == 1), 1)
    sin_registro = asalariado & np.isin(c["P3045S1"], (2, 9))
    regla(sin_registro & (c["P3046"] == 1), 1)
    regla(sin_registro & (c["P3046"] == 2), 0)
    regla(sin_registro & (c["P3046"] == 9) & grande, 1)
    regla(sin_registro & (c["P3046"] == 9) & ~grande, 0)

    # Independientes sin negocio.
    sin_negocio = independiente & np.isin(c["P6765"], (1, 2, 3, 4, 5, 6, 8))
    regla(sin_negocio & (c["P3065"] == 1), 1)
    sin_registro = sin_negocio & np.isin(c["P3065"], (2, 9))
    regla(sin_registro & (c["P3066"] == 1), 1)
    regla(sin_registro & (c["P3066"] == 2), 0)
    segun_tamano_u_oficio(sin_registro & (c["P3066"] == 9))

    # Independientes con negocio.
    negocio = independiente & (c["P6765"] == 7)
    contabilidad = c["P6775"]

    # Con registro mercantil: vigente si se renovó desde el año anterior.
    registrado = negocio & (c["P3067"] == 1)
    renovado = _ge(c["P3067S2"], c["PER"] - 1)
    regla(registrado & (c["P3067S1"] == 1) & renovado, 1)
    regla(registrado & (c["P3067S1"] == 1) & ~renovado, 0)
    no_renovado = registrado & (c["P3067S1"] == 2)
    regla(no_renovado & (contabilidad == 1), 1)
    regla(no_renovado & (contabilidad == 3) & oficio_alto, 1)
    regla(no_renovado & (contabilidad == 3) & oficio_otro, 0)
    regla(no_renovado & (contabilidad == 2), 0)
    segun_tamano_u_oficio(no_renovado & (contabilidad == 9))

    # Sin registro mercantil.
    no_registrado = negocio & (c["P3067"] == 2)
    regla(no_registrado & (contabilidad == 1) & (c["P3068"] == 1), 1)
    regla(no_registrado & (contabilidad == 1) & np.isin(c["P3068"], (2, 3, 9)), 0)
    regla(no_registrado & (contabilidad == 3) & oficio_alto, 1)
    regla(no_registrado & (contabilidad == 3) & oficio_otro, 0)
    regla(no_registrado & (contabilidad == 2), 0)
    segun_tamano_u_oficio(no_registrado & (contabilidad == 9))

    # Salud y pensión por el vínculo laboral (asalariados y servicio doméstico).
    con_vinculo = np.isin(pos, (1, 3, 7))
    salud = np.isin(c["P6100"], (1, 2)) & np.isin(c["P6110"], (1, 2, 4))
    salud |= ((c["P6100"] == 9) | (c["P6110"] == 9)) & (c["P6450"] == 2)
    pension = c["P6920"] == 3
    pension |= (
        (c["P6920"] == 1) & np.isin(c["P6930"], (1, 2, 3)) & np.isin(c["P6940"], (1, 3))
    )

    ei = np.zeros(pos.shape)
    ei[pos == 2] = 1
    ei[independiente] = formal[independiente]
    ei[con_vinculo & salud & pension] = 1
    ei[np.isin(pos, (1, 2, 3, 4, 5, 7)) & gobierno_u_org_internacional] = 1
    ei[c["OCI"] != 1] = np.nan
    return ei
