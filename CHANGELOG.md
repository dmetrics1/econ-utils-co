# Changelog

El formato sigue [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y el
proyecto usa [versionado semántico](https://semver.org/lang/es/).

## [0.3.0] - 2026-12-27

### Agregado

- `Encuesta`: los datos con su factor y su diseño muestral. Calcula totales, medias,
  proporciones y razones con su error, y tablas por grupo (`Tabla`).
- `Encuesta.geih`: diseño, indicadores oficiales y dominios de la GEIH (marco 2018).
- `Encuesta.comparar` y `comparar`: diferencia entre dos años o grupos, con su
  intervalo, valor p y significancia (`Comparacion`).
- `estimar_total(base=...)`: toma como conocido el total de la base. Sin esto, el error
  de los ocupados de la GEIH quedaba entre 41 % y 78 % por encima del que publica el DANE.
- `CIUDADES_13` y `CIUDADES_23`. `AREA` trae 32 ciudades, no 23.
- `scripts/validar_geih.py`: contrasta los resultados con el anexo del DANE.

## [0.2.0] - Versión intermedia, no publicada en PyPI

### Agregado

- `precision`: error estándar, coeficiente de variación e intervalos para totales,
  medias, proporciones y razones, con estratos, conglomerados y dominios.
- `informalidad`: `clasificar_formalidad`, la regla oficial del DANE.
- `pobreza`: FGT (incidencia, brecha y severidad), Gini e IPM (Alkire-Foster).
- `mercado_laboral`: `resumen_mercado_laboral` desde microdatos, y las tasas de
  subocupación, informalidad, participación bruta y subutilización.
- `ponderacion`: totales, proporciones, varianza y desviación estándar.
- Las tasas aceptan arrays y columnas de pandas, alineadas por índice.
- Las entradas aceptan texto numérico y los faltantes de los CSV del DANE.
- Anotaciones de tipos distribuidas con el paquete (`py.typed`).

### Corregido

- `cuantil_ponderado` y `mediana_ponderada` podían devolver el valor siguiente al
  correcto cuando los pesos tenían decimales, por redondeo de la suma acumulada.

### Cambiado

- Requiere Python 3.10 o superior y NumPy 1.22 o superior. Python 3.9 ya no recibe
  soporte y no está disponible en los servidores de integración continua.

## [0.1.0] - 2026-06-21

- Versión inicial: media, mediana y cuantiles ponderados; TD, TO y TGP.
