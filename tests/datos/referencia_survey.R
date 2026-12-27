# Genera los valores de referencia de tests/test_precision.py, test_pobreza.py y test_encuesta.py.
# Uso, desde la raíz del repositorio: Rscript tests/datos/referencia_survey.R
suppressMessages(library(survey))
d <- read.csv("tests/datos/muestra.csv")
muestra <- function(nombre, est) {
  cat(sprintf("%-28s %.10f %.10f\n", nombre, coef(est)[[1]], SE(est)[[1]]))
}
for (unico in c("adjust", "remove")) {
  options(survey.lonely.psu = unico)
  cat("== lonely.psu =", unico, "\n")
  dis <- svydesign(~conglomerado, strata = ~estrato, weights = ~fex, data = d, nest = TRUE)
  muestra("total ds", svytotal(~ds, dis))
  muestra("media ingreso", svymean(~ingreso, dis))
  muestra("td", svyratio(~ds, ~ft, dis))
  muestra("td mujeres", svyratio(~ds, ~ft, subset(dis, mujer == 1)))
  muestra("total ingreso mujeres", svytotal(~ingreso, subset(dis, mujer == 1)))
  muestra("media ingreso mujeres", svymean(~ingreso, subset(dis, mujer == 1)))
}
# Diferencia de tasas entre mujeres y hombres, y total con la fuerza de trabajo conocida.
options(survey.lonely.psu = "adjust")
d <- transform(d, dm = ds * mujer, fm = ft * mujer, dh = ds * (1 - mujer), fh = ft * (1 - mujer))
dis <- svydesign(~conglomerado, strata = ~estrato, weights = ~fex, data = d, nest = TRUE)
muestra("td mujeres - hombres",
        svycontrast(svytotal(~dm + fm + dh + fh, dis), quote(dm / fm - dh / fh)))
cat("ee total ds, base ft", sum(d$fex * d$ft) * SE(svyratio(~ds, ~ft, dis)), "\n")
muestra("media ingreso sin diseno", svymean(~ingreso, svydesign(~1, weights = ~fex, data = d)))
print(quantile(dis$variables$ingreso, 0.5))
print(coef(svyquantile(~ingreso, dis, c(.1, .5, .9), qrule = "math")), digits = 12)
