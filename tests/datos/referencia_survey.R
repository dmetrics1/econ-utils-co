# Genera los valores de referencia de tests/test_precision.py y tests/test_pobreza.py.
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
muestra("media ingreso sin diseno", svymean(~ingreso, svydesign(~1, weights = ~fex, data = d)))
print(quantile(dis$variables$ingreso, 0.5))
print(coef(svyquantile(~ingreso, dis, c(.1, .5, .9), qrule = "math")), digits = 12)
