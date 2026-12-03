## A joint model from stacks with two likelihoods (R-INLA's multi-family
## stacks): Gaussian observations of an AR(1) field at the nodes, Poisson
## counts at points between the nodes (linear interpolation), and a block of
## predictions of the Poisson rate at the nodes. The response is a matrix with
## one column per family, NA elsewhere; `E` is in the Poisson stack only, and
## control.predictor's `link` gives the prediction rows the Poisson's inverse
## link. Inputs are exact in R-INLA's 7-digit files.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))

set.seed(2501)
nodes <- 25
field <- as.numeric(arima.sim(list(ar = 0.7), nodes, sd = 0.4))
n1 <- 40
t1 <- sample(1:nodes, n1, replace = TRUE)
y1 <- round(1 + field[t1] + rnorm(n1, sd = 0.3), 4)
n2 <- 40
s2 <- sample(seq(1, nodes, by = 0.25), n2, replace = TRUE)
E2 <- round(runif(n2, 0.5, 1.5), 4)
interpolation <- function(s) {
    lo <- pmin(floor(s), nodes - 1)
    f <- s - lo
    sparseMatrix(i = c(seq_along(s), seq_along(s)), j = c(lo, lo + 1), x = c(1 - f, f), dims = c(length(s), nodes))
}
A1 <- sparseMatrix(i = seq_len(n1), j = t1, x = 1, dims = c(n1, nodes))
A2 <- interpolation(s2)
y2 <- rpois(n2, E2 * exp(0.2 + as.numeric(A2 %*% field)))

stk1 <- inla.stack(data = list(y = cbind(y1, NA)), A = list(A1, 1),
                   effects = list(list(field = 1:nodes), list(b1 = rep(1, n1))), tag = "gauss")
stk2 <- inla.stack(data = list(y = cbind(NA, y2), E = E2), A = list(A2, 1),
                   effects = list(list(field = 1:nodes), list(b2 = rep(1, n2))), tag = "pois")
stk3 <- inla.stack(data = list(y = matrix(NA, nodes, 2)), A = list(Diagonal(nodes), 1),
                   effects = list(list(field = 1:nodes), list(b2 = rep(1, nodes))), tag = "pred")
stk <- inla.stack(stk1, stk2, stk3)
data <- inla.stack.data(stk)
link <- rep(c(1, 2, 2), c(n1, n2, nodes))
r <- golden_inla(y ~ -1 + b1 + b2 + f(field, model = "ar1"), family = c("gaussian", "poisson"), data = data, E = data$E,
                 control.predictor = list(A = inla.stack.A(stk), link = link, compute = TRUE),
                 control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE))
output <- golden_extract(r)
output$stack <- list(A = golden_sparse(inla.stack.A(stk)),
                     index = lapply(c(gauss = "gauss", pois = "pois", pred = "pred"),
                                    function(tag) inla.stack.index(stk, tag)$data))
write_golden("joint_stack", inputs = list(nodes = nodes, t1 = t1, y1 = y1, s2 = s2, E2 = E2, y2 = y2),
             output = output,
             description = paste("Gaussian and Poisson stacks sharing an ar1 field (response matrix, family =",
                                 "c('gaussian', 'poisson')), with Poisson-rate predictions at the nodes"))
