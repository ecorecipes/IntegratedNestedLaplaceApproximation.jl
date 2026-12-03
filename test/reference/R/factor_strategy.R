## R-INLA's control.fixed = list(expand.factor.strategy = "inla"): a factor
## among the fixed effects gets one effect per level whatever the intercept,
## and a missing value no effect (inla.expand.factors, then NA -> 0).
##   factor_inla_data:  y ~ 1 + w + x, with missing values of the factor w;
##   factor_inla_stack: y ~ 0 + w + f(i, model = "iid") through a stack, whose
##                      effect blocks leave w missing for the iid rows.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
set.seed(20261126)

n <- 60
w <- sample(c("a", "b", "c"), n, replace = TRUE)
w[c(7, 23, 41)] <- NA
x <- round(rnorm(n), 3)
g <- sample(1:6, n, replace = TRUE)
effect <- c(a = -0.5, b = 0.2, c = 0.8)
u <- round(rnorm(6, sd = 0.5), 3)
y <- round(1 + ifelse(is.na(w), 0, effect[w]) + 0.3 * x + u[g] + rnorm(n, sd = 0.3), 4)
inputs <- list(y = y, w = ifelse(is.na(w), "NA", w), x = x, g = g)

df <- data.frame(y = y, w = factor(w), x = x)
r1 <- golden_inla(y ~ 1 + w + x, data = df, family = "gaussian",
                  control.fixed = list(expand.factor.strategy = "inla", prec.intercept = 0.001))
write_golden("factor_inla_data", inputs = inputs, output = golden_extract(r1),
             description = "y ~ 1 + w + x with expand.factor.strategy = 'inla' and missing factor values")

A <- sparseMatrix(i = seq_len(n), j = g, x = 1, dims = c(n, 6))
stk <- inla.stack(data = list(y = y), A = list(A, 1), effects = list(list(i = 1:6), w = factor(w)), tag = "est")
r2 <- golden_inla(y ~ 0 + w + f(i, model = "iid"), data = inla.stack.data(stk), family = "gaussian",
                  control.predictor = list(A = inla.stack.A(stk)),
                  control.fixed = list(expand.factor.strategy = "inla"))
write_golden("factor_inla_stack", inputs = c(inputs, list(stack_A = golden_sparse(inla.stack.A(stk)))),
             output = golden_extract(r2),
             description = "y ~ 0 + w + f(i, 'iid') through a stack, expand.factor.strategy = 'inla'")
