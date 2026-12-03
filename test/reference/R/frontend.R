## Front-end semantics: a factor covariate (model.matrix names), missing
## responses (prediction rows), an iid term indexed by a non-contiguous id,
## and a Gaussian likelihood.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261128)
n <- 24
d <- data.frame(
    x = round(rnorm(n), 4),
    grp = factor(sample(c("a", "b", "c"), n, replace = TRUE)),
    id = sample(c(2, 5, 7, 11, 13), n, replace = TRUE)
)
eff <- c(a = 0, b = 0.5, c = -0.3)
re <- c(`2` = 0.2, `5` = -0.4, `7` = 0.1, `11` = 0.3, `13` = -0.2)
d$y <- round(1 + 0.8 * d$x + eff[as.character(d$grp)] + re[as.character(d$id)] + rnorm(n, sd = 0.4), 4)
d$y[c(3, 10, 17)] <- NA
r <- golden_inla(y ~ 1 + x + grp + f(id, model = "iid"), data = d, family = "gaussian")
inputs <- list(data = list(x = d$x, grp = as.character(d$grp), id = d$id, y = d$y),
               formula = "y ~ 1 + x + grp + f(id, model = \"iid\")")
write_golden("frontend", inputs = inputs, output = golden_extract(r),
             description = "Factor covariate, NA responses, iid on non-contiguous ids, Gaussian")
