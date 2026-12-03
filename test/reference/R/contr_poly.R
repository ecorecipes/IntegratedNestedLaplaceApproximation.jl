## R's contr.poly(n), the default contrasts of ordered factors (LINPACK's QR
## on R's reference BLAS), for n = 2, ..., 26 and some larger n: from n = 23
## on, R's QR finds the monomials rank deficient (and from n = 24 on pivots
## them), which contr.poly ignores: its columns of the highest degrees are
## then not the polynomials they are named after.
source(file.path("test", "reference", "R", "golden_io.R"))
ns <- c(2:26, 30, 50, 95)
write_golden("contr_poly",
             inputs = list(n = ns),
             output = list(contr = lapply(ns, function(n) golden_matrix(contr.poly(n))),
                           blas = sessionInfo()$BLAS),
             description = "R's contr.poly(n): orthonormal polynomial contrasts")
