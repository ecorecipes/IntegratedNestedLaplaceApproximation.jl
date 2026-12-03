## An rw1 grouped without its sum-to-zero constraints (constr = FALSE), whose
## prior is then improper (R-INLA sets its diagonal to 0), as deterministic
## R-INLA runs with DIC, WAIC and CPO: without an intercept the posterior is
## proper (iid and ar1 groups); with one it is improper along the intercept
## and the groups' levels, and R-INLA fits it with the tiny pivots its
## factorisation finds (posterior sds of order 1e6). The data are those of
## compat_latent_group_ar1 (compat_structured.R).
source(file.path("test", "reference", "R", "golden_io.R"))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
compat_inla <- function(...) golden_inla(..., control.compute = criteria)

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "compat_latent_group_ar1.json"))
grp <- as.data.frame(g$inputs$data)

for (group in c("iid", "ar1")) {
    for (intercept in c(FALSE, TRUE)) {
        formula <- as.formula(sprintf("y ~ %s + f(t, model = 'rw1', constr = FALSE, group = g, control.group = list(model = '%s'))",
                                      if (intercept) "1" else "-1", group))
        r <- compat_inla(formula, data = grp, family = "gaussian")
        name <- paste0("compat_group_rw1_noconstr_", group, if (intercept) "_intercept" else "")
        write_golden(name, inputs = list(data = as.list(grp), group = group, intercept = intercept),
                     output = golden_extract(r),
                     description = paste("Gaussian, rw1 without constraints grouped over 4 groups by", group,
                                         if (intercept) "with an intercept (improper posterior)" else "without an intercept"))
    }
}
