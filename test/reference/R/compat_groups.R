## Grouped latent models as deterministic R-INLA runs with DIC, WAIC and CPO,
## for comparisons to the last bit: rw1 in time grouped by iid over four
## groups (four constraints), iid grouped by ar1 (three hyperparameters, the
## CCD design) and iid with a sum-to-zero constraint per group. The data are
## those of compat_latent_group_ar1 (compat_structured.R).
source(file.path("test", "reference", "R", "golden_io.R"))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
compat_inla <- function(...) golden_inla(..., control.compute = criteria)
compat_write <- function(name, ...) write_golden(paste0("compat_", name), ...)

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "compat_latent_group_ar1.json"))
grp <- as.data.frame(g$inputs$data)

r <- compat_inla(y ~ 1 + f(t, model = "rw1", group = g, control.group = list(model = "iid")),
                 data = grp, family = "gaussian")
compat_write("group_rw1_iid", inputs = list(data = as.list(grp)), output = golden_extract(r),
             description = "Gaussian, rw1 grouped over 4 groups with iid groups (4 constraints)")
r <- compat_inla(y ~ 1 + f(t, model = "iid", group = g, control.group = list(model = "ar1")),
                 data = grp, family = "gaussian")
compat_write("group_iid_ar1", inputs = list(data = as.list(grp)), output = golden_extract(r),
             description = "Gaussian, iid grouped over 4 groups with ar1 groups (CCD design)")
r <- compat_inla(y ~ 1 + f(t, model = "iid", constr = TRUE, group = g, control.group = list(model = "iid")),
                 data = grp, family = "gaussian")
compat_write("group_iid_constr", inputs = list(data = as.list(grp)), output = golden_extract(r),
             description = "Gaussian, iid with a sum-to-zero constraint per group, iid groups")
