## Latent models grouped by an AR(p) model (control.group = list(model = "ar"))
## as deterministic R-INLA runs with DIC, WAIC and CPO, for comparisons to the
## last bit: iid grouped by ar(2) over four groups (four hyperparameters, the
## CCD design), and rw1 grouped by ar(1) (the "ar" group model, not "ar1";
## four constraints). The data are those of compat_latent_group_ar1
## (compat_structured.R).
source(file.path("test", "reference", "R", "golden_io.R"))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
compat_inla <- function(...) golden_inla(..., control.compute = criteria)
compat_write <- function(name, ...) write_golden(paste0("compat_", name), ...)

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "compat_latent_group_ar1.json"))
grp <- as.data.frame(g$inputs$data)

r <- compat_inla(y ~ 1 + f(t, model = "iid", group = g, control.group = list(model = "ar", order = 2)),
                 data = grp, family = "gaussian")
compat_write("group_iid_ar2", inputs = list(data = as.list(grp)), output = golden_extract(r),
             description = "Gaussian, iid grouped over 4 groups by ar(2) (pacf1, pacf2; CCD design)")
r <- compat_inla(y ~ 1 + f(t, model = "rw1", group = g, control.group = list(model = "ar", order = 1)),
                 data = grp, family = "gaussian")
compat_write("group_rw1_ar1p", inputs = list(data = as.list(grp)), output = golden_extract(r),
             description = "Gaussian, rw1 grouped over 4 groups by ar(1) of the ar model (4 constraints)")
