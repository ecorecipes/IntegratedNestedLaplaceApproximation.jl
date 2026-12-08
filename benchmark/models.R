## The benchmark's models in R, each as the vignettes write it (the Julia
## side is models.jl, model for model). `models[[name]]()` reads the data and
## builds what the fit needs (graphs, meshes, stacks), untimed, and returns
## `fit()`, the timed call of `inla` (or inlabru's `lgcp`), and the number of
## observations `n`. `here` is benchmark/ (run_r.R sets it).
vignette_csv <- function(dir, file) read.csv(file.path(here, "..", "vignettes", dir, file))
data_csv <- function(file) read.csv(file.path(here, "data", file))

## A graph's adjacency matrix from its edges i < j.
graph_matrix <- function(edges, n) {
    Matrix::sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
}

## A mesh that meshes.R built with fmesher, the one the Julia side imports.
fmesher_mesh <- function(name) readRDS(file.path(here, "data", paste0("mesh_", name, ".rds")))

models <- list()

## 1. Seeds: a binomial GLMM, an iid effect of the plates (vignette 12).
models$seeds <- function() {
    seeds <- vignette_csv("12_glmm_binomial", "seeds.csv")
    formula <- r ~ x1 * x2 + f(plate, model = "iid")
    list(n = nrow(seeds), fit = function() inla(formula, family = "binomial", Ntrials = n, data = seeds))
}

## 2. Epil: Poisson with iid effects of the patients and the visits, PC
## priors (vignette 04).
models$epil <- function() {
    epil <- vignette_csv("04_posterior_marginals", "epil.csv")
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    formula <- y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = pc) +
        f(rand, model = "iid", hyper = pc)
    list(n = nrow(epil), fit = function() inla(formula, family = "poisson", data = epil))
}

## 3. Scottish lip cancer: BYM2 with its default priors (vignette 23).
models$scotland <- function() {
    scotland <- vignette_csv("23_quantile_regression", "scotland.csv")
    scotland$AFF <- scotland$X / 100
    W <- graph_matrix(vignette_csv("23_quantile_regression", "scotland_graph.csv"), nrow(scotland))
    formula <- Counts ~ AFF + f(Region, model = "bym2", graph = W, scale.model = TRUE)
    list(n = nrow(scotland),
         fit = function() inla(formula, family = "poisson", offset = log(E), data = scotland))
}

## 4. Germany's oral cavity cancer in 544 districts: BYM2 with PC priors and
## a linear effect of the covariate, or its RW2 effect (vignette 44).
germany_model <- function(rw2) {
    germany <- vignette_csv("44_disease_mapping", "germany.csv")
    W <- graph_matrix(vignette_csv("44_disease_mapping", "germany_graph.csv"), nrow(germany))
    hyper <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
                  phi = list(prior = "pc", param = c(0.5, 2 / 3)))
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    formula <- if (rw2) {
        Y ~ 1 + f(region, model = "bym2", graph = W, hyper = hyper) + f(x, model = "rw2", scale.model = TRUE, hyper = pc)
    } else {
        Y ~ 1 + x + f(region, model = "bym2", graph = W, hyper = hyper)
    }
    list(n = nrow(germany), fit = function() inla(formula, family = "poisson", data = germany, E = E))
}
models$germany <- function() germany_model(FALSE)
models$germany_rw2 <- function() germany_model(TRUE)

## 5. RW2 smoothing of 1,000 simulated points (generate_data.jl).
models$rw2 <- function() {
    d <- data_csv("rw2.csv")
    formula <- y ~ 1 + f(x, model = "rw2")
    list(n = nrow(d), fit = function() inla(formula, data = d))
}

## 6. An AR(1) series of 1,000 simulated points.
models$ar1 <- function() {
    d <- data_csv("ar1.csv")
    formula <- y ~ 1 + f(t, model = "ar1")
    list(n = nrow(d), fit = function() inla(formula, data = d))
}

## 7. SPDE geostatistics: SPDEtoy, Gaussian (vignette 52) ...
models$spdetoy <- function() {
    spdetoy <- vignette_csv("52_spde_intro", "spdetoy.csv")
    mesh <- fmesher_mesh("spdetoy")
    n <- nrow(spdetoy)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.3, 0.5), prior.sigma = c(10, 0.01))
    A <- fm_basis(mesh, loc = as.matrix(spdetoy[, c("s1", "s2")]))
    stack <- inla.stack(data = list(y = spdetoy$y), A = list(A, 1),
                        effects = list(i = 1:spde$n.spde, beta0 = rep(1, n)), tag = "est")
    stack_data <- inla.stack.data(stack)
    stack_A <- inla.stack.A(stack)
    formula <- y ~ 0 + beta0 + f(i, model = spde)
    list(n = n, fit = function() inla(formula, data = stack_data, control.predictor = list(A = stack_A)))
}

## ... and Paraná's January rainfall, Gamma, with a linear effect of the
## distance to the coast (vignette 55).
models$parana <- function() {
    rain <- vignette_csv("55_geostat_rainfall", "parana_rain.csv")
    mesh <- fmesher_mesh("parana")
    n <- nrow(rain)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
    A <- fm_basis(mesh, loc = as.matrix(rain[, c("longitude", "latitude")]))
    stack <- inla.stack(data = list(y = rain$january), A = list(A, 1),
                        effects = list(list(s = 1:mesh$n),
                                       data.frame(Intercept = 1, ocean_distance = rain$ocean_distance)),
                        tag = "est")
    stack_data <- inla.stack.data(stack)
    stack_A <- inla.stack.A(stack)
    formula <- y ~ 0 + Intercept + ocean_distance + f(s, model = spde)
    list(n = n, fit = function() inla(formula, family = "gamma", data = stack_data,
                                      control.predictor = list(A = stack_A, link = 1)))
}

## 8. A space-time field at Paraná's gauges on 12 days: SPDE × AR(1)
## (vignette 57, its simulated data).
models$spacetime <- function() {
    stations <- vignette_csv("57_spacetime_spde", "parana_stations.csv")
    coords <- as.matrix(stations[, c("longitude", "latitude")])
    spacetime <- vignette_csv("57_spacetime_spde", "spacetime.csv")
    k <- max(spacetime$time)
    observed <- spacetime[spacetime$observed, ]
    held_out <- spacetime[!spacetime$observed, ]
    mesh <- fmesher_mesh("spacetime")
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.01), prior.sigma = c(1, 0.01))
    index <- inla.spde.make.index("i", n.spde = spde$n.spde, n.group = k)
    block <- function(b, y, tag) {
        inla.stack(data = list(y = y),
                   A = list(inla.spde.make.A(mesh, loc = coords[b$station, ], group = b$time, n.group = k), 1),
                   effects = list(index, list(w = b$w)), tag = tag)
    }
    stack <- inla.stack(block(observed, observed$y, "observed"), block(held_out, NA, "held_out"))
    stack_data <- inla.stack.data(stack)
    stack_A <- inla.stack.A(stack)
    rho_prior <- list(rho = list(prior = "pc.cor1", param = c(0, 0.9)))
    formula <- y ~ 0 + w + f(i, model = spde, group = i.group, control.group = list(model = "ar1", hyper = rho_prior))
    noise <- list(hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01))))
    list(n = nrow(spacetime),
         fit = function() inla(formula, data = stack_data, control.family = noise,
                               control.predictor = list(A = stack_A),
                               control.fixed = list(expand.factor.strategy = "inla")))
}

## 9. Survival of kidney infections: Weibull with an iid frailty, and a Cox
## model (R-INLA's Poisson expansion, 15 intervals) with it (vignette 38).
kidney_model <- function(cox) {
    kidney <- vignette_csv("38_frailty_recurrent", "kidney.csv")
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    formula <- inla.surv(time, event) ~ age + sex + dis1 + dis2 + dis3 + f(ID, model = "iid", hyper = pc)
    hazard <- list(model = "rw1", n.intervals = 15, hyper = list(prec = list(prior = "pc.prec", param = c(0.5, 0.01))))
    list(n = nrow(kidney), fit = if (cox) {
        function() inla(formula, family = "coxph", data = kidney, control.hazard = hazard)
    } else {
        function() inla(formula, family = "weibullsurv", data = kidney)
    })
}
models$kidney_weibull <- function() kidney_model(FALSE)
models$kidney_cox <- function() kidney_model(TRUE)

## 10. Scaling: a Poisson GLM with an observation-level iid effect, n = 10^4
## and 10^5 (generate_data.jl).
glm_model <- function(file) {
    d <- data_csv(file)
    formula <- y ~ 1 + x + f(id, model = "iid")
    list(n = nrow(d), fit = function() inla(formula, family = "poisson", data = d))
}
models$glm_1e4 <- function() glm_model("glm_1e4.csv")
models$glm_1e5 <- function() glm_model("glm_1e5.csv")

## 11. inlabru's log-Gaussian Cox process: the 189 simulated points of
## vignette 72 on (0, 3)^2, a Matérn field and an intercept.
models$lgcp <- function() {
    suppressPackageStartupMessages({
        library(inlabru)
        library(sf)
    })
    points <- sf::st_as_sf(vignette_csv("72_lgcp_dual_mesh", "points.csv"), coords = c("x", "y"))
    mesh <- fmesher_mesh("lgcp")
    matern <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
    square <- sf::st_sf(geometry = sf::st_sfc(sf::st_polygon(list(cbind(c(0, 3, 3, 0, 0), c(0, 0, 3, 3, 0))))))
    components <- geometry ~ field(geometry, model = matern) + Intercept(1)
    list(n = nrow(points),
         fit = function() lgcp(components, data = points, samplers = square, domain = list(geometry = mesh)))
}
