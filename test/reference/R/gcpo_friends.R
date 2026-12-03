## GCPO with friends at the default level sets (num.level.sets = -1), for
## test/criteria/test_criteria.jl (deterministic, TAUCS): R-INLA then turns
## each row's friends into its group, the row itself included
## (rinla/R/sections.R), and the program computes GCPO for those groups.
## Here a row's friends are its neighbours in time, but row 10's (none) and
## row 12's (unsorted, repeated and itself); row 7 has no response.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261203)
n <- 24
d <- data.frame(t = 1:n, x = round(rnorm(n), 4))
d$y <- rpois(n, exp(0.5 + 0.4 * d$x + cos(d$t / 4)))
d$y[7] <- NA
friends <- lapply(1:n, function(i) setdiff(max(1, i - 1):min(n, i + 1), i))
friends[[10]] <- integer(0)
friends[[12]] <- c(14, 12, 13, 14)
r <- golden_inla(y ~ 1 + x + f(t, model = "rw1"), family = "poisson", data = d,
                 control.compute = list(cpo = TRUE, control.gcpo = list(enable = TRUE, friends = friends)))
write_golden("gcpo_friends",
             inputs = list(data = as.list(d), formula = "y ~ 1 + x + f(t, model = \"rw1\")", family = "poisson",
                           friends = lapply(friends, as.integer)),
             output = golden_extract(r),
             description = "Poisson, rw1; GCPO with friends at the default num.level.sets, which become the groups")
