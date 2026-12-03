## R's values of the marginal mapper's functions (pnorm, qexp, dnorm,
## dexp, exp) at the field states of bru_weights_marginal's capture.
dir <- commandArgs(TRUE)[1]   # capture.R's directory for bru_weights_marginal
cap <- jsonlite::read_json(file.path(dir, "bru_weights_marginal-capture.json"))
unhex <- function(v) as.numeric(unlist(v))   # R parses "0x1.8p+1"
hex <- function(x) sprintf("%a", x)
out <- lapply(cap$states, function(s) {
    z <- unhex(s$field)
    up <- z >= 0
    pn <- ifelse(up, pnorm(z, lower.tail = FALSE, log.p = TRUE), pnorm(z, lower.tail = TRUE, log.p = TRUE))
    val <- ifelse(up, qexp(pn, rate = 1, lower.tail = FALSE, log.p = TRUE), qexp(pn, rate = 1, lower.tail = TRUE, log.p = TRUE))
    dn <- dnorm(z, log = TRUE)
    ld <- dexp(val, rate = 1, log = TRUE)
    der <- exp(dn - ld)
    list(z = hex(z), pn = hex(pn), val = hex(val), dn = hex(dn), ld = hex(ld), der = hex(der))
})
jsonlite::write_json(out, file.path(dir, "marginal_r.json"), auto_unbox = TRUE)
