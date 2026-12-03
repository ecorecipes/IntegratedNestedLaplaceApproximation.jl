## The data of the vignette: the data frames larynx and bmt, which the R
## companion uses, written to the CSV files that the Julia vignette reads.
## Neither may be checked in here (see README.md), so both are downloaded,
## at fixed versions, and the CSV files are not checked in:
## * larynx.csv: from brinla, the R package of Faraway, Wang and Yue (2018),
##   Bayesian Regression Modeling with INLA (GPL), from the book's repository;
## * bmt.csv: from the R package smcure 2.2 (GPL-2), from the GitHub mirror
##   of CRAN.
## The R companion runs this script when rendered; to run it by hand, from
## this directory:
##   Rscript data.R
brinla_commit <- "80c4ea33c4319f194d9212e8b9dfde34396be662"

## The dataset `name` saved in <name>.rda at `url`, downloaded once.
rda_data <- function(name, url) {
    file <- paste0(name, ".rda")
    if (!file.exists(file)) download.file(url, file, mode = "wb", quiet = TRUE)
    e <- new.env()
    load(file, envir = e)
    get(name, envir = e)
}

## Doubles with 17 significant digits, which a correctly rounded reader (such
## as Julia's) reads back exactly. R's reader is not correctly rounded, so the
## R companion uses the data frames themselves rather than the CSV files.
exact <- function(df) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    df
}
out <- function(df, file) write.csv(exact(df), file, row.names = FALSE, quote = FALSE)

## Survival times (years) of 90 men with cancer of the larynx, censored when
## delta = 0, with the stage of the disease, the age and the year of
## diagnosis, and the age and year standardised (mean 0, sd 1), as in
## Alvares et al. (2024).
larynx <- rda_data("larynx", sprintf("https://raw.githubusercontent.com/julianfaraway/brinla/%s/data/larynx.rda",
                                     brinla_commit))
larynx$age_std <- as.numeric(scale(larynx$age))
larynx$diagyr_std <- as.numeric(scale(larynx$diagyr))
out(larynx, "larynx.csv")

## Times (days) to death or relapse of 91 patients after a bone marrow
## transplant, censored when Status = 0, by treatment (TRT: 1 autologous,
## 0 allogeneic).
bmt <- rda_data("bmt", "https://raw.githubusercontent.com/cran/smcure/2.2/data/bmt.rda")
out(bmt, "bmt.csv")
