## The data of the vignette, from brinla, the R package of Faraway, Wang and
## Yue (2018), Bayesian Regression Modeling with INLA. brinla's licence (GPL)
## does not allow the data to be checked in here, so this script downloads
## them from the book's repository, at a fixed commit, and makes the data
## frames fossil and larynx, which the R companion uses, and writes them to
## the CSV files that the Julia vignette reads (not checked in; see
## README.md). The R companion runs it when rendered; to run it by hand, from
## this directory:
##   Rscript data.R
brinla_commit <- "80c4ea33c4319f194d9212e8b9dfde34396be662"

## A brinla dataset, downloaded once into <name>.rda.
brinla_data <- function(name) {
    file <- paste0(name, ".rda")
    if (!file.exists(file)) {
        url <- sprintf("https://raw.githubusercontent.com/julianfaraway/brinla/%s/data/%s.rda", brinla_commit, name)
        download.file(url, file, mode = "wb", quiet = TRUE)
    }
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

## Strontium isotope ratios sr of 106 fossil shells against their age
## (millions of years), with y = 100 (sr - 0.7), the ratio rescaled as in
## the book.
fossil <- brinla_data("fossil")
fossil$y <- (fossil$sr - 0.7) * 100
write.csv(exact(fossil), "fossil.csv", row.names = FALSE, quote = FALSE)

## Survival times (years) of 90 men with cancer of the larynx, censored when
## delta = 0, with the stage of the disease, the age and the year of
## diagnosis.
larynx <- brinla_data("larynx")
write.csv(exact(larynx), "larynx.csv", row.names = FALSE, quote = FALSE)
