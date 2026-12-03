## The data of the vignette, from brinla, the R package of Faraway, Wang and
## Yue (2018), Bayesian Regression Modeling with INLA. brinla's licence (GPL)
## does not allow the data to be checked in here, so this script downloads
## them from the book's repository, at a fixed commit, and makes the data
## frames usair and nz, which the R companion uses, and writes them to the CSV
## files that the Julia vignette reads (not checked in; see README.md). The R
## companion runs it when rendered; to run it by hand, from this directory:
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

## US air pollution in 41 cities: the city names are the row names.
usair <- brinla_data("usair")
usair <- cbind(city = rownames(usair), usair)
rownames(usair) <- NULL
write.csv(exact(usair), "usair.csv", row.names = FALSE, quote = FALSE)

## New Zealand unemployment, quarterly: a time index and the adult rate
## centred on its mean.
nz <- brinla_data("nzunemploy")
nz$time <- seq_len(nrow(nz))
nz$centeredadult <- nz$adult - mean(nz$adult)
write.csv(exact(nz), "nzunemploy.csv", row.names = FALSE, quote = FALSE)
