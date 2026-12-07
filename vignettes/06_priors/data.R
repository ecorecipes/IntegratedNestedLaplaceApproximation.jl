## The data of the vignette, from brinla, the R package of Wang, Yue and
## Faraway (2018), Bayesian Regression Modeling with INLA. brinla's licence
## (GPL) does not allow the data to be checked in here, so this script
## downloads them from the book's repository, at a fixed commit, makes the
## data frame reeds, which the R vignette uses, and writes it to the CSV file
## that the Julia vignette reads (not checked in; see README.md). The R
## vignette runs it when rendered; to run it by hand, from this directory:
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
## R vignette uses the data frame itself rather than the CSV file.
exact <- function(df) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    df
}

## Nitrogen content (%) of reeds at three sites.
reeds <- brinla_data("reeds")
write.csv(exact(reeds), "reeds.csv", row.names = FALSE, quote = FALSE)
