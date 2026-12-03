## The data of the vignette: the data frames reeds, reading, ohio and
## nitrofen, which the R companion uses, written to the CSV files that the
## Julia vignette reads.
##
## nitrofen.csv (checked in) comes from the boot package, which is
## distributed with R under the licence "Unlimited". reeds.csv, reading.csv
## and ohio.csv come from brinla, the R package of Faraway, Wang and Yue
## (2018), Bayesian Regression Modeling with INLA, whose licence (GPL) does
## not allow them to be checked in here: they are downloaded from the book's
## repository, at a fixed commit, and are not checked in (see README.md).
## The R companion runs this script when rendered; to run it by hand, from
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
out <- function(df, file) write.csv(exact(df), file, row.names = FALSE, quote = FALSE)

## Nitrogen content (%) of reeds at three sites.
reeds <- brinla_data("reeds")
out(reeds, "reeds.csv")

## Reading scores of 89 children at ages 6.5, 8.5 and 10.5, with the age
## centred at 8.5 and the children numbered 1 to 89.
reading <- brinla_data("reading")
reading$id <- as.integer(reading$id)
reading$cagegrp <- reading$agegrp - 8.5
out(reading, "reading.csv")

## Wheeze (resp) of 537 children at ages 7 to 10 (age -2 to 1), by maternal
## smoking: obst numbers the four visits and repl the children (1 to 537).
ohio <- brinla_data("ohio")
ohio$obst <- ohio$age + 3
ohio$repl <- ohio$id + 1
out(ohio, "ohio.csv")

## Numbers of live offspring of 50 water fleas (Ceriodaphnia dubia) in three
## broods, at five concentrations of the herbicide nitrofen (Bailer and
## Oris, 1994): one row per flea (id) and brood, with the concentration
## scaled by 300 as in the book.
e <- new.env()
data("nitrofen", package = "boot", envir = e)
wide <- e$nitrofen
nitrofen <- data.frame(id = rep(seq_len(nrow(wide)), each = 3), conc = rep(wide$conc, each = 3),
                       brood = rep(1:3, nrow(wide)),
                       live = as.vector(t(as.matrix(wide[, c("brood1", "brood2", "brood3")]))))
nitrofen$sconc <- nitrofen$conc / 300
out(nitrofen, "nitrofen.csv")
