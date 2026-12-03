## R-INLA's likelihood and link names, for rinla_family and rinla_link: the
## names of inla.models()$likelihood and inla.models()$link, with each
## likelihood's links, status and hyperparameters (names, output names and
## initial values) and each link's hyperparameters. Written to the golden
## rinla_names.
##
##   Rscript test/reference/R/rinla_names.R
source(file.path("test", "reference", "R", "golden_io.R"))

models <- INLA::inla.models()

hyper_list <- function(hyper) {
    if (is.null(hyper) || length(hyper) == 0) return(list())
    lapply(hyper, function(h) list(
        name = h$name, short_name = h$short.name,
        output_name = if (is.null(h$output.name)) "" else h$output.name,
        output_name_intern = if (is.null(h$output.name.intern)) "" else h$output.name.intern,
        initial = h$initial, fixed = h$fixed,
        prior = if (is.null(h$prior)) "" else h$prior))
}

likelihoods <- lapply(models$likelihood, function(m) list(
    link = if (is.null(m$link)) character(0) else m$link,
    status = if (is.null(m$status)) "" else m$status,
    survival = isTRUE(m$survival), discrete = isTRUE(m$discrete),
    hyper = hyper_list(m$hyper)))

links <- lapply(models$link, function(m) list(
    status = if (is.null(m$status)) "" else m$status,
    hyper = hyper_list(m$hyper)))

write_golden("rinla_names",
             inputs = list(),
             output = list(likelihood_names = names(models$likelihood), link_names = names(models$link),
                           likelihood = likelihoods, link = links),
             description = "names(inla.models()$likelihood) and names(inla.models()$link), with links, status and hyperparameters")
