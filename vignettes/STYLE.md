# Vignette style guide (IntegratedNestedLaplaceApproximation.jl)

The vignettes follow the house style of the other ecorecipes packages, chiefly
[GAM.jl](https://github.com/ecorecipes/GAM.jl/tree/main/vignettes) and
[IntegralProjectionModels.jl](https://github.com/ecorecipes/IntegralProjectionModels.jl/tree/main/vignettes).
The existing INLA vignettes are not a model for style. Reuse their working
analyses, data and code where useful, but write every vignette afresh in this
style.

## Layout (as GAM.jl)

```
vignettes/
  _quarto.yml  Project.toml  README.md  references.bib
  export_data.R (data from R packages -> CSV)  generate_data.jl (simulated data, fixed seeds)
  NN_topic/
    NN_topic.qmd   NN_topic.md   NN_topic_files/      # Julia vignette and its gfm render
    *.csv                                             # the data, shared by both languages
    R/NN_topic.qmd R/NN_topic.md R/NN_topic_files/    # the same analysis in R
    R/results_official.json R/results_fixes.json      # written by the R vignette (comparison)
```

## Front matter (both languages)

```yaml
---
title: "..."
author: "Simon Frost"
format:
  html:
    code-fold: false
    toc: true
  gfm:
    toc: true
  pdf:
    toc: true
engine: julia            # Julia vignettes only
bibliography: ../references.bib     # R vignettes: ../../references.bib
---
```

## Sections: the same headings in Julia and R

1. `## Overview`: what the model is and why one would use it.
   * The model in LaTeX (`$$...$$`).
   * The tutorial or book section the vignette follows, and the data's original
     source, both cited.
   * A small table if it helps, as in GAM.jl.
2. `## Setup`: the `using` or `library` lines.
3. `## Data`: load the CSV (`CSV.read("data.csv", DataFrame)` or
   `read.csv("../data.csv")`), describe the variables, and perhaps show a first
   plot.
4. `## The model`: the likelihood, latent effects and priors, with equations.
   Cite the model's paper and the priors' (e.g. PC priors).
5. `## Fitting the model`: the call, then print the fit.
6. `## Results`: `###` subsections for the fixed effects, hyperparameters,
   random effects and fitted values, with figures and a short interpretation.
7. Topic sections, as the source tutorial has them: prediction, model
   comparison, checking, and so on.
8. Julia only: `## Comparison with R-INLA`.
   * One short table: the main posterior means (and sds) and the log marginal
     likelihood.
   * Columns: the Julia fit (default numerics and `INLACompat()`) beside
     R-INLA's official and forked builds, read from `R/results_*.json`.
   * One or two sentences, pointing to the R vignette's parity section for
     official against forked.
9. R only: `## Official and forked R-INLA`.
   * The same fits, run in a child R process with the forked build, which
     carries the fixes of the R-INLA bugs that the Julia package fixes.
   * A table of the differences, each named by its fix in the public list of
     upstream fixes
     (https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/).
   * When the forked build is not available, skip the section with a note. An
     environment variable names the forked build's R library; no private paths.
10. `## Summary`: "In this vignette we:" followed by a numbered list.
11. `## References`: `::: {#refs}` / `:::`.

## Prose

* Plain, explanatory, short paragraphs. Bold a key term at first use. British
  spelling. LaTeX for mathematics. `::: {.callout-note}` for asides.
* The tutorial teaches the method and the package. R-INLA's bugs, builds and
  parity appear only in the comparison and parity sections.
* Cite generously and accurately with `[@key]`:
  * the tutorial or book followed;
  * the data's original source;
  * the methods (INLA itself, the model, the priors, the diagnostics);
  * the software (R-INLA, inlabru, fmesher).
* Check every entry in `references.bib` against Crossref or the publisher:
  authors, year, title, journal, volume, pages and DOI.
* Keys are `firstauthorYEARfirstword`, e.g. `rue2009approximate` or
  `riebler2016intuitive`.

## Code

* Plain chunks, with labels and `fig-cap` only for figures. Julia uses
  Plots.jl; R uses ggplot2 with `theme_minimal()`. Use the same object names in
  both languages where sensible.
* The tutorial uses the default numerics in Julia and the official build in R.
  `INLACompat()` appears only in the comparison section.
* Warm Julia's precompilation before rendering, so that no "Precompiling"
  output lands in a render; GAM.jl's README explains why.
