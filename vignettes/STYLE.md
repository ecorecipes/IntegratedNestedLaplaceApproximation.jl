# Vignette style guide (IntegratedNestedLaplaceApproximation.jl)

The vignettes follow the house style of the other ecorecipes packages, chiefly
[GAM.jl](https://github.com/ecorecipes/GAM.jl/tree/main/vignettes) and
[IntegralProjectionModels.jl](https://github.com/ecorecipes/IntegralProjectionModels.jl/tree/main/vignettes).
The previous INLA vignettes are not a model for style. Reuse their working
analyses, data and code where useful, but write every vignette afresh in this
style. `44_disease_mapping` is the template: copy its structure, its Setup and
its comparison and parity sections.

## Layout (as GAM.jl)

```
vignettes/
  _quarto.yml  Project.toml  README.md  STYLE.md  references.bib
  _warmup.qmd                  # rendered before the vignettes (see Rendering)
  figures.jl                   # Julia: png_figure(), for maps and heavy plots
  comparison.jl                # Julia: the "Comparison with R-INLA" table
  rinla_builds.R               # R: the forked build, and both builds' results
  export_data.R (data from R packages -> CSV)  generate_data.jl (simulated data, fixed seeds)
  _environment.local           # local paths and variables, not checked in
  NN_topic/
    NN_topic.qmd   NN_topic.md   NN_topic_files/      # Julia vignette and its gfm render
    *.csv                                             # the data, shared by both languages
    R/NN_topic.qmd R/NN_topic.md R/NN_topic_files/    # the same analysis in R
    R/results_official.json R/results_fixes.json      # written by the R vignette (comparison)
```

`Project.toml` lists only what the vignettes use: the package, INLACompatGPL
and its JLL, CSV, DataFrames, Distributions (the priors and proposals of
`AveragedFits` and `MetropolisFits`, in 25 and 78), JSON, LinearAlgebra
(eigenvectors, in 47), Plots, Printf, Proj (coordinate reference systems,
through the package's extension), Random, SparseArrays, SpecialFunctions
(`loggamma`, for a log-density written by hand, in 77), Statistics and
StatsModels (`@formula`, for the submodels of `JointModel`, in 40, 42 and
43). Add a package only when a vignette needs it, and add it to the
`using` lines of `_warmup.qmd` as well.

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

Nothing else: `_quarto.yml` sets the figure formats and the PDFs' code font
(JuliaMono, which has the Greek letters and box-drawing characters that Latin
Modern Mono lacks) for every vignette, and makes long lines of code and
output wrap in the PDFs, marked ↪ (fvextra's `breaklines`), rather than run
off the page.

## Sections: the same headings in Julia and R

1. `## Overview`: what the model is and why one would use it.
   * The model in LaTeX (`$$...$$`).
   * The tutorial or book section the vignette follows, and the data's original
     source, both cited.
   * A small table if it helps, as in GAM.jl.
2. `## Setup`: the `using` or `library` lines.
   * Julia: `include("../figures.jl")` if the vignette has maps or other heavy
     plots (see Figures), with a sentence saying what `png_figure` does.
   * R: after the `library` lines, R-INLA's settings for reproducible results,
     with this sentence: they make R-INLA's results reproducible, since by
     default it runs in parallel and tunes some of its routines by timing
     them, so the last digits vary from run to run, apart from a tuning step
     at start-up that R-INLA always times (rarely, it changes the last digits
     of a fit with many likelihood terms, such as a Cox process).

     ```r
     inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
     ```

     `INLACompat()` assumes `internal.opt = FALSE`: without it, the pilot's
     `INLACompat()` fit and the forked build differed by up to 8.5e-5
     posterior sd. Leave R-INLA's other defaults alone (`cmin`, `strategy`,
     `int.strategy`, ...) unless the source tutorial changes them.

     The chunk that calls `inla.setOption(...)` must never be cached: give
     it `#| cache: false`. The sTiles solver bundled with R-INLA's program
     is past its evaluation period, so R-INLA's default `smtp` stops with
     "sTiles evaluation period has ended"; knitr's cache skips a cached
     setup chunk when the vignette is rendered again, and the fits then
     fail. The final sweep checks every R vignette for this. The Setup
     sentence may add that TAUCS also avoids sTiles' expired evaluation
     licence.
   * Seed R-INLA's samplers, so that the R vignette's numbers do not change
     from render to render:
     * `inla.posterior.sample` needs both `set.seed()` and `seed =` (any
       positive integer): it chooses the integration points with R's random
       numbers (`sample()`) and draws the latent field with the INLA
       program's, which ignore `set.seed` and are random unless given
       `seed =`. Call `set.seed()` immediately before it. The same holds for
       inlabru's `generate` and `predict`, which call it.
     * `inla.hyperpar.sample` has no `seed` argument: it draws with R's
       random numbers, so `set.seed()` before it is enough.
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
8. Julia only: `## Comparison with R-INLA` (see Comparison and parity).
   * One short table: the main posterior means (and sds) and the log marginal
     likelihood.
   * Columns: the Julia fit (default numerics and `INLACompat()`) beside
     R-INLA's official and forked builds, read from `R/results_*.json`.
   * One to three sentences: `INLACompat()` against the forked build, the
     largest official-against-forked differences in a phrase each, and the
     default numerics' marginal likelihood if it differs, pointing to the R
     vignette's parity section and to the docs' "Numerics and parity" page.
9. R only: `## Official and forked R-INLA` (see Comparison and parity).
   * The same fits, run in a child R process with the forked build, which
     carries the fixes of the R-INLA bugs that the Julia package fixes.
   * A table of the differences, each named by its fix in the public list of
     upstream fixes
     (https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
     linked to its branch (`https://github.com/ecorecipes/r-inla/tree/fix/NNN-...`).
     Attribute a difference to a fix only after checking it, e.g. with a build
     of the official program plus that one fix.
   * When the forked build is not available, skip the section with a note.
10. `## Summary`: "In this vignette we:" followed by a numbered list.
11. `## References`: `::: {#refs}` / `:::`.

## Prose

* Plain, explanatory, short paragraphs. Bold a key term at first use. British
  spelling. LaTeX for mathematics. `::: {.callout-note}` for asides.
* The tutorial teaches the method and the package. R-INLA's bugs, builds and
  parity appear only in the comparison and parity sections.
* Every number in the prose matches the rendered output; check them after each
  render.
* Cite generously and accurately with `[@key]`; a prefix ends with a comma
  (`[INLA, @rue2009approximate]`), and a locator follows one
  (`[@moraga2019geospatial, ch. 5]`). Cite:
  * the tutorial or book followed;
  * the data's original source;
  * the methods (INLA itself, the model, the priors, the diagnostics);
  * the software (R-INLA, inlabru, fmesher; Plots.jl in Julia, ggplot2 and sf
    in R).
* Check every entry in `references.bib` against Crossref or the publisher:
  authors, year, title, journal, volume, pages and DOI. Protect case with
  braces (`{INLA}`, `{ggplot2}`), and write `\&` in publishers ("Chapman \&
  Hall/CRC"; "and" would split them). Give an entry whose first author's name
  has a particle `options = {useprefix=true}`, so that citations read "van
  Niekerk et al.".
* Keys are `firstauthorYEARfirstword`, e.g. `rue2009approximate` or
  `riebler2016intuitive`.
* No Unicode in figure captions or headings: write `$\phi$`, not φ. LuaLaTeX
  never settles the labels of a caption with Unicode, and the PDF render ends
  with "maximum number of runs reached". Write such a caption in single quotes,
  where YAML keeps the backslash: `#| fig-cap: 'Posterior density of $\phi$.'`.
  Unicode in code and output is fine.

## Code

* Plain chunks, with labels and `fig-cap` only for figures, and the figure
  options below. Julia uses Plots.jl; R uses ggplot2 with `theme_minimal()`.
  Use the same object names in both languages where sensible.
* The tutorial uses the default numerics in Julia and the official build in R.
  `INLACompat()` appears only in the comparison section.

## Figures

* Simple line plots (densities, effects, ribbons) are SVG in gfm and html and
  vector PDF in pdf. That is the default (`fig-format: svg` in `_quarto.yml`
  for R; Plots.jl's own SVG in Julia): nothing to set.
* Maps and other heavy plots (hundreds of polygons or points) are PNG at 150
  dpi in every format, which keeps them small and readable in the PDF:
  * Julia: wrap the plot in `png_figure` (from `figures.jl`), e.g. return
    `png_figure(plot(...))` from a map helper, or end a cell with
    `png_figure(p)`. A map of `size = (560, 600)` is then about 840 × 900
    pixels. `png_figure` records the resolution in the PNG, so that the image
    keeps its size in inches: 5.6 inches wide in the PDF, as the SVG would
    be, rather than overflowing the page.
  * R: give the chunk
    ```
    #| dev: ragg_png
    #| fig-dpi: 150
    ```
    and, for a map, `fig-width: 5.6` and `fig-height: 6`, as the Julia map.
    `ragg_png` (package ragg) draws the same on every platform.
* Greek letters in R plot text: plotmath, e.g. `labs(x = expression(phi))` or
  `expression(P(theta > 1.2))`. R's PDF device cannot draw a Unicode θ (it
  prints a dot). In Julia, Unicode in labels is fine.
* Colour scales: viridis in both languages, as in the pilot.
* Several Julia maps sharing one colour scale: draw the scale in a panel of
  its own, a `scatter` of two points of size 0 outside its `xlims` and
  `ylims` with `colorbar = true` (as `47_spatial_confounding`), and give
  that panel at least about 130 pixels, such as `widths = [0.28, 0.28, 0.28,
  0.16]` for three maps in a plot 1000 wide. A narrower panel leaves GR an
  invalid viewport: it warns "Rectangle definition is invalid" (outside the
  `.md`) and draws a stray mark at the panel's corner. For a single heatmap,
  `right_margin = 8Plots.mm` keeps the colour bar's tick labels in the
  figure, and a `colorbar_title` would overlap long tick labels: say what
  the colours show in the caption instead.
* Line styles in Julia: dashed (`linestyle = :dash`) rather than dotted. At
  the figures' size GR closes up the dots of `:dot`, which then looks solid in
  the SVG.

## Tables

* Model summaries: print the package's tables (DataFrames) and R's data frames
  as they are. In the PDF a DataFrame wider than the page loses its last
  columns (marked "…"); that is accepted.
* Tables made for the reader, such as the comparison and the parity tables,
  are Markdown, so that every format renders them as tables: `comparison.jl`
  writes Markdown in Julia, `knitr::kable()` in R.

## Comparison and parity

R, in `## Official and forked R-INLA` (as `44_disease_mapping/R`):

```r
source("../../rinla_builds.R")
write_rinla_results(list(model = fit, model2 = fit2), "official")  # R/results_official.json
fork_available <- rinla_fork_available()
str(rinla_build())
```

then a chunk with `#| echo: false` and `#| results: asis` that prints the
callout note when `!fork_available`, and, in chunks with
`#| eval: !expr fork_available`:

```r
forked <- with_rinla_fork(function(data, W) {
    ## a fresh R process with the forked build: define here everything the
    ## fits need (priors, formulas), and pass the data as arguments
    fits <- list(model = inla(...), model2 = inla(...))
    list(fits = fits, build = rinla_build())
}, data = data, W = W)
write_rinla_results(forked$fits, "fixes", info = forked$build)    # R/results_fixes.json
```

`with_rinla_fork()` copies the session's R-INLA options (`num.threads`,
`smtp`, `internal.opt`, `safe`) into the child. The results record each
build's versions (R-INLA, its program's build tag, fmesher, inlabru), never a
path. The differences table follows: official minus forked, the log marginal
likelihoods and the largest differences of the posterior means and sds in
posterior sds, with `knitr::kable()`.

Julia, in `## Comparison with R-INLA`:

```julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, data; ..., numerics = INLACompat())
comparison_table(fit, fit_compat, "model")
```

`"model"` is the fit's name in the list given to `write_rinla_results`. The
table shows "—" for a build whose results are missing.

## Data

A vignette's data are CSV files in its directory, read by both languages.
Declare each in a `README.md` in the vignette's directory (as
`44_disease_mapping/README.md`): its source, its licence, how it is made, and
any attribution its licence asks for. Cite the source in both vignettes.

* Redistributable data (MIT, CC BY, public domain, ...) are checked in.
  Datasets of R packages are exported by `export_data.R`: add an entry named
  after the vignette to its `exports` list (`Rscript export_data.R NN_topic`).
  Simulated data come from `generate_data.jl`, with fixed seeds.
* Data under the GPL, or without a licence for redistribution, are not checked
  in. The R vignette downloads or writes them in its `## Data` section when it
  is rendered (so render it first), and the files are listed, with a comment
  saying why, in a `.gitignore` in the vignette's directory (as
  `02_linear_regression/.gitignore`). The README's table says "written at
  render time".
* Meshes change with the last digits of the coordinates they are built
  from. Round coordinates that both languages build a mesh from (for
  example to 6 decimals), write them to the CSV file, and have the R
  vignette read them back from it rather than use its own copy, so that
  both meshes come from the same doubles (as `54_geostat_binomial` and
  `56_geostat_prediction`).
* R's `read.csv` does not give back every double written with 17
  significant digits on arm64 macOS: its parser accumulates the digits in a
  double there (`long double` is no wider), so 17-digit values can come
  back one ulp off (249 of the 2325 coordinates of `72_lgcp_dual_mesh`'s
  region did), and fmesher then builds another mesh. Values of up to 15
  significant digits, such as coordinates rounded to 6 decimals, come back
  exactly. Julia's parser is exact, so a Julia vignette can read data that
  the R vignette writes with `sprintf("%.17g", x)` (as `72_lgcp_dual_mesh`
  does); R code that needs the same doubles again must keep its own
  in-memory copy, or exchange rounded values.

## Rendering

From `vignettes/`, one render at a time:

1. `_environment.local` (not checked in) sets the variables for R:
   `INLA_FORK_LIB` (the forked build's R libraries, `:`-separated: INLA, and
   fmesher and inlabru if used) and `INLA_FORK_CALL` (the forked program,
   `inla.run`, which is not installed in the library), and `R_LIBS` and
   `INLA_CALL` if R-INLA is not the default installation.
2. Instantiate and warm up, so that no "Precompiling" output reaches a
   vignette. Rendering `_warmup.qmd` loads every package in a Quarto worker,
   which also precompiles the worker's extensions for them, such as
   `QuartoNotebookWorkerPlotsExt`; a plain `julia` warm-up does not.

   ```bash
   julia --project=. -e 'using Pkg; Pkg.instantiate()'
   quarto render _warmup.qmd --output -     # writes nothing to disk
   quarto call engine julia stop
   ```

   Repeat it after the package, Quarto or the environment changes.
3. Render the R vignette first, as it writes the results the Julia vignette
   reads, then the Julia vignette:

   ```bash
   quarto render NN_topic/R/NN_topic.qmd
   quarto render NN_topic/NN_topic.qmd
   quarto call engine julia stop
   ```

   Stop Quarto's Julia server after each Julia render (`quarto call engine
   julia kill` if `stop` refuses). Otherwise it stays up for five minutes and
   the next render reuses it, with the environment (depot, variables) it was
   started with. The server belongs to the user account: two people or
   agents rendering at once on one account share it, so give each its own
   (Quarto keeps it under `$HOME/Library/Caches/quarto/julia` on macOS, so a
   separate `HOME`, with `QUARTO_JULIA` naming the Julia binary). Set
   `GKSwstype=nul` for headless renders: otherwise GR may start its Qt
   viewer for an SVG figure and wait for it for ever.

   Under heavy load the server can take about 50 s to start, while Quarto
   waits about 10 s for it and then fails with "No transport file was
   found". Then start it with the warm-up and keep it: render
   `_warmup.qmd` (without stopping the server), wait until Quarto's
   `julia_transport.txt` exists in the same directory as the server, then
   render the vignette, which reuses the server, and stop the server after
   it.
4. Check the `.md` files: no errors, warnings or "Precompiling" output, and
   every number quoted in the prose. Delete figures that the render no longer
   makes from `*_files/figure-commonmark/`; Quarto leaves them there. The PDF
   should need two or three LuaLaTeX runs. In the R render's log, "The magick
   package is required to crop" a PNG is harmless.
5. Commit the `.qmd`, `.md`, `*_files/figure-commonmark/` and
   `R/results_*.json` files (HTML and PDF renders are not checked in), after
   `julia dev/check_public_refs.jl` from the repository's root.

R-INLA's results repeat from render to render with the settings of the Setup,
as long as the machine is not too busy: its start-up tuning of a few routines
is still timed, and under heavy load it can take another branch, which moved
a hyperparameter's summaries by 4e-5 posterior sd in one render. The
committed renders therefore run both builds' programs through the constant
clock of `test/reference/deterministic` (see `test/reference/README.md`):
`INLA_CALL` and `INLA_FORK_CALL` name a wrapper per build that runs its `inla`
binary with the clock and the build's `libmimalloc` preloaded,

```bash
exec /usr/bin/env DYLD_INSERT_LIBRARIES="<clock>/libfakeclock.dylib:<build>/lib/libmimalloc.dylib" "<build>/bin/inla" "$@"
```

kept as `<wrapper>/bin/inla.run` beside a link to the build's `BUILDINFO`, so
that the results still record the build. `INLACompat()` then reproduces the
forked build bit for bit.
