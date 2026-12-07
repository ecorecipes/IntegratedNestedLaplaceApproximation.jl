# Bivariate meta-analysis of diagnostic test accuracy
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Sensitivity and specificity](#sensitivity-and-specificity)
  - [Between-study variation](#between-study-variation)
- [Summary measures](#summary-measures)
- [Separate priors](#separate-priors)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A study of the accuracy of a diagnostic test classifies patients whose
disease status is known, and reports a $2 \times 2$ table: true and
false positives (TP, FP) and true and false negatives (TN, FN). Its
**sensitivity**, $\text{Se} = \text{TP}/(\text{TP} + \text{FN})$, is the
proportion of diseased patients that the test detects, and its
**specificity**, $\text{Sp} = \text{TN}/(\text{TN} + \text{FP})$, the
proportion of the others that it clears. A meta-analysis pools the
studies of a test. Sensitivity and specificity vary from study to study
and are often negatively correlated, as studies that call more patients
positive gain sensitivity and lose specificity, so the **bivariate
model** analyses the pairs jointly (Reitsma et al. 2005). With binomial
likelihoods it is a generalised linear mixed model (Chu and Cole 2006):
for study $i$ of test $t(i)$,

$$\begin{aligned}
\text{TP}_i &\sim \text{Binomial}(\text{TP}_i + \text{FN}_i, \text{Se}_i), &
\operatorname{logit}(\text{Se}_i) &= \beta_{t(i)} + \nu_i, \\
\text{TN}_i &\sim \text{Binomial}(\text{TN}_i + \text{FP}_i, \text{Sp}_i), &
\operatorname{logit}(\text{Sp}_i) &= \alpha_{t(i)} + \mu_i,
\end{aligned}
\qquad
\begin{pmatrix} \nu_i \\ \mu_i \end{pmatrix} \sim N_2(\mathbf{0}, \mathbf{W}^{-1}).$$

| Term | Meaning |
|:---|:---|
| $\beta_t$, $\alpha_t$ | the logit sensitivity and specificity of test $t$ in an average study |
| $\nu_i$, $\mu_i$ | study $i$’s deviations from them |
| $\mathbf{W}^{-1}$ | their covariance matrix: standard deviations $\sigma_\nu$, $\sigma_\mu$ and correlation $\rho$ |

The vignette follows the R-INLA example of Jamil (2025) and the analysis
of Paul et al. (2010), who fitted the bivariate model with INLA and
compared it with MCMC and maximum likelihood. The data are the
meta-analysis of Scheidler et al. (1997). The model is fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/17_meta_analysis.qmd) fits the same model with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, LinearAlgebra, Plots, Random, Statistics
```

## Data

Scheidler et al. (1997) pooled studies of three imaging methods for
detecting the spread of cervical cancer to the lymph nodes:
lymphangiography (LAG), computed tomography (CT) and magnetic resonance
imaging (MR). R-INLA’s `BivMetaAnalysis` holds 46 of them, 17 of LAG, 19
of CT and 10 of MR (Paul et al. 2010), which `export_data.R` writes as
one $2 \times 2$ table per study:

``` julia
bivmeta = CSV.read("bivmeta.csv", DataFrame)
first(bivmeta, 6)
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | study | test      |    tp |    fn |    tn |    fp |
|----:|------:|:----------|------:|------:|------:|------:|
|     | Int64 | DataStri… | Int64 | Int64 | Int64 | Int64 |
|   1 |     1 | LAG       |    19 |    10 |    81 |     1 |
|   2 |     2 | LAG       |     8 |     2 |    13 |     9 |
|   3 |     3 | LAG       |    41 |    12 |    49 |     1 |
|   4 |     4 | LAG       |     5 |     2 |    18 |     1 |
|   5 |     5 | LAG       |    45 |    32 |   165 |    58 |
|   6 |     6 | LAG       |     8 |     2 |    32 |     6 |

</div>

``` julia
combine(groupby(bivmeta, :test), nrow)
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | test      |  nrow |
|----:|:----------|------:|
|     | DataStri… | Int64 |
|   1 | LAG       |    17 |
|   2 | CT        |    19 |
|   3 | MR        |    10 |

</div>

Each study’s sensitivity and specificity are a point in **ROC space**,
the sensitivity against the false positive rate $1 - \text{Sp}$
(<a href="#fig-studies" class="quarto-xref">Figure 1</a>). The studies
of each test scatter widely, LAG’s towards higher sensitivity and lower
specificity than CT’s and MR’s.

``` julia
tests = ["LAG", "CT", "MR"]
bivmeta.se = bivmeta.tp ./ (bivmeta.tp .+ bivmeta.fn)
bivmeta.fpr = bivmeta.fp ./ (bivmeta.tn .+ bivmeta.fp)
function roc_panel(test; color = :black)
    d = bivmeta[bivmeta.test .== test, :]
    return scatter(d.fpr, d.se; color = color, markerstrokewidth = 0, legend = false, title = test,
                   titlefontsize = 10, xlims = (0, 1), ylims = (0, 1), aspect_ratio = 1,
                   xlabel = "1 - specificity", ylabel = test == "LAG" ? "sensitivity" : "")
end
plot(roc_panel.(tests)...; layout = (1, 3), size = (800, 300))
```

<div id="fig-studies">

![](17_meta_analysis_files/figure-commonmark/fig-studies-output-1.svg)

Figure 1: The sensitivity and false positive rate of each study, by
imaging method.

</div>

## The model

Each study contributes two binomial observations, the true positives of
its diseased patients and the true negatives of the others, so the data
for the model have two rows per study: first the 46 rows of the
diseased, then the 46 of the others. The effects $(\nu_i, \mu_i)$ are
`IID2D` (R-INLA’s `iid2d`) on a vector of 92, whose first half is the
$\nu_i$ and second half the $\mu_i$: its index `id` runs from 1 to 92.
Six indicators of the test and the measure give each test its own
$\beta_t$ and $\alpha_t$, without an intercept:

``` julia
k = nrow(bivmeta)
long = DataFrame(study = repeat(bivmeta.study, 2), test = repeat(bivmeta.test, 2),
                 measure = repeat(["se", "sp"]; inner = k), y = [bivmeta.tp; bivmeta.tn],
                 n = [bivmeta.tp .+ bivmeta.fn; bivmeta.tn .+ bivmeta.fp], id = 1:(2k))
for test in tests, measure in ["se", "sp"]
    long[!, lowercase(test) * "_" * measure] = Int.((long.test .== test) .& (long.measure .== measure))
end
long[[1, 47], :]
```

<div><div style = "float: left;"><span>2×12 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | study | test      | measure |     y |     n |    id | lag_se | lag_sp | ct_se | ct_sp | mr_se | mr_sp |
|----:|------:|:----------|:--------|------:|------:|------:|-------:|-------:|------:|------:|------:|------:|
|     | Int64 | DataStri… | String  | Int64 | Int64 | Int64 |  Int64 |  Int64 | Int64 | Int64 | Int64 | Int64 |
|   1 |     1 | LAG       | se      |    19 |    29 |     1 |      1 |      0 |     0 |     0 |     0 |     0 |
|   2 |     1 | LAG       | sp      |    81 |    82 |    47 |      0 |      1 |     0 |     0 |     0 |     0 |

</div>

The fixed effects have the package’s default prior, R-INLA’s,
$N(0, 1000)$. As in Jamil (2025), the precision matrix $\mathbf{W}$ has
a Wishart prior,

$$\mathbf{W} \sim \text{Wishart}_2(r, \mathbf{R}^{-1}), \qquad r = 4, \qquad
\mathbf{R} = \begin{pmatrix} 1 & 0.1 \\ 0.1 & 2 \end{pmatrix},$$

with density proportional to
$|\mathbf{W}|^{(r - 3)/2} \exp\{-\operatorname{tr}(\mathbf{R}\mathbf{W})/2\}$.
Its mean is $r\mathbf{R}^{-1}$, and that of the covariance matrix
$\mathbf{W}^{-1}$ is $\mathbf{R}/(r - 3) = \mathbf{R}$: a priori, the
logit sensitivities vary between studies with variance about 1, the
logit specificities with variance about 2, and the two are nearly
uncorrelated. The fit reports the posteriors of the two marginal
precisions and of the correlation.

## Fitting the model

`WishartPrior(r, R)` is the prior of `IID2D`, `0 +` drops the intercept,
and `Ntrials` names the column of binomial sizes:

``` julia
wishart = WishartPrior(4, [1.0 0.1; 0.1 2.0])
formula = @inlaformula(y ~ 0 + lag_se + ct_se + mr_se + lag_sp + ct_sp + mr_sp + f(id, IID2D(2k; prior = wishart)))
fit = inla(formula, long; family = Binomial(), Ntrials = :n)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name    mean        sd        0.025quant  0.5quant   0.975quant  mode   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ lag_se   0.804904   0.256871    0.30543    0.802314    1.31921    0.797 ⋯
       2 │ ct_se   -0.0348248  0.252586   -0.535339  -0.033971    0.460685  -0.032
       3 │ mr_se    0.190479   0.33919    -0.480004   0.190922    0.858379   0.191
       4 │ lag_sp   1.59382    0.230461    1.14584    1.59136     2.05577    1.586
       5 │ ct_sp    2.63366    0.258687    2.13056    2.63161     3.14868    2.627 ⋯
       6 │ mr_sp    3.03052    0.342389    2.3643     3.02777     3.71274    3.022
                                                                   2 columns omitted

    Random effect id: 92 nodes

    Hyperparameters:
     Row │ name                            mean       sd        0.025quant  0.5qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for id (component 1)   1.50334   0.549067    0.707341   1.411 ⋯
       2 │ Precision for id (component 2)   1.59308   0.539478    0.785877   1.511
       3 │ Rho1:2 for id                   -0.437185  0.189093   -0.751186  -0.455
                                                                   3 columns omitted

    log marginal likelihood: -254.60232223771018 (integration), -254.60994317696813 (Gaussian)

## Results

### Sensitivity and specificity

The fixed effects are the logit sensitivities and specificities of an
average study; through the inverse logit, they are on the probability
scale:

``` julia
inverse_logit(x) = 1 / (1 + exp(-x))
summaries = map(fit.summary_fixed.name) do name
    p = transform_marginal(inverse_logit, fit.marginals_fixed[name])
    (name = name, mean = mean(p), lower = quantile(p, 0.025), upper = quantile(p, 0.975))
end
DataFrame(summaries)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |     mean |    lower |    upper |
|----:|:-------|---------:|---------:|---------:|
|     | String |  Float64 |  Float64 |  Float64 |
|   1 | lag_se | 0.688393 | 0.575769 |  0.78905 |
|   2 | ct_se  | 0.491436 | 0.369273 | 0.613177 |
|   3 | mr_se  | 0.546204 | 0.382251 | 0.702322 |
|   4 | lag_sp | 0.828711 |  0.75875 |  0.88653 |
|   5 | ct_sp  | 0.931184 | 0.893838 | 0.958857 |
|   6 | mr_sp  | 0.951574 | 0.914064 | 0.976171 |

</div>

LAG detects about 69% of the patients whose lymph nodes are affected, CT
about 49% and MR about 55%; LAG clears about 83% of the others, CT about
93% and MR about 95%. LAG is the most sensitive and the least specific.

### Between-study variation

The precisions are those of the logit sensitivities (component 1) and
specificities (component 2):

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for id (component 1) | 1.50334 | 0.549067 | 0.707341 | 1.41148 | 2.82679 | 1.24466 |
| 2 | Precision for id (component 2) | 1.59308 | 0.539478 | 0.785877 | 1.51101 | 2.87335 | 1.35829 |
| 3 | Rho1:2 for id | -0.437185 | 0.189093 | -0.751186 | -0.455225 | -0.0222265 | -0.496477 |

</div>

The standard deviations of the studies’ logit sensitivities and
specificities are about 0.8 (with a precision near 1.5), so the studies
differ much more than their sampling errors alone would make them. The
correlation, about -0.44 with a 95% interval from -0.75 to -0.02, is
negative, as expected when studies differ in what they call a positive
result.

## Summary measures

Measures of a test’s accuracy that combine its sensitivity and
specificity are functions of $\beta_t$ and $\alpha_t$ jointly, so their
posteriors need joint samples. The **likelihood ratios** say how much a
result changes the odds of disease: the positive one,
$\text{LR}^+ = \text{Se}/(1 - \text{Sp})$, multiplies them after a
positive result, and the negative one,
$\text{LR}^- = (1 - \text{Se})/\text{Sp}$, after a negative result. The
**diagnostic odds ratio** is their ratio,
$\text{DOR} = \text{LR}^+/\text{LR}^-$. `posterior_sample` (R-INLA’s
`inla.posterior.sample`) draws 4000 joint samples of the latent field,
here with a seeded random number generator, and indexing the samples by
a fixed effect’s name gives its draws:

``` julia
samples = posterior_sample(Xoshiro(1), fit, 4000)
effects = reduce(vcat, [samples[name] for name in ["lag_se", "ct_se", "mr_se", "lag_sp", "ct_sp", "mr_sp"]])
se = inverse_logit.(effects[1:3, :])
sp = inverse_logit.(effects[4:6, :])
measures = ["LR+" => se ./ (1 .- sp), "LR-" => (1 .- se) ./ sp, "DOR" => se ./ (1 .- se) .* sp ./ (1 .- sp)]
DataFrame([(measure = name, test = tests[t], mean = mean(m[t, :]), lower = quantile(m[t, :], 0.025),
            upper = quantile(m[t, :], 0.975)) for (name, m) in measures for t in 1:3])
```

<div><div style = "float: left;"><span>9×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | measure | test   |     mean |    lower |    upper |
|----:|:--------|:-------|---------:|---------:|---------:|
|     | String  | String |  Float64 |  Float64 |  Float64 |
|   1 | LR+     | LAG    |  4.15759 |  2.90061 |   5.9681 |
|   2 | LR+     | CT     |  7.51339 |  4.56871 |  11.9321 |
|   3 | LR+     | MR     |  12.3631 |  6.37607 |  22.3487 |
|   4 | LR-     | LAG    | 0.375784 | 0.260786 |  0.50815 |
|   5 | LR-     | CT     |  0.54561 | 0.417901 | 0.674801 |
|   6 | LR-     | MR     | 0.476768 | 0.316021 | 0.643257 |
|   7 | DOR     | LAG    |  11.4904 |  6.36549 |  19.7702 |
|   8 | DOR     | CT     |  14.1418 |  7.31643 |  25.1782 |
|   9 | DOR     | MR     |  27.2216 |  11.2782 |  55.7525 |

</div>

A positive LAG result multiplies the odds of affected lymph nodes by
about 4, a positive CT result by about 7.5 and a positive MR result by
about 12; a negative result divides them by about 1.8 to 2.7. MR has the
largest diagnostic odds ratio, about 27, against about 11.5 for LAG and
14 for CT. The samples also give the posterior probabilities that one
test beats another:

``` julia
dor = last(measures[3])
DataFrame(comparison = ["DOR: MR > LAG", "DOR: MR > CT", "Se: LAG > CT", "Sp: MR > LAG"],
          probability = [mean(dor[3, :] .> dor[1, :]), mean(dor[3, :] .> dor[2, :]), mean(se[1, :] .> se[2, :]),
                         mean(sp[3, :] .> sp[1, :])])
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | comparison     | probability |
|----:|:---------------|------------:|
|     | String         |     Float64 |
|   1 | DOR: MR \> LAG |     0.95275 |
|   2 | DOR: MR \> CT  |     0.88575 |
|   3 | Se: LAG \> CT  |     0.98825 |
|   4 | Sp: MR \> LAG  |     0.99975 |

</div>

MR is probably the best of the three overall, with posterior
probabilities of about 0.95 and 0.9 that its diagnostic odds ratio
exceeds LAG’s and CT’s, but the evidence is not overwhelming. LAG is
almost certainly more sensitive than CT, and less specific than MR.
Scheidler et al. (1997) concluded that the three perform similarly, with
a trend in favour of MR.

<a href="#fig-summary" class="quarto-xref">Figure 2</a> sets the
**summary point** of each test, its posterior mean sensitivity and false
positive rate, among the studies, with a 95% credible region: the
ellipse that holds 95% of a bivariate normal distribution with the mean
and covariance of the samples of $(\beta_t, \alpha_t)$, mapped from the
logit scale to ROC space.

``` julia
angle = range(0, 2π; length = 200)
radius = sqrt(-2 * log(0.05))
panels = map(1:3) do t
    draws = [effects[t, :] effects[t + 3, :]]
    ellipse = mean(draws; dims = 1) .+ radius .* [cos.(angle) sin.(angle)] * cholesky(cov(draws)).U
    p = roc_panel(tests[t]; color = :grey50)
    plot!(p, 1 .- inverse_logit.(ellipse[:, 2]), inverse_logit.(ellipse[:, 1]); color = :black)
    scatter!(p, [1 - mean(sp[t, :])], [mean(se[t, :])]; color = :black, markershape = :xcross, markersize = 6)
end
plot(panels...; layout = (1, 3), size = (800, 300))
```

<div id="fig-summary">

![](17_meta_analysis_files/figure-commonmark/fig-summary-output-1.svg)

Figure 2: The studies (points) and the summary point of each test
(cross) with its 95% credible region (ellipse), in ROC space.

</div>

The regions are small against the scatter of the studies: the summary
points are well determined, but a new study of the same test could
report a sensitivity and specificity far from them, as the between-study
standard deviations show.

## Separate priors

Jamil (2025) first fits the model with a prior for each hyperparameter
rather than the Wishart prior: log-gamma priors with shape 0.25 and rate
0.025 for the two log precisions, and a normal prior with mean 0 and
precision 0.4 for the correlation’s internal value,
$\log\{(1 + \rho)/(1 - \rho)\}$, roughly uniform on $\rho$. R-INLA’s
`iid2d` takes only the Wishart prior, and fits this model as `2diid`,
which its documentation calls obsolete. In the package, the `hyper` of
`IID2D` gives the priors of its hyperparameters in their order, the
precisions’ and then the correlation’s (`GaussianPrior` takes a mean and
a precision):

``` julia
separate = [LogGamma(0.25, 0.025), LogGamma(0.25, 0.025), GaussianPrior(0, 0.4)]
formula_separate = @inlaformula(y ~ 0 + lag_se + ct_se + mr_se + lag_sp + ct_sp + mr_sp +
                                    f(id, IID2D(2k; hyper = separate)))
fit_separate = inla(formula_separate, long; family = Binomial(), Ntrials = :n)
fit_separate.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for id (component 1) | 1.35742 | 0.512802 | 0.625098 | 1.26808 | 2.60204 | 1.10793 |
| 2 | Precision for id (component 2) | 1.64925 | 0.610542 | 0.767374 | 1.54621 | 3.12315 | 1.35937 |
| 3 | Rho1:2 for id | -0.428692 | 0.191893 | -0.74852 | -0.446484 | -0.00903504 | -0.487244 |

</div>

The precisions, with posterior means of about 1.36 and 1.65, and the
correlation, about -0.43 with a 95% interval from -0.75 to -0.01, are
close to their posteriors under the Wishart prior, and the sensitivities
and specificities hardly move: with 46 studies, the data outweigh either
prior.

## Comparison with R-INLA

The [R vignette](R/17_meta_analysis.qmd) fits the model with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here it is also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, long; family = Binomial(), Ntrials = :n, numerics = INLACompat())
comparison_table(fit, fit_compat, "bivmeta")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| lag_se | 0.8049 (0.2569) | 0.80495 (0.2569) | 0.80495 (0.2569) | 0.80495 (0.2569) |
| ct_se | -0.034825 (0.2526) | -0.034824 (0.2526) | -0.034824 (0.2526) | -0.034824 (0.2526) |
| mr_se | 0.19048 (0.3392) | 0.19044 (0.3393) | 0.19044 (0.3393) | 0.19044 (0.3393) |
| lag_sp | 1.5938 (0.2305) | 1.5939 (0.2305) | 1.5939 (0.2305) | 1.5939 (0.2305) |
| ct_sp | 2.6337 (0.2587) | 2.6337 (0.2587) | 2.6337 (0.2587) | 2.6337 (0.2587) |
| mr_sp | 3.0305 (0.3424) | 3.0305 (0.3424) | 3.0305 (0.3424) | 3.0305 (0.3424) |
| Precision for id (component 1) | 1.5033 (0.5491) | 1.504 (0.5494) | 1.504 (0.5494) | 1.504 (0.5494) |
| Precision for id (component 2) | 1.5931 (0.5395) | 1.5936 (0.5395) | 1.5936 (0.5395) | 1.5936 (0.5395) |
| Rho1:2 for id | -0.43718 (0.1891) | -0.43721 (0.189) | -0.43721 (0.189) | -0.43721 (0.189) |
| log marginal likelihood | -254.60 | -255.89 | -255.89 | -255.89 |

`INLACompat()` reproduces the forked build’s fit bit for bit. It follows
R-INLA’s `iid2d`, whose only prior is the Wishart prior, and so does not
fit the model with separate priors. The official build differs from the
forked one by at most 2e-5 posterior standard deviations, through a fix
that the R vignette’s section “Official and forked R-INLA” names. The
default numerics differ from R-INLA by less than 0.02 posterior standard
deviations, under either prior (R-INLA’s `2diid` for separate priors).
Their log marginal likelihoods are 1.3 above R-INLA’s, as R-INLA’s
estimate includes an offset that depends on its integration design (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read 46 studies of three imaging tests as $2 \times 2$ tables, and
    drew them in ROC space.
2.  Fitted the bivariate binomial model of sensitivity and specificity,
    with correlated study effects (`IID2D`) under a Wishart prior and a
    sensitivity and specificity for each test.
3.  Summarised each test’s sensitivity and specificity, and the
    between-study standard deviations and correlation.
4.  Derived likelihood ratios, diagnostic odds ratios, comparisons of
    the tests and credible regions of their summary points from joint
    posterior samples.
5.  Fitted the model with a prior for each hyperparameter (R-INLA’s
    `2diid`).
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-chu2006bivariate" class="csl-entry">

Chu, Haitao, and Stephen R. Cole. 2006. “Bivariate Meta-Analysis of
Sensitivity and Specificity with Sparse Data: A Generalized Linear Mixed
Model Approach.” *Journal of Clinical Epidemiology* 59 (12): 1331–32.
<https://doi.org/10.1016/j.jclinepi.2006.06.011>.

</div>

<div id="ref-frost2026inlacompatgpl" class="csl-entry">

Frost, Simon. 2026a. *<span class="nocase">INLACompatGPL.jl</span>:
GPL-Licensed Companion of
<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
R-INLA’s GSL, Rmath and Inlabru Code for INLACompat*.
<https://github.com/ecorecipes/INLACompatGPL.jl>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026b.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-jamil2025bivariate" class="csl-entry">

Jamil, Haziq. 2025. *Bivariate Meta-Analysis of Sensitivity and
Specificity*. R-INLA examples.
<https://www.r-inla.org/examples/bivariate-meta/bivariate-meta/bivmeta.html>.

</div>

<div id="ref-paul2010bayesian" class="csl-entry">

Paul, M., A. Riebler, L. M. Bachmann, H. Rue, and L. Held. 2010.
“Bayesian Bivariate Meta-Analysis of Diagnostic Test Studies Using
Integrated Nested Laplace Approximations.” *Statistics in Medicine* 29
(12): 1325–39. <https://doi.org/10.1002/sim.3858>.

</div>

<div id="ref-reitsma2005bivariate" class="csl-entry">

Reitsma, Johannes B., Afina S. Glas, Anne W. S. Rutjes, Rob J. P. M.
Scholten, Patrick M. Bossuyt, and Aeilko H. Zwinderman. 2005. “Bivariate
Analysis of Sensitivity and Specificity Produces Informative Summary
Measures in Diagnostic Reviews.” *Journal of Clinical Epidemiology* 58
(10): 982–90. <https://doi.org/10.1016/j.jclinepi.2005.02.022>.

</div>

<div id="ref-rue2026inla" class="csl-entry">

Rue, Håvard, Finn Lindgren, Esmail Abdul Fattah, Elias Teixeira
Krainski, and Sara Martino. 2026. *INLA: Full Bayesian Analysis of
Latent Gaussian Models Using Integrated Nested Laplace Approximations*.
<https://www.r-inla.org>.

</div>

<div id="ref-rue2009approximate" class="csl-entry">

Rue, Håvard, Sara Martino, and Nicolas Chopin. 2009. “Approximate
Bayesian Inference for Latent Gaussian Models by Using Integrated Nested
Laplace Approximations.” *Journal of the Royal Statistical Society
Series B: Statistical Methodology* 71 (2): 319–92.
<https://doi.org/10.1111/j.1467-9868.2008.00700.x>.

</div>

<div id="ref-rue2017bayesian" class="csl-entry">

Rue, Håvard, Andrea Riebler, Sigrunn H. Sørbye, Janine B. Illian, Daniel
P. Simpson, and Finn K. Lindgren. 2017. “Bayesian Computing with INLA: A
Review.” *Annual Review of Statistics and Its Application* 4 (1):
395–421. <https://doi.org/10.1146/annurev-statistics-060116-054045>.

</div>

<div id="ref-scheidler1997radiological" class="csl-entry">

Scheidler, Juergen, H. Hricak, K. K. Yu, L. Subak, and M. R. Segal.
1997. “Radiological Evaluation of Lymph Node Metastases in Patients with
Cervical Cancer: A Meta-Analysis.” *JAMA* 278 (13): 1096–101.
<https://doi.org/10.1001/jama.1997.03550130070040>.

</div>

</div>
