# Scaling intrinsic GMRFs and their priors
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The generalised variance](#the-generalised-variance)
  - [What a prior on the precision
    means](#what-a-prior-on-the-precision-means)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The estimated functions](#the-estimated-functions)
  - [The standard deviation of the random
    walk](#the-standard-deviation-of-the-random-walk)
- [Several random effects](#several-random-effects)
  - [Sensitivity to the prior](#sensitivity-to-the-prior)
  - [Penalised complexity priors](#penalised-complexity-priors)
- [A user’s structure matrix](#a-users-structure-matrix)
- [Disconnected graphs](#disconnected-graphs)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Random walks of first and second order and the Besag model of areal data
are **intrinsic Gaussian Markov random fields** (IGMRFs) (Rue and Held
2005). Their density is improper,

$$\pi(\mathbf{x} \mid \tau) \propto \tau^{(n-k)/2} \exp\left(-\frac{\tau}{2}\, \mathbf{x}^\top \mathbf{R}\, \mathbf{x}\right),$$

where the structure matrix $\mathbf{R}$, of rank $n-k$, encodes the
neighbourhood of the model, and $\tau$ is a precision. A random walk of
first order penalises deviations from a constant, one of second order
deviations from a line. Under constraints that remove the null space of
$\mathbf{R}$ (a sum to zero, and no linear trend for the second order),
the marginal variances are $\sigma^2(x_i) = (\mathbf{R}^{-})_{ii}/\tau$,
where $\mathbf{R}^-$ is a generalised inverse. They depend on the model,
its graph and, for a random walk, the spacing of its positions, so that
a prior on $\tau$ means something different for each. The **generalised
variance** is their geometric mean at $\tau = 1$,

$$\sigma^2_{\mathrm{GV}} = \exp\left\{\frac{1}{n} \sum_{i=1}^n \log (\mathbf{R}^{-})_{ii}\right\},$$

and **scaling** a model replaces $\mathbf{R}$ by
$\sigma^2_{\mathrm{GV}}\, \mathbf{R}$, whose generalised variance is 1
(Sørbye and Rue 2014). Then $1/\sqrt{\tau}$ is the typical marginal
standard deviation of every scaled model, and the same prior on $\tau$
means the same for all of them.

| Term | Meaning |
|:---|:---|
| $\mathbf{R}$ | the structure matrix of an IGMRF, of rank $n - k$ |
| $\tau$ | the precision |
| $\sigma^2(x_i)$ | the marginal variance of $x_i$, under the constraints |
| $\sigma^2_{\mathrm{GV}}$ | the generalised variance, the geometric mean of the $\sigma^2(x_i)$ at $\tau = 1$ |
| $U$, $\alpha$ | an upper limit of the typical marginal standard deviation, exceeded with prior probability $\alpha$ |

The vignette follows R-INLA’s vignette “Scaling IGMRF-models in R-INLA”
(Sørbye 2023), on a simulated function and on the rents of flats in
Munich (Rue and Held 2005; Fahrmeir et al. 2013), with Gómez-Rubio
(2020, sec. 3.5.4, §5.6). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/07_scaling_igmrf.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, SparseArrays, Statistics
```

## Data

The first data set is simulated, as in Sørbye (2023): the function
$f(x) = x/101 + \sin(2\pi x/101) - 0.5$ at $x = 0, 1, \ldots, 100$,
observed with Gaussian noise of standard deviation 0.5. The vignettes’
`generate_data.jl` writes it, with a fixed seed:

``` julia
smooth = CSV.read("smooth.csv", DataFrame)
first(smooth, 3)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     x |         f |       y |
|----:|------:|----------:|--------:|
|     | Int64 |   Float64 | Float64 |
|   1 |     0 |      -0.5 |   -1.67 |
|   2 |     1 | -0.427929 | -0.9093 |
|   3 |     2 | -0.356099 | -0.2311 |

</div>

The second has the rents, in euros per square metre, of 2035 flats in
Munich in 1999, with the flats’ floor space (`floor_size`, square
metres), year of construction (`year`), district (`location`, one of
380), indicators of a good and of the best residential areas
(`Gute_Wohnlage`, `Beste_Wohnlage`), of no hot water (`Keine_Wwv`), no
central heating (`Keine_Zh`), no tiles in the bathroom (`Kein_Badkach`),
a special bathroom (`Besond_Bad`) and an upmarket kitchen
(`Gehobene_Kueche`), and of the number of rooms (`zim1` to `zim6`) (Rue
and Held 2005, sec. 4.2.2; Fahrmeir et al. 2013). R-INLA distributes the
data as `Munich`, with the neighbours of the districts in
`demodata/munich.graph`. The vignettes’ `export_data.R` exports both,
with underscores for the dots of R-INLA’s names, so that both languages
use the same names:

``` julia
munich = CSV.read("munich.csv", DataFrame)
munich_graph = CSV.read("munich_graph.csv", DataFrame)
(flats = nrow(munich), districts = 380, neighbouring_pairs = nrow(munich_graph))
```

    (flats = 2035, districts = 380, neighbouring_pairs = 867)

## The generalised variance

A random walk at positions $s_1 < \cdots < s_n$, with spacings
$\delta_k = s_{k+1} - s_k$, has the structure matrix
$\mathbf{R} = \sum_k \delta_k^{-1} \mathbf{d}_k \mathbf{d}_k^\top$ with
$\mathbf{d}_k = \mathbf{e}_{k+1} - \mathbf{e}_k$ (first order), or
$\mathbf{R} = \sum_k 2(\delta_{k-1} + \delta_k)^{-1} \mathbf{d}_k \mathbf{d}_k^\top$
with
$\mathbf{d}_k = \mathbf{e}_{k-1}/\delta_{k-1} - (1/\delta_{k-1} + 1/\delta_k)\mathbf{e}_k + \mathbf{e}_{k+1}/\delta_k$
(second order), where $\mathbf{e}_k$ is the $k$th unit vector (Lindgren
and Rue 2008):

``` julia
function rw1_structure(s)
    n = length(s)
    D = spdiagm(n - 1, n, 0 => -ones(n - 1), 1 => ones(n - 1))
    return D' * spdiagm(0 => 1 ./ diff(s)) * D
end
function rw2_structure(s)
    n = length(s)
    d = diff(s)
    a, b = d[1:(n - 2)], d[2:(n - 1)]
    D = spdiagm(n - 2, n, 0 => 1 ./ a, 1 => -(1 ./ a .+ 1 ./ b), 2 => 1 ./ b)
    return D' * spdiagm(0 => 2 ./ (a .+ b)) * D
end
```

    rw2_structure (generic function with 1 method)

`scale_model` (R-INLA’s `inla.scale.model`) scales a structure matrix,
given constraints that remove its null space, and `scale_model_internal`
returns the marginal variances of the scaled model too. As the scaled
matrix is $\sigma^2_{\mathrm{GV}}\mathbf{R}$, the ratio of any of its
entries to $\mathbf{R}$’s is the generalised variance:

``` julia
function generalised_variance(R, A)
    scaled = scale_model_internal(R; constr = (A = A, e = zeros(size(A, 1))))
    gv = scaled.Q[1, 1] / R[1, 1]
    return (gv = gv, sd = sqrt.(scaled.var .* gv))
end
s = 1:100
rw1 = generalised_variance(rw1_structure(s), ones(1, 100))
rw2 = generalised_variance(rw2_structure(s), [ones(1, 100); collect(s)'])
(rw1 = rw1.gv, rw2 = rw2.gv)
```

    (rw1 = 15.114763943396468, rw2 = 1713.1533808515135)

At $\tau = 1$ the typical variance of a random walk of second order on
100 nodes is over a hundred times that of one of first order, and both
vary along the walk:

``` julia
points = (color = :black, markersize = 2, xlabel = "node", legend = false, titlefontsize = 10)
plot(scatter(s, rw1.sd; title = "first order", ylabel = "marginal standard deviation", points...),
     scatter(s, rw2.sd; title = "second order", points...); layout = (1, 2), size = (700, 300))
```

<div id="fig-marginal-sd">

![](07_scaling_igmrf_files/figure-commonmark/fig-marginal-sd-output-1.svg)

Figure 1: Marginal standard deviations of random walks of first and
second order on 100 nodes, at precision 1.

</div>

A random walk of second order with spacing $h$ has the structure matrix
$\mathbf{R}/h^3$, so that its generalised variance is $h^3$ times that
at unit spacing.

### What a prior on the precision means

Through the generalised variance, a prior on $\tau$ is a prior on the
typical marginal standard deviation, $\sigma_{\mathrm{GV}}/\sqrt{\tau}$
(Sørbye and Rue 2014). An upper limit $U$ that it exceeds with a small
probability $\alpha$,
$P(\sigma_{\mathrm{GV}}/\sqrt{\tau} > U) = \alpha$, summarises the
prior. For R-INLA’s default, a gamma prior on $\tau$ with shape $a = 1$
and rate $b = 5 \times 10^{-5}$, $b\tau$ is gamma with shape $a$ and
rate 1, so that
$U = \sigma_{\mathrm{GV}} \sqrt{b / F^{-1}(\alpha; a, 1)}$, where
$F^{-1}$ is the gamma quantile function. With $\alpha = 0.001$, for a
scaled model ($\sigma_{\mathrm{GV}} = 1$) and for unscaled random walks
of second order on the 101 points of the simulated data, at spacings
0.01, 1 and 10:

``` julia
upper_limit(gv; a = 1, b = 5e-5, alpha = 0.001) = sqrt(gv * b / quantile(Gamma(a, 1), alpha))
spacings = ["0.01" => 0.01, "1" => 1.0, "10" => 10.0]
gv_smooth = [generalised_variance(rw2_structure(smooth.x .* h), [ones(1, 101); (smooth.x .* h)'])[:gv]
             for (_, h) in spacings]
DataFrame(model = ["scaled"; "unscaled, spacing " .* first.(spacings)], U = upper_limit.([1; gv_smooth]))
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                  |          U |
|----:|:-----------------------|-----------:|
|     | String                 |    Float64 |
|   1 | scaled                 |   0.223551 |
|   2 | unscaled, spacing 0.01 | 0.00939192 |
|   3 | unscaled, spacing 1    |    9.39192 |
|   4 | unscaled, spacing 10   |    296.998 |

</div>

The same prior allows the scaled model a typical deviation from a line
of about 0.22, and the unscaled one anything from about 0.01 to 300,
depending only on the units of $x$.

## The model

The simulated observations are Gaussian, around an intercept plus a
random walk of second order in $x$,

$$y_i = \beta_0 + f(x_i) + \varepsilon_i, \qquad \varepsilon_i \sim N(0, \tau_\varepsilon^{-1}),$$

with R-INLA’s default priors, among them the gamma prior above on the
precision $\tau$ of $f$. The covariate is measured in three units, as
$x$ times 0.01, 1 or 10, and $f$ is scaled (`scale_model = true`) or not
(Sørbye 2023).

## Fitting the model

``` julia
smooth_fits = Dict{String, Any}()
for (label, h) in spacings, scaled in (true, false)
    data = DataFrame(y = smooth.y, x = smooth.x .* h)
    smooth_fits[(scaled ? "scaled_" : "unscaled_") * label] =
        inla(@inlaformula(y ~ 1 + f(x, RW2(; scale_model = scaled))), data; family = Normal())
end
sort(collect(keys(smooth_fits)))
```

    6-element Vector{String}:
     "scaled_0.01"
     "scaled_1"
     "scaled_10"
     "unscaled_0.01"
     "unscaled_1"
     "unscaled_10"

The cell hides a warning: for the unscaled walk at spacing 0.01, the
Laplace approximation failed at two of the 45 points of the integration
design, which the package leaves out. Both are at the edge of the
design, where the precision of $f$ is about $e^{12.7}$ and the posterior
density is about $e^{-12}$ times that at the mode, so that leaving them
out changes nothing visible. There the precision matrix of the latent
field has entries of about $2 \times 10^{12}$, against the data’s
precision of about 2, and its Cholesky factorisation can fail: another
inconvenience of a model whose scale follows the units of its covariate.

## Results

### The estimated functions

``` julia
panels = map(spacings) do (label, h)
    p = scatter(smooth.x, smooth.y; color = :gray70, markersize = 1.5, markerstrokewidth = 0,
                title = "spacing $label")
    plot!(p, smooth.x, smooth.f; color = :gray50, linewidth = 3)
    plot!(p, smooth.x, smooth_fits["scaled_" * label].summary_fitted_values.mean; color = :black)
    plot!(p, smooth.x, smooth_fits["unscaled_" * label].summary_fitted_values.mean; color = :black,
          linestyle = :dash)
end
plot(panels...; layout = (1, 3), legend = false, xlabel = "x", ylabel = "f(x)", titlefontsize = 10,
     size = (800, 300))
```

<div id="fig-smooth">

![](07_scaling_igmrf_files/figure-commonmark/fig-smooth-output-1.svg)

Figure 2: The data (points), the true function (grey), and the posterior
means of the scaled (solid) and unscaled (dashed) random walks, with the
covariate in three units.

</div>

With the scaled model the estimate is the same in every unit. Unscaled,
the same prior allows hardly any deviation from a line when the spacing
is 0.01, and the estimate is a straight line; at spacing 10 it allows
much more, and the estimate follows the noise more closely. The root
mean squared errors of the estimates are 0.11 for the scaled model in
every unit, and 0.45, 0.11 and 0.16 for the unscaled one:

``` julia
fit_names = [prefix * label for (label, _) in spacings for prefix in ("scaled_", "unscaled_")]
DataFrame(fit = fit_names,
          rmse = [sqrt(mean(abs2, smooth_fits[k].summary_fitted_values.mean .- smooth.f)) for k in fit_names])
```

<div><div style = "float: left;"><span>6×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit           |     rmse |
|----:|:--------------|---------:|
|     | String        |  Float64 |
|   1 | scaled_0.01   | 0.110802 |
|   2 | unscaled_0.01 | 0.445497 |
|   3 | scaled_1      | 0.110802 |
|   4 | unscaled_1    | 0.113249 |
|   5 | scaled_10     | 0.110802 |
|   6 | unscaled_10   | 0.157087 |

</div>

### The standard deviation of the random walk

The posterior of the scaled model’s typical marginal standard deviation,
$1/\sqrt{\tau}$, is the same in every unit; that of the unscaled model’s
$1/\sqrt{\tau}$ is not, as its meaning changes with the spacing:

``` julia
function sd_summary(fit, term)
    m = transform_marginal(t -> 1 / sqrt(t), fit.marginals_hyperpar["Precision for $term"])
    return (mean = mean(m), q025 = quantile(m, 0.025), q975 = quantile(m, 0.975))
end
hcat(DataFrame(fit = fit_names), DataFrame([sd_summary(smooth_fits[k], "x") for k in fit_names]))
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit           |       mean |       q025 |       q975 |
|----:|:--------------|-----------:|-----------:|-----------:|
|     | String        |    Float64 |    Float64 |    Float64 |
|   1 | scaled_0.01   |   0.585838 |   0.331815 |   0.982634 |
|   2 | unscaled_0.01 | 0.00986886 |  0.0034197 |   0.025782 |
|   3 | scaled_1      |   0.585838 |   0.331815 |   0.982634 |
|   4 | unscaled_1    |  0.0145385 | 0.00834754 |  0.0241644 |
|   5 | scaled_10     |   0.585838 |   0.331815 |   0.982634 |
|   6 | unscaled_10   | 0.00275186 | 0.00195709 | 0.00382239 |

</div>

## Several random effects

The rents of the flats in Munich depend on several effects modelled by
IGMRFs: a Besag model of the district, and random walks of second order
in the year of construction and in the floor space, with fixed effects
of the other covariates (Rue and Held 2005, sec. 4.2.2; Sørbye 2023):

$$\text{rent}_i = f_1(\text{location}_i) + f_2(\text{year}_i) + f_3(\text{floor\_size}_i) + \mathbf{z}_i^\top\boldsymbol\beta + \varepsilon_i.$$

The rooms’ indicators take the place of an intercept. The fixed effects
have normal priors of precision 1, and the three precisions the same
gamma prior, of shape 1 and rate 0.01, as in the original analyses. The
year’s effect is defined on every year from 1918 to 2001 (`values`), not
only on those in the data. The Besag model takes the adjacency matrix
$\mathbf{W}$ of the districts, and starts its precision’s optimisation
from $\log\tau = 1$, as the original analyses do:

``` julia
W = sparse([munich_graph.i; munich_graph.j], [munich_graph.j; munich_graph.i], 1.0, 380, 380)
function fit_munich(prior; scaled)
    location_model = Besag(W; scale_model = scaled, precision = (prior = prior, initial = 1.0))
    year_model = RW2(; scale_model = scaled, precision = prior)
    floor_model = RW2(; scale_model = scaled, precision = prior)
    formula = @inlaformula(rent ~ 0 + f(location, location_model) + f(year, year_model; values = 1918:2001) +
                                  f(floor_size, floor_model) + Gute_Wohnlage + Beste_Wohnlage + Keine_Wwv + Keine_Zh +
                                  Kein_Badkach + Besond_Bad + Gehobene_Kueche + zim1 + zim2 + zim3 + zim4 + zim5 + zim6)
    return inla(formula, munich; family = Normal(), control_fixed = (prec = 1,))
end
munich_unscaled = fit_munich(LogGamma(1, 0.01); scaled = false)
munich_scaled = fit_munich(LogGamma(1, 0.01); scaled = true)
munich_scaled.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.267091 | 0.00902958 | 0.249746 | 0.266974 | 0.285136 | 0.266786 |
| 2 | Precision for location | 3.93862 | 1.54082 | 1.83157 | 3.63712 | 7.7523 | 3.12234 |
| 3 | Precision for year | 1.33066 | 0.920667 | 0.308418 | 1.098 | 3.72128 | 0.732807 |
| 4 | Precision for floor_size | 0.45489 | 0.340338 | 0.0950179 | 0.365169 | 1.34407 | 0.230762 |

</div>

Unscaled, the three effects have very different generalised variances,
so that one prior implies very different upper limits $U$ of their
typical standard deviations. The Besag model’s structure matrix is
$\mathbf{D} - \mathbf{W}$, with $\mathbf{D}$ the diagonal matrix of the
districts’ numbers of neighbours:

``` julia
R_location = spdiagm(0 => vec(sum(W; dims = 2))) - W
years = 1918:2001
floor_sizes = sort(unique(munich.floor_size))
gv_munich = [generalised_variance(R_location, ones(1, 380)).gv,
             generalised_variance(rw2_structure(years), [ones(1, length(years)); collect(years)']).gv,
             generalised_variance(rw2_structure(floor_sizes), [ones(1, length(floor_sizes)); floor_sizes']).gv]
DataFrame(effect = ["location", "year", "floor_size"], generalised_variance = gv_munich,
          U_unscaled = upper_limit.(gv_munich; b = 0.01), U_scaled = upper_limit(1; b = 0.01))
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | effect     | generalised_variance | U_unscaled | U_scaled |
|----:|:-----------|---------------------:|-----------:|---------:|
|     | String     |              Float64 |    Float64 |  Float64 |
|   1 | location   |             0.750906 |    2.73958 |  3.16149 |
|   2 | year       |              1015.63 |    100.753 |  3.16149 |
|   3 | floor_size |              6782.46 |    260.366 |  3.16149 |

</div>

Scaled, the prior allows each effect a typical standard deviation of up
to about 3.2 euros per square metre (exceeded with probability 0.001).
Unscaled, it allows the Besag model about 2.7, but the random walks of
the year and of the floor space about 100 and over 250, as their
generalised variances are about 1000 and over 6000. The estimated
effects of the year and of the floor space are smoother when the models
are scaled:

``` julia
function effect_panels(fits, labels; styles)
    terms = [("year", "year of construction"), ("floor_size", "floor space (square metres)")]
    panels = map(enumerate(terms)) do (k, (term, title))
        p = plot(; title = title, titlefontsize = 10, legend = k == 1 ? :topleft : false,
                 ylabel = k == 1 ? "effect (euros per square metre)" : "", guidefontsize = 10)
        for (fit, label, style) in zip(fits, labels, styles)
            effect = fit.summary_random[term]
            plot!(p, effect.ID, effect.mean; label = label, style...)
        end
        p
    end
    return plot(panels...; layout = (1, 2), size = (800, 340), left_margin = 4Plots.mm)
end
effect_panels([munich_scaled, munich_unscaled], ["scaled", "unscaled"];
              styles = [(color = :black,), (color = :black, linestyle = :dash)])
```

<div id="fig-munich">

![](07_scaling_igmrf_files/figure-commonmark/fig-munich-output-1.svg)

Figure 3: Posterior means of the effects of the year of construction and
of the floor space on the rent, with scaled (solid) and unscaled
(dashed) models.

</div>

### Sensitivity to the prior

With scaled models one sensitivity analysis covers all three effects:
keep the shape $a = 1$, and choose the rate
$b = U^2 F^{-1}(0.001; 1, 1)$ that gives each upper limit $U$, from
0.001 to 30 (Sørbye 2023):

``` julia
limits = [0.001, 0.1, 10, 30]
sensitivity = [fit_munich(LogGamma(1, U^2 * quantile(Gamma(1, 1), 0.001)); scaled = true) for U in limits]
hcat(DataFrame(U = limits), DataFrame([n => [fit.summary_hyperpar.mean[k] for fit in sensitivity]
                                        for (k, n) in enumerate(munich_scaled.summary_hyperpar.name)]))
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | U | Precision for the Gaussian observations | Precision for location | Precision for year | Precision for floor_size |
|---:|---:|---:|---:|---:|---:|
|  | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | 0.001 | 0.267063 | 3.96383 | 1.33835 | 0.455903 |
| 2 | 0.1 | 0.267063 | 3.96381 | 1.33835 | 0.455902 |
| 3 | 10.0 | 0.267327 | 3.73732 | 1.26653 | 0.446031 |
| 4 | 30.0 | 0.268734 | 2.81728 | 0.91903 | 0.383707 |

</div>

``` julia
effect_panels(sensitivity, ["U = $U" for U in (0.001, 0.1, 10, 30)];
              styles = [(color = c,) for c in palette(:viridis, 5)[1:4]])
```

<div id="fig-sensitivity">

![](07_scaling_igmrf_files/figure-commonmark/fig-sensitivity-output-1.svg)

Figure 4: Posterior means of the effects of the year of construction and
of the floor space, with scaled models and gamma priors of upper limits
U from 0.001 to 30.

</div>

The estimates hardly change, although the upper limits range over more
than four orders of magnitude. Only at the largest, $U = 30$, do the
precisions fall, by up to about a third, which lets the effects of the
year and of the floor space bend a little more.

### Penalised complexity priors

A penalised complexity (PC) prior on a precision is defined by such a
statement directly, $P(1/\sqrt{\tau} > U) = \alpha$ (Simpson et al.
2017). For a scaled model $1/\sqrt{\tau}$ is the typical marginal
standard deviation of the effect, so that $U$ is on the scale of the
response, and means the same for the three effects. With $U = 1$ euro
per square metre and $\alpha = 0.01$:

``` julia
munich_pc = fit_munich(PCPrecision(1, 0.01); scaled = true)
terms = ["location", "year", "floor_size"]
hcat(DataFrame(effect = terms), DataFrame([sd_summary(munich_pc, t) for t in terms]))
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | effect     |     mean |     q025 |     q975 |
|----:|:-----------|---------:|---------:|---------:|
|     | String     |  Float64 |  Float64 |  Float64 |
|   1 | location   | 0.540633 | 0.374978 | 0.740783 |
|   2 | year       | 0.883689 | 0.505766 |  1.43416 |
|   3 | floor_size |  1.25874 | 0.734876 |  2.00631 |

</div>

The posterior means of the typical standard deviations are about 0.54
euros per square metre for the districts, 0.88 for the year of
construction and 1.26 for the floor space. For the floor space the data
outweigh the prior, which gave a standard deviation above 1 a
probability of only 0.01.

## A user’s structure matrix

`scale_model` scales any structure matrix, for a `Generic0` model with a
matrix of one’s own (R-INLA’s `generic0` with its `Cmatrix`). The Besag
structure of the districts, built above and scaled under a sum-to-zero
constraint, gives the same model as `Besag` with `scale_model = true`,
up to the numerics of the scaling:

``` julia
C_location = scale_model(R_location; constr = (A = ones(1, 380), e = [0.0]))
generic_model = Generic0(C_location; precision = (prior = LogGamma(1, 0.01), initial = 1.0))
year_model = RW2(; scale_model = true, precision = LogGamma(1, 0.01))
floor_model = RW2(; scale_model = true, precision = LogGamma(1, 0.01))
generic_formula = @inlaformula(rent ~ 0 + f(location, generic_model; rankdef = 1, constr = true) +
                                      f(year, year_model; values = 1918:2001) + f(floor_size, floor_model) +
                                      Gute_Wohnlage + Beste_Wohnlage + Keine_Wwv + Keine_Zh + Kein_Badkach +
                                      Besond_Bad + Gehobene_Kueche + zim1 + zim2 + zim3 + zim4 + zim5 + zim6)
munich_generic = inla(generic_formula, munich; family = Normal(), control_fixed = (prec = 1,))
DataFrame(name = munich_scaled.summary_hyperpar.name, besag = munich_scaled.summary_hyperpar.mean,
          generic0 = munich_generic.summary_hyperpar.mean)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                                    |    besag | generic0 |
|----:|:----------------------------------------|---------:|---------:|
|     | String                                  |  Float64 |  Float64 |
|   1 | Precision for the Gaussian observations | 0.267091 | 0.267091 |
|   2 | Precision for location                  |  3.93862 |  3.93862 |
|   3 | Precision for year                      |  1.33066 |  1.33066 |
|   4 | Precision for floor_size                |  0.45489 |  0.45489 |

</div>

The posterior means agree to the digits shown: the package computes both
scalings exactly.

## Disconnected graphs

A graph of areas may fall into several connected components, such as
islands. Each component then has its own constant in the null space of
$\mathbf{D} - \mathbf{W}$, and its own generalised variance.
`scale_model` scales each component separately, applying a constraint to
each component it touches, and gives an area without neighbours unit
variance (Freni-Sterrantino et al. 2018). On a small graph of 12 areas,
a chain of 5, a block of 6 and an island:

``` julia
pairs = [(1, 2), (2, 3), (3, 4), (4, 5), (6, 7), (7, 8), (9, 10), (10, 11), (6, 9), (7, 10), (8, 11)]
W_small = sparse([first.(pairs); last.(pairs)], [last.(pairs); first.(pairs)], 1.0, 12, 12)
R_small = spdiagm(0 => vec(sum(W_small; dims = 2))) - W_small
scaled_small = scale_model_internal(R_small; constr = (A = ones(1, 12), e = [0.0]))
component = [fill("chain", 5); fill("block", 6); "island"]
DataFrame(component = component, scale = [scaled_small.Q[i, i] / max(R_small[i, i], 1) for i in 1:12],
          variance = scaled_small.var)
```

<div><div style = "float: left;"><span>12×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | component |    scale | variance |
|----:|:----------|---------:|---------:|
|     | String    |  Float64 |  Float64 |
|   1 | chain     | 0.730037 |  1.64375 |
|   2 | chain     | 0.730037 | 0.821876 |
|   3 | chain     | 0.730037 | 0.547917 |
|   4 | chain     | 0.730037 | 0.821876 |
|   5 | chain     | 0.730037 |  1.64375 |
|   6 | block     | 0.381486 |  1.20872 |
|   7 | block     | 0.381486 | 0.684458 |
|   8 | block     | 0.381486 |  1.20872 |
|   9 | block     | 0.381486 |  1.20872 |
|  10 | block     | 0.381486 | 0.684458 |
|  11 | block     | 0.381486 |  1.20872 |
|  12 | island    |      1.0 |      1.0 |

</div>

``` julia
combine(groupby(DataFrame(component = component, variance = scaled_small.var), :component),
        :variance => (v -> exp(mean(log.(v)))) => :geometric_mean)
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | component | geometric_mean |
|----:|:----------|---------------:|
|     | String    |        Float64 |
|   1 | chain     |            1.0 |
|   2 | block     |            1.0 |
|   3 | island    |            1.0 |

</div>

The chain and the block get different scale factors, so that the
geometric mean of the variances is 1 on each, and the island gets
variance 1. The `Besag` model scales its graph in the same way with
`scale_model = true`, and its `adjust_for_con_comp = true`, the default
as in R-INLA, makes `constr = true` a sum-to-zero constraint on each
component of more than one area, as Freni-Sterrantino et al. (2018)
recommend; the BYM2 model scales its Besag part in the same way (Riebler
et al. 2016).

## Comparison with R-INLA

The [R vignette](R/07_scaling_igmrf.qmd) fits the models with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here they are also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_compat = inla(@inlaformula(y ~ 1 + f(x, RW2(; scale_model = true))), DataFrame(y = smooth.y, x = smooth.x .* 1.0);
                  family = Normal(), numerics = compat)
comparison_table(smooth_fits["scaled_1"], fit_compat, "scaled_1")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.011255 (0.04989) | -0.011255 (0.0499) | -0.011255 (0.0499) | -0.011255 (0.0499) |
| Precision for the Gaussian observations | 4.0594 (0.5873) | 4.0594 (0.5875) | 4.0594 (0.5875) | 4.0594 (0.5875) |
| Precision for x | 3.6613 (2.133) | 3.6611 (2.135) | 3.6611 (2.135) | 3.6611 (2.135) |
| log marginal likelihood | -477.70 | -478.15 | -478.15 | -478.15 |

``` julia
munich_scaled_compat = let prior = LogGamma(1, 0.01)
    location_model = Besag(W; scale_model = true, precision = (prior = prior, initial = 1.0))
    year_model = RW2(; scale_model = true, precision = prior)
    floor_model = RW2(; scale_model = true, precision = prior)
    formula = @inlaformula(rent ~ 0 + f(location, location_model) + f(year, year_model; values = 1918:2001) +
                                  f(floor_size, floor_model) + Gute_Wohnlage + Beste_Wohnlage + Keine_Wwv + Keine_Zh +
                                  Kein_Badkach + Besond_Bad + Gehobene_Kueche + zim1 + zim2 + zim3 + zim4 + zim5 + zim6)
    inla(formula, munich; family = Normal(), control_fixed = (prec = 1,), numerics = compat)
end
comparison_table(munich_scaled, munich_scaled_compat, "munich_scaled")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Gute_Wohnlage | 0.83117 (0.1064) | 0.83115 (0.1065) | 0.83118 (0.1064) | 0.83115 (0.1065) |
| Beste_Wohnlage | 1.7997 (0.3027) | 1.7997 (0.3027) | 1.7997 (0.3027) | 1.7997 (0.3027) |
| Keine_Wwv | -1.735 (0.2692) | -1.7349 (0.2692) | -1.735 (0.2692) | -1.7349 (0.2692) |
| Keine_Zh | -1.3067 (0.1874) | -1.3068 (0.1874) | -1.3067 (0.1874) | -1.3068 (0.1874) |
| Kein_Badkach | -0.47772 (0.1149) | -0.47755 (0.1149) | -0.47766 (0.1149) | -0.47755 (0.1149) |
| Besond_Bad | 0.63237 (0.1591) | 0.63261 (0.1591) | 0.63247 (0.1591) | 0.63261 (0.1591) |
| Gehobene_Kueche | 1.2001 (0.1733) | 1.2 (0.1733) | 1.2001 (0.1733) | 1.2 (0.1733) |
| zim1 | 7.5733 (0.2499) | 7.5746 (0.2498) | 7.574 (0.2499) | 7.5746 (0.2498) |
| zim2 | 7.8133 (0.1845) | 7.815 (0.1845) | 7.8145 (0.1845) | 7.815 (0.1845) |
| zim3 | 7.6433 (0.1676) | 7.6453 (0.1675) | 7.6443 (0.1675) | 7.6453 (0.1675) |
| zim4 | 7.201 (0.1865) | 7.2029 (0.1864) | 7.2019 (0.1864) | 7.2029 (0.1864) |
| zim5 | 6.9466 (0.3132) | 6.9483 (0.3132) | 6.9474 (0.3132) | 6.9483 (0.3132) |
| zim6 | 5.7462 (0.5107) | 5.7478 (0.5107) | 5.7468 (0.5107) | 5.7478 (0.5107) |
| Precision for the Gaussian observations | 0.26709 (0.00903) | 0.26717 (0.009026) | 0.26712 (0.009029) | 0.26717 (0.009026) |
| Precision for location | 3.9386 (1.541) | 3.9343 (1.542) | 3.9346 (1.536) | 3.9343 (1.542) |
| Precision for year | 1.3307 (0.9207) | 1.3192 (0.8855) | 1.3246 (0.8994) | 1.3192 (0.8855) |
| Precision for floor_size | 0.45489 (0.3403) | 0.45615 (0.342) | 0.45745 (0.3472) | 0.45615 (0.342) |
| log marginal likelihood | -5593.90 | -5596.12 | -5596.11 | -5596.12 |

`INLACompat()` reproduces the forked build’s fits bit for bit, these two
and the other twelve. The official build differs from the forked one by
up to 0.2 posterior standard deviations, through two fixes that the R
vignette’s section “Official and forked R-INLA” names. The default
numerics compute the generalised variances and the scaling constants
exactly, where R-INLA adds a small ridge to the structure matrix (so
that its `inla.scale.model` gives the random walk of second order on 100
nodes a generalised variance of 1691 rather than 1713). They differ from
R-INLA by up to 0.04 posterior standard deviations for the simulated
function, and by up to 0.7 for the rents, in the upper tails of the
precisions’ marginals. The largest is in the heavy upper tail of the
unscaled model’s precision of the year effect, whose 97.5% quantile is
618 here, 628 with R-INLA’s official build and 756 with the forked one.
Their log marginal likelihoods are 0.45 to 0.48 and 2.2 above R-INLA’s,
as R-INLA’s estimate includes an offset that depends on its integration
design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Built the structure matrices of random walks of first and second
    order at given positions, and computed their generalised variances
    and marginal standard deviations with `scale_model_internal`.
2.  Translated a gamma prior on a precision into an upper limit of the
    typical marginal standard deviation, for scaled and unscaled models.
3.  Smoothed a simulated function with scaled and unscaled random walks,
    with its covariate in three units, and found the scaled estimate the
    same in every unit.
4.  Fitted three IGMRFs to the rents of flats in Munich, scaled and
    unscaled, studied the sensitivity of the scaled fit to its prior,
    and gave the effects PC priors on the scale of the response.
5.  Scaled a structure matrix of our own with `scale_model` for a
    `Generic0` model, and scaled a graph of several components.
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

<div id="ref-fahrmeir2013regression" class="csl-entry">

Fahrmeir, Ludwig, Thomas Kneib, Stefan Lang, and Brian Marx. 2013.
*Regression: Models, Methods and Applications*. Springer Berlin
Heidelberg. <https://doi.org/10.1007/978-3-642-34333-9>.

</div>

<div id="ref-frenisterrantino2018note" class="csl-entry">

Freni-Sterrantino, Anna, Massimo Ventrucci, and Håvard Rue. 2018. “A
Note on Intrinsic Conditional Autoregressive Models for Disconnected
Graphs.” *Spatial and Spatio-Temporal Epidemiology* 26: 25–34.
<https://doi.org/10.1016/j.sste.2018.04.002>.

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

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-lindgren2008second" class="csl-entry">

Lindgren, Finn, and Håvard Rue. 2008. “On the Second-Order Random Walk
Model for Irregular Locations.” *Scandinavian Journal of Statistics* 35
(4): 691–700. <https://doi.org/10.1111/j.1467-9469.2008.00610.x>.

</div>

<div id="ref-riebler2016intuitive" class="csl-entry">

Riebler, Andrea, Sigrunn H Sørbye, Daniel Simpson, and Håvard Rue. 2016.
“An Intuitive Bayesian Spatial Model for Disease Mapping That Accounts
for Scaling.” *Statistical Methods in Medical Research* 25 (4): 1145–65.
<https://doi.org/10.1177/0962280216660421>.

</div>

<div id="ref-rue2005gaussian" class="csl-entry">

Rue, Havard, and Leonhard Held. 2005. *Gaussian Markov Random Fields*.
Chapman & Hall/CRC. <https://doi.org/10.1201/9780203492024>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-sorbye2023scaling" class="csl-entry">

Sørbye, Sigrunn Holbek. 2023. *Scaling IGMRF-Models in R-INLA*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/scale-model.Rmd>.

</div>

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

</div>

</div>
