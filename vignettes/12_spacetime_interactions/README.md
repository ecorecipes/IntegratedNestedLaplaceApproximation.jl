# Data of `12_spacetime_interactions`

The vignette uses the data of Urdangarin, Goicoa and Ugarte (2022), from
`R/BreastCancer_data.Rdata` at commit
[`665a1f9`](https://github.com/spatialstatisticsupna/Comparing-R-INLA-and-NIMBLE/tree/665a1f9882434f14e6a95c2f1b599f97415ffb02)
of the paper's repository: the observed and expected numbers of female
breast cancer deaths (ICD-10 C50) in the 50 provinces of Spain in each year
from 1990 to 2010, and the structure matrix (`Rs`, the number of neighbours
on the diagonal and -1 for neighbours) of the provinces' neighbourhood graph.

The repository states no licence, so the data are not distributed with
these vignettes. The R companion downloads the file at render time and
writes, for the Julia vignette,

* `breast_cancer.csv`: `area`, `year`, `observed` and `expected` (17
  significant digits) deaths, ordered by year and then province;
* `spain_graph.csv`: the edges `i < j` of the graph.

The downloaded file and the CSV files are ignored by git (`.gitignore`), so
render the R companion before the Julia vignette.

Urdangarin, A., Goicoa, T. and Ugarte, M. D. (2022). Space-time interactions
in Bayesian disease mapping with recent tools: making things easier for
practitioners. *Statistical Methods in Medical Research* 31(6), 1085–1103.
[doi:10.1177/09622802221079351](https://doi.org/10.1177/09622802221079351)
