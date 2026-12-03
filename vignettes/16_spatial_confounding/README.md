# Data of `16_spatial_confounding`

The vignette uses `data/DowryDeaths_UttarPradesh.txt` and
`data/Uttar_Pradesh_nb.graph` at commit
[`250161d`](https://github.com/spatialstatisticsupna/Confounding_article/tree/250161d30ac63909f8c4a34438b3c74f0d8250c1)
of the repository of Adin et al. (2023): dowry deaths (`obs`) in the 70
districts of Uttar Pradesh, India, in each year from 2001 to 2014, the
female population aged 15–49 (`pop_linear`, interpolated linearly between
censuses), six covariates (sex ratio, population density, female literacy
rate, per capita income, murder and burglary rates) and the districts'
neighbourhood graph. The repository's README states that the data are
publicly available without restriction (from the Office of the Registrar
General and Census Commissioner of India, the Directorate of Economics and
Statistics of Uttar Pradesh and the Open Government Data Platform India),
but the repository itself is licensed under the GPL-3, so the files are not
distributed with these vignettes.

The R companion downloads them at render time and writes, for the Julia
vignette,

* `dowry_deaths.csv`: the district's name, the observed and expected
  counts, the standardised covariates `X1`–`X6` (17 significant digits) and
  the indices `ID.area`, `ID.year` and `ID.area.year`, ordered by year and
  then district;
* `uttar_pradesh_graph.csv`: the edges `i < j` of the graph.

The downloaded files and the CSV files are ignored by git (`.gitignore`),
so render the R companion before the Julia vignette.

Adin, A., Goicoa, T., Hodges, J. S., Schnell, P. M. and Ugarte, M. D.
(2023). Alleviating confounding in spatio-temporal areal models with an
application on crimes against women in India. *Statistical Modelling*
23(1), 9–30. [doi:10.1177/1471082X211015452](https://doi.org/10.1177/1471082X211015452)
