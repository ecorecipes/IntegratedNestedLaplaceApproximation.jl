# 18_piemonte_pm10: data and provenance

The model is the spatio-temporal SPDE model of Cameletti, M., Lindgren,
F., Simpson, D. and Rue, H. (2013), Spatio-temporal modeling of
particulate matter concentration through the SPDE approach, *AStA
Advances in Statistical Analysis* 97, 109–131
(doi:10.1007/s10182-012-0196-3), following the authors' `run_model.R`
from the R-INLA case-study page,
<https://inla.r-inla-download.org/r-inla.org/case-studies/Cameletti2012/>.

The data (daily PM10 concentrations and covariates at 24 monitoring
stations in Piemonte, Italy, from October 2005 to March 2006, with 10
validation stations, the stations' coordinates and the region's borders,
in UTM km) come from that page, which states no licence. They are
therefore not checked in: the R companion downloads

* `Piemonte_data_byday.csv`, `Piemonte_data_byday_validation.csv`,
* `coordinates.csv`, `coordinates_validation.csv`,
* `Piemonte_borders.csv`

into this directory at render time (they are listed in `.gitignore`), and
writes the mesh built from them (`mesh_vertices.csv`,
`mesh_triangles.csv`, also ignored). The Julia vignette reads the same
data files, builds the mesh itself (`mesh_2d` under `INLACompat()`) and
checks it against the companion's, so render the R companion first. The gridded covariates of the
case study (`Covariates/*.RData`, used for the paper's maps) are not used.
