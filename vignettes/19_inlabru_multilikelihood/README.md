# 19_inlabru_multilikelihood: data and provenance

The first two models follow inlabru's vignette "LGCPs - Multiple
Likelihoods" (`vignettes/articles/2d_lgcp_multilikelihood.Rmd` in
<https://github.com/inlabru-org/inlabru>, by Fabian E. Bachl); see Bachl,
F. E., Lindgren, F., Borchers, D. L. and Illian, J. B. (2019), inlabru: an
R package for Bayesian spatial modelling from ecological survey data,
*Methods in Ecology and Evolution* 10, 760–766
(doi:10.1111/2041-210X.13168). The third, the plot counts with a
log-sum-exp aggregated predictor, uses the same data.

The data are inlabru's `gorillas_sf` (nests with their group, the mesh,
the survey boundary, and the plot sample with its counts), which inlabru
distributes under the GNU General Public License (version 2 or later),
from spatstat.data's `gorillas` (Funwi-Gabga, N. and Mateu, J. (2012),
Understanding the nesting spatial behaviour of gorillas in the Kagwene
Sanctuary, Cameroon, *Stochastic Environmental Research and Risk
Assessment* 26, 793–811). They are not checked in: the R companion writes
them at render time (listed in `.gitignore`), with numbers written as the
shortest decimals that Julia's (correctly rounded) parser reads back as
the same doubles:

| File | Content |
|---|---|
| `mesh_vertices.csv`, `mesh_triangles.csv` | inlabru's mesh (1500 nodes) |
| `nests.csv` | The 647 nests: coordinates (km) and group (major, minor) |
| `boundary.csv` | The survey area's boundary |
| `plots.csv` | The 28 plots' polygons (plot, x, y) |
| `counts.csv` | The number of nests in each plot, and its area (`exposure`) |
| `plot_integration_points.csv` | fmesher's integration points of the plots (plot, x, y, weight) |

The Julia vignette reads the same files, so render the R companion first.
