# 17_spde_book: data and provenance

The models are three examples of Krainski, E. T., Gómez-Rubio, V., Bakka,
H., Lenzi, A., Castro-Camilo, D., Simpson, D., Lindgren, F. and Rue, H.
(2019), *Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*, CRC Press (doi:10.1201/9780429031892):
sections 2.8 (rainfall in Paraná), 6.1.1 (Weibull survival) and 7.1
(space-time field in discrete time). The book's code is distributed at
<https://inla.r-inla-download.org/shared/spde-book/spde-book-files.zip>,
and its online text is licensed CC BY-NC-ND 4.0. Neither the book's code
nor its data files are copied here: the R companion re-implements the
models with current fmesher and R-INLA functions, and its data come from
R-INLA's datasets or are simulated by `data.R`.

`data.R` writes the CSV files (run it with R-INLA installed). Numbers are
written with 15 significant digits, which R and Julia parse to the same
doubles (R does not parse every 17-digit decimal to the nearest double):

| File | Content | Source and licence |
|---|---|---|
| `parana.csv` | 616 weather stations in Paraná, Brazil: longitude, latitude, altitude, mean daily precipitation (mm) in January 2011, distance (km) to the coast | R-INLA's `PRprec` and `PRborder` (MIT licence). The data were collected by Brazil's National Water Agency (Agência Nacional de Águas, ANA), which makes them freely available. |
| `parana_border.csv` | The border of Paraná state (longitude, latitude) | R-INLA's `PRborder` (MIT licence). |
| `leuk.csv` | Survival of 1043 patients with acute myeloid leukaemia in north-west England | R-INLA's `Leuk` (MIT licence); Henderson, R., Shimakura, S. and Gorst, D. (2002), Modeling spatial variation in leukemia survival data, *Journal of the American Statistical Association* 97, 965–972. |
| `nwengland.csv` | The outline of north-west England's 24 districts (their union, simplified to within 0.002) | R-INLA's `nwEngland` (MIT licence). |
| `spacetime.csv` | A space-time field simulated at the Paraná stations (12 times), with a covariate and noise; half the rows observed | Simulated by `data.R`, as in the book's section 7.1. |

The R companion writes the meshes (`rain_mesh_*.csv`, `leuk_mesh_*.csv`,
`spacetime_mesh_*.csv`: vertices and triangles; their coordinates are the
shortest decimals that Julia's correctly rounded parser reads back as the
same doubles). The Julia vignette builds its meshes itself, with
`nonconvex_hull` and `mesh_2d` under `INLACompat()`, and checks that they
are these, vertex by vertex and triangle by triangle.
