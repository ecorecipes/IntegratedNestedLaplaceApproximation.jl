# 05_spde: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `spdetoy.csv` | 200 simulated observations `y` at locations `(s1, s2)` | R-INLA's `SPDEtoy`, simulated for R-INLA's SPDE tutorial (Krainski et al., 2019, *Advanced Spatial Modeling with Stochastic Partial Differential Equations Using R and INLA*, CRC Press, section 2.3). R-INLA is distributed under the MIT licence. Exported by `../export_data.R`. |
| `mesh_vertices.csv`, `mesh_triangles.csv` | The mesh (fmesher's `fm_mesh_2d_inla` of the tutorial's pentagon) | Written by the R companion (as the shortest decimals that Julia's correctly rounded parser reads back as the same doubles). The Julia vignette builds the mesh itself, with `mesh_2d` under `INLACompat()`, and checks that it is this one, vertex by vertex and triangle by triangle. |

The models follow the tutorial's toy example: an SPDE model with PC
priors fitted through `inla.stack`, with estimation, point-prediction and
grid-prediction stacks.
