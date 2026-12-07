# 47_spatial_confounding: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `DowryDeaths_UttarPradesh.txt` | For each of the 70 districts of Uttar Pradesh (`dist`) and each year from 2001 to 2014 (`year`): the number of dowry deaths (`obs`), the female population aged 15 to 49, interpolated linearly between censuses (`pop_linear`), the sex ratio (`x1`, women per 1000 men), the population density (`x2`, people per km²), the female literacy rate (`x3`), the per capita income (`x4`), and the rates of murders (`x5`) and burglaries (`x6`) per 100,000 people | Adin, A., Goicoa, T., Hodges, J. S., Schnell, P. M. and Ugarte, M. D. (2023), Alleviating confounding in spatio-temporal areal models with an application on crimes against women in India, *Statistical Modelling* 23, 9–30, from the paper's repository (`spatialstatisticsupna/Confounding_article` at commit 250161d). The repository's README says the data come from the Office of the Registrar General and Census Commissioner of India, the Directorate of Economics and Statistics of Uttar Pradesh and the Open Government Data Platform India, and are publicly available without restriction, but the repository is under the GPL-3. Not redistributed: written at render time by the R vignette, which downloads it, and ignored by git (`.gitignore`). |
| `Uttar_Pradesh_nb.graph` | The districts' neighbourhood graph, in R-INLA's graph format | The paper's repository (GPL-3), as above. Written at render time and ignored by git. |
| `carto_up/` | The shapefile of the 70 districts (longitudes and latitudes, without a declared coordinate reference system) | The paper's repository (GPL-3), as above. Written at render time and ignored by git. |
| `uttar_pradesh_map.csv` | The districts' boundaries, simplified to 0.01°, one row per vertex (`district`, `part`, `ring`, `x`, `y`), the districts numbered alphabetically as in the data | Derived from the shapefile by the R vignette at render time; ignored by git. |
| `uttar_pradesh_graph.csv` | The pairs of neighbouring districts, as the edges `i < j` of the graph | Derived from the graph by the R vignette at render time; ignored by git. |
| `st2_weights.csv` | The weights of the restricted models, the posterior modes of ST2's fitted counts, from R-INLA's official (`official`) and forked (`fixes`) builds, to 17 significant digits | Written by the R vignette at render time, for the Julia vignette's comparison; ignored by git. |

The analyses follow the cited papers; no text or code is copied from them
or from the paper's repository.
