# 78_bma_inla_mcmc: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `sids.csv` | For each of the 100 counties of North Carolina, its name (`county`), and the numbers of births (`births`) and sudden infant deaths (`deaths`) in 1974–78, with the expected deaths (`expected`), the births times the overall rate | Collected by the North Carolina State Bureau of Vital Statistics and published by Symons, M. J., Grimson, R. C. and Yuan, Y. C. (1983), Clustering of rare events, *Biometrics* 39, 193–205, and Cressie, N. and Chan, N. H. (1989), Spatial modelling of regional variables, *Journal of the American Statistical Association* 84, 393–401; as distributed with spData (`shapes/sids.gpkg`) under the CC0 licence. Exported by `../export_data.R`. |
| `sids_graph.csv` | The pairs of neighbouring counties, whose polygons share a boundary point, as the edges `i < j` of a graph, with the weight `1/λ` of the adjacency matrix scaled by its largest eigenvalue `λ` | Derived from spData's `sids.gpkg` (CC0) with spdep's `poly2nb`; exported by `../export_data.R`. |

The vignette follows Gómez-Rubio's *Bayesian Inference with INLA* (2020,
secs 11.4–11.6) and Gómez-Rubio and Rue (2018). No text, figures or code
are copied from the book, whose online text is CC BY-NC-ND 4.0.
