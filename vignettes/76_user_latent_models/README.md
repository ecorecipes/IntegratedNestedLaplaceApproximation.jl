# 76_user_latent_models: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `sids.csv` | The 100 counties of North Carolina (`NAME`, `FIPS`) with their births (`BIR74`), sudden infant deaths (`SID74`) and births to non-white mothers (`NWBIR74`) in 1974–78 (Symons, Grimson and Yuan, 1983, *Biometrics* 39, 193–205; Cressie and Chan, 1989, *JASA* 84, 393–401) | spData's `sids.gpkg`, written by `../export_data.R` (`Rscript export_data.R 76_user_latent_models`). CC0 (spData). |
| `sids_graph.csv` | The counties' neighbours (spdep's queen contiguity), as the edges `i < j` | As above. |
| `nc_map.csv` | The counties' boundaries, one row per vertex (`county`, `part`, `ring`, `x`, `y`) | As above. |
| `car.c` | The proper CAR model in C for R-INLA's `cgeneric`, compiled when the R vignette is rendered (into `R/build/`, git-ignored) | Written for this vignette. MIT, as the repository. |

The analyses follow Gómez-Rubio (2020), *Bayesian Inference with INLA*,
sections 11.2–11.3, and Rue's R-INLA vignette "Defining a latent model in
R or C"; no text or code is copied from them.
