# 39_cure_models: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `e1684.csv` | 285 patients of the Eastern Cooperative Oncology Group's trial E1684 of adjuvant interferon alfa-2b after surgery for high-risk melanoma: the arm (`TRT`, 1 interferon), the relapse-free time in years (`FAILTIME`), the relapse indicator (`FAILCENS`), the age minus its mean (`AGE`) and `SEX` (1 female; age and sex missing for one patient, `NA`), with doubles to 17 significant digits | Kirkwood et al. (1996), *Journal of Clinical Oncology* 14, 7–17. Taken from the R package smcure (Cai et al. 2012), version 2.2 on CRAN, which is GPL-2: not checked in, written by `R/39_cure_models.qmd` when rendered (see `.gitignore`). |
| `bmt.csv` | 91 patients with refractory acute lymphoblastic leukaemia given an allogeneic (`TRT` = 0, 46 patients) or an autologous (`TRT` = 1, 45 patients; smcure's documentation says 44) bone marrow transplant: the time to death or censoring in days (`Time`) and the death indicator (`Status`) | Kersey et al. (1987), *New England Journal of Medicine* 317, 461–467. smcure, as above: not checked in. |

The analyses follow the cited books and tutorials; no text or code is
copied from them.
