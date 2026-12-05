# 38_frailty_recurrent: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `kidney.csv` | The times of recurrence of infection at the catheter insertion site of 38 patients on portable dialysis, two per patient: `time` (days), `event` (1 infection, 0 censored), `age`, `sex` (1 female), `disease` (one of four kinds) with its indicators `dis1`, `dis2` and `dis3`, and the patient `ID` | McGilchrist and Aisbett (1991), *Biometrics* 47, 461–466. R-INLA's `Kidney` (MIT licence), written by `../export_data.R` (`Rscript export_data.R 38_frailty_recurrent`). The same file as old 04's. |
| `readmission.csv` | The readmissions to hospital of 403 patients operated on for colorectal cancer, one row per stretch of follow-up: `id`, `enum`, `t.start`, `t.stop` and `time` (days), `event` (1 readmission), `chemo`, `sex`, `dukes`, `charlson` and `death` (1 on the last row of a patient who died) | González et al. (2005), *Journal of Epidemiology and Community Health* 59, 506–511. The R package frailtypack (Rondeau et al. 2012), version 3.8.2, at commit `9748ae2fc38984e5fa6d028611a624785637b21d` of CRAN's GitHub mirror <https://github.com/cran/frailtypack>. GPL (≥ 2): not checked in, written by `R/38_frailty_recurrent.qmd` when rendered (see `.gitignore`). |

The analyses follow the cited books and tutorials; no text or code is
copied from them.
