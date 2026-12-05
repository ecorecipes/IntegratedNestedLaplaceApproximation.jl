# 28_additive_models: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `munich.csv` | The Munich rent data: the net rent per square metre (`rent`) of 2035 flats, their size in square metres (`floor_size`), the year of construction of the building (`year`), the subquarter (`location`, 1 to 380), dummies for a good or very good location (`Gute_Wohnlage`, `Beste_Wohnlage`), for no warm water supply, no central heating and no tiled bathroom (`Keine_Wwv`, `Keine_Zh`, `Kein_Badkach`), for special bathroom features and a refined kitchen (`Besond_Bad`, `Gehobene_Kueche`), and for the number of rooms (`zim1`–`zim6`); R-INLA's names with `.` replaced by `_` | R-INLA's `Munich` (Rue and Held, 2005, ch. 4; Fahrmeir et al., 2013), exported by `../export_data.R` (`Rscript export_data.R 28_additive_models`). MIT (R-INLA's licence); the data's original providers state no terms of their own. |
| `munich.graph` | The neighbourhood graph of the 380 subquarters, in R-INLA's graph format | R-INLA's `demodata/munich.graph`, copied by `../export_data.R`. MIT (R-INLA). |
| `kyphosis.csv` | 81 children after corrective spinal surgery: whether kyphosis was present afterwards (`Kyphosis`), their age in months (`Age`), the number of vertebrae involved (`NumVert`) and the topmost vertebra operated on (`StartVert`) | Chambers and Hastie (eds.) (1992), *Statistical Models in S*. Taken from brinla (Faraway, Yue and Wang), the R package of Wang, Yue and Faraway (2018), at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` of <https://github.com/julianfaraway/brinla>. GPL-2 (`DESCRIPTION`) or GPL-3.0 (repository): not checked in, written by `R/28_additive_models.qmd` when rendered (see `.gitignore`). |

The analyses follow the cited book (Wang, Yue and Faraway, 2018, ch. 9);
no text or code is copied from it.
