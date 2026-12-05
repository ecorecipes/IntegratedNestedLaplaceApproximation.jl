# 17_meta_analysis: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `bivmeta.csv` | 46 studies of the detection of lymph node metastases in cervical cancer by lymphangiography, computed tomography and magnetic resonance imaging (`test`): true positives (`tp`), false negatives (`fn`), true negatives (`tn`) and false positives (`fp`) | Scheidler et al. (1997), *JAMA* 278, 1096–1101, as analysed by Paul et al. (2010). R-INLA's `BivMetaAnalysis`, exported by `../export_data.R`. MIT (R-INLA). |

`export_data.R` writes R-INLA's dataset as one row per study: its pairs
of rows, the diseased patients and the others, become the study's 2 × 2
table. R-INLA is MIT-licensed; the counts are the published results of
the studies that Scheidler et al. pooled, so the risk in redistributing
them under R-INLA's licence is low.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows the R-INLA example of Jamil (2025) and Paul et al.
(2010); no text or code is copied from them.
