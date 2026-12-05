# 13_lmm_designs: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `pulp.csv` | The brightness of paper pulp (`bright`) under four operators (`operator`), five measurements each | Faraway (2016), *Extending the Linear Model with R*, 2nd edition, Chapman & Hall/CRC; faraway's `pulp` |
| `penicillin.csv` | The yield of penicillin (`yield`) under four treatments (`treat`) in five blends of corn steep liquor (`blend`) | Faraway (2016); faraway's `penicillin` |
| `irrigation.csv` | The yield (`yield`) of two varieties (`variety`) in eight fields (`field`) under four irrigation methods (`irrigation`) | Faraway (2016); faraway's `irrigation` |
| `eggs.csv` | The fat content (`Fat`) of samples of dried egg powder measured by two technicians (`Technician`) in each of six laboratories (`Lab`), samples labelled G and H (`Sample`) | Faraway (2016); faraway's `eggs` |
| `abrasion.csv` | The wear (`wear`) of four materials (`material`) in four runs (`run`) at four positions (`position`) of a machine | Faraway (2016); faraway's `abrasion` |

The data come from the R package faraway (Faraway, 2025, version 1.0.9),
which is GPL-2, so the files are not checked in: `R/13_lmm_designs.qmd`
writes them when rendered (see `.gitignore`).

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads. `R/results_lme4.json`
holds lme4's REML estimates of the standard deviations.

The analyses follow Faraway's worked examples and book; no text or code
is copied from them.
