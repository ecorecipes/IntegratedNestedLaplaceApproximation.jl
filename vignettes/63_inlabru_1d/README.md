# 63_inlabru_1d: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `points.csv` | `pts2`: a pattern of points `x` simulated on (0, 55) | inlabru's `Poisson2_1D` (Bachl, Lindgren, Borchers and Illian, 2019; Lindgren and Bachl, inlabru), simulated for its articles "Random fields in one dimension" and "LGCPs – an example in one dimension" |
| `counts.csv` | `countdata2` and `E_nc2`: the counts of the points in 11 bins, `count`, with the bins' centres `x` and widths `exposure`, and the expected counts of the true intensity, `expected` | the same |
| `intensity.csv` | `lambda2_1D(x)`, the intensity the points were simulated from, on a grid of `x` from 0 to 55 by 0.25 | the same |

inlabru is distributed under the GNU General Public License (version 2 or
later), so these files are not checked in: `R/63_inlabru_1d.qmd` writes
them when rendered (see `.gitignore`), with doubles to 17 significant
digits. The analyses follow the cited articles; no text or code is
copied from them.
