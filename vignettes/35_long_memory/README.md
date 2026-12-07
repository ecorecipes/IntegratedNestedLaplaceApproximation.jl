# 35_long_memory: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `fgn.csv` | Fractional Gaussian noise `y` with Hurst exponent 0.8 and variance 1 at times `t` = 1, …, 1000, simulated exactly (the Cholesky factor of its Toeplitz covariance times standard normal draws) | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 35_long_memory`, seed 20261210). MIT, as the repository. |
| `nile.csv` | The yearly minimal water levels of the Nile at the Roda gauge near Cairo, 622–1284 (`year`, `minimum`) | Toussoun (1925), *Mémoire sur l'histoire du Nil*; Beran (1994), *Statistics for Long-Memory Processes*, dataset 1; longmemo's `NileMin`, from longmemo 1.1-4 at <https://github.com/cran/longmemo>, commit `9591602368ba3aea74489e35e3bb341e1525f7e0`, licensed under the GPL (>= 2): not checked in, downloaded (`NileMin.R`) and written by `R/35_long_memory.qmd` when rendered (see `.gitignore`). |
| `moberg.csv` | The reconstructed annual temperatures of the Northern Hemisphere, AD 1–1979, as anomalies (K) from the mean of 1961–90 (`year`, `temperature`: the file's full reconstruction, column `T`) | Moberg et al. (2005), *Nature* 433, 613–617; NOAA/WDS Paleoclimatology, doi:10.25921/gbqt-n927, file `nhtemp-moberg2005.txt` (<https://www.ncei.noaa.gov/pub/data/paleo/contributions_by_author/moberg2005/>), which asks users to cite the contributors and states no licence: not checked in, downloaded and written by `R/35_long_memory.qmd` when rendered (see `.gitignore`). |

The analyses follow the cited papers and book; no text or code is copied
from them.
