# 30_seasonal_time_series: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `tokyo.csv` | R-INLA's `Tokyo`: for each of the 366 days of the calendar year, the number of years of 1983 and 1984, `y`, in which more than 1 mm of rain fell in Tokyo, out of `n` (2, or 1 for 29 February), and the day, `time` | Kitagawa (1987), *Journal of the American Statistical Association* 82, 1032–1041; Rue and Held (2005), *Gaussian Markov Random Fields*. Distributed with R-INLA under the MIT licence; exported by `../export_data.R`. |
| `drivers.csv` | R-INLA's `Drivers`: the monthly number of car drivers killed or seriously injured in Great Britain, `y`, January 1969 to December 1984, the seat-belt law, `belt` (1 from February 1983), and the months, `trend` and `seasonal`; the 12 rows of 1985 have no counts | Harvey and Durbin (1986), *Journal of the Royal Statistical Society, Series A* 149, 187–210; Rue and Held (2005). Distributed with R-INLA under the MIT licence; exported by `../export_data.R`. |

R-INLA's licence covers its distribution of these data; their original
sources state no terms of their own. The analyses follow the cited
tutorials and books; no text or code is copied from them.
