# 33_count_time_series: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `day.csv` | Daily rentals of Capital Bikeshare in Washington, DC, from 1 January 2011 to 31 December 2012 (731 days): the date (`dteday`); the season, year, month, public holiday, weekday and working day; the weather situation (`weathersit`: 1 clear, 2 mist, 3 light rain or snow, 4 heavy rain, which does not occur); the temperature, the feeling temperature, the humidity and the wind speed, divided by 41 °C, 50 °C, 100% and 67 km/h; and the numbers of rentals by casual and registered users and in all (`cnt`) | Fanaee-T, H. (2013), *Bike Sharing*, UCI Machine Learning Repository, doi:10.24432/C5W894, from the trip data of Capital Bikeshare and the weather of freemeteo.com, described by Fanaee-T and Gama (2014), *Progress in Artificial Intelligence* 2, 113–127. Licensed under CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>). The file is UCI's `day.csv`, unchanged; `Rscript export_data.R 33_count_time_series` downloads it again. |

The analyses follow Ravishanker, Raman and Soyer (2022), *Dynamic Time
Series Models using R-INLA*, secs 9.2–9.3; no text or code is copied
from the book.
