# 43_joint_models: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `long.csv`, `surv.csv` | A marker of 300 subjects (`id`), half of them treated (`trt`), measured yearly from 0 to 5 years (`time`, `y`), with random intercepts and slopes, and the time to an event (`time`, `event`) whose hazard depends on the marker's current value; the measurements stop at the event | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 43_joint_models`, seed 20261243), after Rustand, van Niekerk, Krainski and Rue (2026), *Bayesian Survival, Longitudinal, and Joint Models with INLA*, sec. 4.3. MIT, as the repository. |
| `pbc_long.csv`, `pbc_surv.csv` | The Mayo Clinic trial of D-penicillamine in primary biliary cirrhosis: the 1,945 measurements of serum bilirubin (`serBilir`, mg/dl) of 312 patients (`id`) at `year`, and each patient's follow-up (`years`), death (`death`) or transplantation (`transplant`), with the treatment (`drug`, 1 for D-penicillamine) | Murtaugh et al. (1994), *Hepatology* 20, 126–134. JMbayes2's `pbc2` and `pbc2.id` (Rizopoulos, Miranda-Afonso and Papageorgiou), version 0.6-6, at commit `87b2545e7ddc36b6cce1e7f988712d74079c6db1` of CRAN's GitHub mirror <https://github.com/cran/JMbayes2>, licensed under the GPL (>= 3): not checked in, written by `R/43_joint_models.qmd` when rendered (see `.gitignore`). |

The analyses follow the cited book; no text or code is copied from it.
