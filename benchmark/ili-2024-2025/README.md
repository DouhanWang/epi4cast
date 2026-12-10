# 2024–25 ILI forecast benchmark

Results cover nine European countries and forecasts one to four weeks ahead. Mean weighted interval score (WIS) uses the nine predictive quantiles from 0.1 to 0.9. Models are matched to RespiCast on target week and observation, giving 21, 20, 19 and 18 scored weeks per country at horizons 1–4. Lower WIS is better.

The foundation-model forecasts were evaluated retrospectively. The RespiCast baseline comes from archived hub submissions. The comparison omits the SEIR baseline and both epi4cast ensembles.

| File | Contents |
| --- | --- |
| [Mean and relative WIS](mean_wis_and_relative_wis.csv) | Main benchmark, including Naive, ARIMA, the three deep learning models and their training variants, six foundation models, and RespiCast. |
| [Foundation models vs. RespiCast](foundation_vs_respicast_wis.csv) | Mean WIS, matched observation counts and WIS ratios for the six foundation models. |
| [Deep learning windows](deep_window_metrics.csv) | WIS and point metrics for 4-, 6- and 8-week input windows. Within a forecast horizon, longer input windows can yield fewer scored weeks. |

Relative WIS is shown as the percentage difference in mean WIS from RespiCast. Negative values indicate lower WIS.

[1 week ahead](relative_wis_step1.png) · [2 weeks ahead](relative_wis_step2.png) · [3 weeks ahead](relative_wis_step3.png) · [4 weeks ahead](relative_wis_step4.png)
