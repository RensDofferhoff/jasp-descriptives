# Methods Card: Descriptives, Time Series, Flexplot, Raincloud Plots & Plot Builder

> **Tier 2 Analysis Specification** — Maps JASP UI options, formulas, preprocessing, missing-value handling, caching boundaries, tables, plots, and footnotes in `jasp-descriptives` onto `jasp-stats` ([Chapter 1: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 2: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md), [Chapter 3: Linear Models, GLMs, LMMs & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)) and `jasp-graphs`.

- **Analysis ID(s):** `Descriptives`, `DescriptivesTimeSeries`, `flexplot`, `jaspPlotBuilder`, `raincloudPlots`
- **Source:** `python/modules/jasp-descriptives/src/jasp_descriptives/descriptives.py`, `stats.py`, `plots.py`, `time_series.py`, `flexplot.py`, `raincloud_plots.py`, `plot_builder.py`, `_common.py`
- **Core Engines:** `jasp_stats` (`quantiles`, `normality`, `moments`, `correlations`, `timeseries`), `jasp_graphs` (`histogram`, `frequency_bar`, `box_plot`, `descriptives_interval`, `pie_plot`, `scatter`, `pareto_plot`, `likert_plot`, `heatmap`, `qq_plot`, `flexplot`, `timeseries`, `fft_gaussian_kde`, `histogram_bin_edges`, `bw_nrd0`)
- **Reference R Implementation:** `jaspDescriptives` + R `stats` (`quantile`, `shapiro.test`, `acf`, `pacf`, `cov`, `cor`, `density`, `loess`), `graphics::stem`, `flexplot`, `ggplot2`

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Univariate Moments, Dispersion, Mode & Quantiles (`Descriptives`)

Let $x_1, \dots, x_n$ denote the $n$ finite observations of a scale variable (excluding `null` and `NaN`; infinite values trigger `NaN` for moments/dispersion and $\pm\infty$ for `mean`/`sum` when one-sided). All central moments are computed via `jasp_stats.moments` (`safe_mean`, `safe_std`, `safe_var`, `safe_cov_pair`, `safe_corrcoef_pair`) using centered rescaling $d_i = (x_i - \bar{x}) / \max_j \lvert x_j - \bar{x} \rvert$ so estimators remain invariant across $10^{-200}$ to $10^{200}$ (see Tier 1 Chapter 1).

- **Arithmetic, geometric, and harmonic means (`safe_mean`, `geometric_mean`, `harmonic_mean`):** For strictly positive $x_i > 0$ (otherwise `NaN` with footnote),

```math
\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i, \qquad \bar{x}_{\mathrm{geom}} = \exp\!\left(\frac{1}{n}\sum_{i=1}^n \ln x_i\right), \qquad \bar{x}_{\mathrm{harm}} = \left(\frac{1}{n}\sum_{i=1}^n \frac{1}{x_i}\right)^{-1}. \tag{1.1}
```

- **Dispersion (`safe_std`, `safe_var`, `mad_stats`, `iqr`, `cv`):** Sample variance uses denominator $n - 1$ (`ddof=1`), standard error is $\mathrm{SE}(\bar{x}) = s / \sqrt{n}$, coefficient of variation is $\mathrm{CV} = s / \bar{x}$ (undefined when $\bar{x} = 0$, zero for constant nonzero series), interquartile range is $\mathrm{IQR} = \hat{Q}_{q}(0.75) - \hat{Q}_{q}(0.25)$ at selected quantile type $q \in \lbrace 1, \dots, 9 \rbrace$, and raw / normal-consistent median absolute deviation (`mad_stats`) use Hyndman–Fan type 7 medians:

```math
\mathrm{MAD} = \mathrm{median}_7\!\left(\lvert x_i - \mathrm{median}_7(x) \rvert\right), \qquad \mathrm{MAD}_{\mathrm{robust}} = 1.4826 \cdot \mathrm{MAD}. \tag{1.2}
```

- **Adjusted Fisher–Pearson skewness $G_1$, excess kurtosis $G_2$, and standard errors (`skewness_spss`, `ses_spss`, `kurtosis_spss`, `sek_spss`):** Matching Joanes & Gill (1998) Type 2 / SPSS / `jaspDescriptives` conventions with $z_i = (x_i - \bar{x}) / s$ (undefined for $n < 3$ for skewness, $n < 4$ for kurtosis, or zero variance):

```math
G_1 = \frac{n}{(n - 1)(n - 2)} \sum_{i=1}^n z_i^3, \qquad \mathrm{SE}(G_1) = \sqrt{\frac{6 n (n - 1)}{(n - 2)(n + 1)(n + 3)}}, \tag{1.3}
```

```math
G_2 = \frac{n(n + 1)}{(n - 1)(n - 2)(n - 3)} \sum_{i=1}^n z_i^4 - \frac{3(n - 1)^2}{(n - 2)(n - 3)}, \qquad \mathrm{SE}(G_2) = 2\,\mathrm{SE}(G_1)\sqrt{\frac{n^2 - 1}{(n - 3)(n + 5)}}. \tag{1.4}
```

- **Hyndman–Fan quantiles (`r_quantile`, `ordinal_quantile`):** For scale variables, all 9 R `stats::quantile` types ($q \in \lbrace 1, \dots, 9 \rbrace$, default $q = 7$) are evaluated directly via `jasp_stats.quantiles.r_quantile` (Tier 1 Chapter 1). For ordinal variables mapped to 1-based category ranks, `ordinal_quantile_type` preserves types `1` and `3` and falls back to type `3` for all other types (emitting an informational footnote).
- **Mode (`compute_mode_continuous`, `compute_mode_discrete`):** For nominal/ordinal data, returns the highest-frequency level (breaking ties by canonical factor level order and flagging multimodality when $> 1$ level ties). For continuous scale data ($n \ge 2$ with positive range), evaluates an FFT Gaussian KDE on $N = 2^{15} = 32768$ grid points (`fft_gaussian_kde` with Silverman bandwidth `bw_nrd0`), taking $\arg\max_x \hat{f}(x)$ and counting distinct interior local maxima exceeding $10^{-4} \max \hat{f}$.
- **Confidence intervals (`mean_ci`, `sd_ci`, `variance_ci`, `_bootstrap_stat_ci`):** At coverage $1 - \alpha$:
  - `oneSampleTTest` mean CI (requires $> 2$ unique values): $\bar{x} \pm t_{1 - \alpha/2, n - 1} s / \sqrt{n}$.
  - `normalModel` mean CI: $\bar{x} \pm z_{1 - \alpha/2} s / \sqrt{n}$.
  - `chiSquaredModel` variance and SD CIs (with $\nu = n - 1$):

```math
\mathrm{CI}_{1-\alpha}(\sigma^2) = \left[\frac{\nu s^2}{\chi^2_{1 - \alpha/2,\;\nu}},\; \frac{\nu s^2}{\chi^2_{\alpha/2,\;\nu}}\right], \qquad \mathrm{CI}_{1-\alpha}(\sigma) = \left[s\sqrt{\frac{\nu}{\chi^2_{1 - \alpha/2,\;\nu}}},\; s\sqrt{\frac{\nu}{\chi^2_{\alpha/2,\;\nu}}}\right]. \tag{1.5}
```

  - `bootstrap` CIs: deterministic chunked nonparametric percentile bootstrap (`blake2b`-seeded from `"{stat_kind}:{var}:{level}"`, $B$ resamples, default $B = 1000$, Hyndman–Fan type 7 quantiles at $\alpha/2$ and $1 - \alpha/2$; guarded at $n \le 50000$).
- **Normality test (`shapiro_wilk`):** Delegates to `jasp_stats.normality.shapiro_wilk` (Royston AS R94, $3 \le n \le 5000$, Tier 1 Chapter 1).
- **Association matrices (`association_matrix`):** Computes symmetric sample covariance or Pearson correlation matrices across scale variables under R `use` modes `"everything"`, `"complete.obs"`, and `"pairwise.complete.obs"`.
- **Stem-and-leaf (`stem_and_leaf`):** Direct port of R `graphics::stem` (Becker, Chambers & Wilks, 1988), choosing step multiplier $\mu \in \lbrace 5, 10, 20 \rbrace$ and decimal shift `pdigits` from sample size $n$ and range scaled by `stem_and_leaf_scale`, capped at 2,000 stem rows and `width - 10` leaves per stem.

### 1.2 Time Series Descriptives (`DescriptivesTimeSeries`)

Given ordered observations $y_1, \dots, y_T$ (sorted stably by parsed numeric or date `time` column, or spreadsheet row order when omitted/invalid) and optional row, numeric-time, or UTC date filtering:

- **Summary moments (`compute_ts_descriptives_step`):** Computes valid/missing counts, mean, SD, variance, range, min, max, first (`Start`) and last (`End`) finite values, and complete-pair lag-1 Pearson autocorrelation $r_1 = \mathrm{cor}(y_{2:T}, y_{1:T-1})$ over finite adjacent pairs $(y_t, y_{t-1})$.
- **Sample ACF and Durbin–Levinson PACF (`compute_sample_acf`, `compute_sample_pacf` in `jasp_stats.timeseries`):** After resolving missing values via `complete_series` (`"listwise"` drops missing steps; `"longest"` selects the longest contiguous finite block), centered rescaled residuals $d_t = (y_t - \bar{y}) / \max_s \lvert y_s - \bar{y} \rvert$ yield R-parity sample autocorrelation and partial autocorrelation up to $L = \min(\mathrm{maxLag}, n - 1)$ (Tier 1 Chapter 3):

```math
\hat{\rho}(k) = \frac{\sum_{t=1}^{n-k} d_t d_{t+k}}{\sum_{t=1}^{n} d_t^2}, \qquad \hat{\phi}_{kk} = \frac{\hat{\rho}(k) - \sum_{j=1}^{k-1} \hat{\phi}_{k-1,j}\hat{\rho}(k-j)}{1 - \sum_{j=1}^{k-1} \hat{\phi}_{k-1,j}\hat{\rho}(j)}. \tag{1.6}
```

- **Confidence bounds (`build_acf_pacf_step`, `compute_acf_bartlett_bounds`):** With $z = \Phi^{-1}(0.5 + 0.5 c)$ at level $c$:
  - White noise (always used for PACF, default for ACF): $\pm z / \sqrt{n}$.
  - Bartlett moving-average MA$(k-1)$ bounds (`acfCiType = "movingAverage"`):

```math
\pm z \sqrt{\frac{1 + 2 \sum_{j=1}^{k-1} \hat{\rho}(j)^2}{n}}, \qquad k = 1, \dots, L. \tag{1.7}
```

- **Lag plot smoother (`fit_smoother_1d`):** Plots $(y_{t-k}, y_t)$ with either OLS linear regression (`"linear"`) or Cleveland degree-2 tricube LOESS (`"smooth"`, span $0.75$, exact trace $\mathrm{df}_{\mathrm{eff}} = \delta_1^2 / \delta_2$ for $n \le 800$ and local weighted covariance for $n > 800$, Tier 1 Chapter 3) and pointwise Student $t$ confidence bands.

### 1.3 Flexplot (`flexplot`)

`flexplot.py` delegates to `jasp_graphs.flexplot.render_flexplot` paired with `jasp_stats.timeseries.fit_smoother_1d`:

- **Continuous binning (`bin_continuous`):** Numeric paneling/secondary variables are discretized into 3 ordered intervals (`[a, b]`, `(b, c]`, `(c, d]`) using Hyndman–Fan type 7 tertiles ($p \in \lbrace 1/3, 2/3 \rbrace$), falling back to equal-width bins when ties collapse quantile cuts.
- **Categorical summaries (`compute_panel_summary`):** For categorical predictors, central points and vertical bars show `(median, Q1, Q3)` (`"Quartiles"`), `(mean, mean - SD, mean + SD)` (`"Standard deviations"`), or `(mean, mean - t_crit * SE, mean + t_crit * SE)` at 95% confidence (`"Standard errors"`).
- **Beeswarm jitter (`beeswarm_offsets`):** Horizontal point offsets scale deterministic uniform jitter $\mathrm{Uniform}(-j_x, j_x)$ by normalized FFT Gaussian KDE density $\mathrm{clip}(\hat{f}(y_i) / \max \hat{f}, 0.15, 1.0)$.
- **Fitted curves & ghost lines:** Numeric predictors fit `"Loess"` (span $0.75$), `"Regression"` (degree 1), `"Quadratic"` (degree 2), `"Cubic"` (degree 3), or `"None"`, with optional pointwise 95% $t$ bands (`confidence`) and reference-panel ghost curves (`ghost`) overlaid across faceted panels.

### 1.4 Raincloud Plots (`raincloudPlots`)

- **Half-violin KDE (`build_raincloud_plot_step`):** For each observed `(primary, secondary)` cloud with $n \ge 2$ and nonzero range, evaluates `fft_gaussian_kde` (`n_grid = 128`, `cut = 1.5`) with bandwidth $h = \mathrm{bw}_{\mathrm{nrd0}}(y) \cdot \mathrm{vioSmoothing}$, trims the grid to $[\min y, \max y]$, and normalizes peak density to $\min(0.45, 0.45 \cdot \mathrm{vioHeight})$.
- **Tukey boxplot (`_tukey_box_stats`):** Exact type 7 quartiles $(Q_1, Q_2, Q_3)$ with whiskers extending to the most extreme observations inside $[Q_1 - 1.5 \mathrm{IQR}, Q_3 + 1.5 \mathrm{IQR}]$.
- **Between-subject vs. Cousineau–Morey (2008) within-subject mean intervals (`_compute_raincloud_intervals`):** When `observationId` is assigned and any subject spans multiple levels of `primaryFactor` or `secondaryFactor`, raw scores are subject-normalized within between-subject cells $b$ across $K \ge 2$ within-subject cells:

```math
y_{ij}^{\ast} = y_{ij} - \bar{y}_{i \cdot}^{(b)} + \bar{y}_{\cdot \cdot}^{(b)}, \qquad s_{\mathrm{adj}} = \sqrt{\frac{K}{K - 1}}\, s\!\left(y^{\ast}\right), \qquad \mathrm{SE}_{\mathrm{adj}} = \frac{s_{\mathrm{adj}}}{\sqrt{n}}, \tag{1.8}
```

and mean intervals use $\bar{y} \pm h$ with $h = s_{\mathrm{adj}}$ (`"sd"`), $h = \mathrm{SE}_{\mathrm{adj}}$ (`"se"`), or $h = t_{0.5 + 0.5 c, n - 1} \mathrm{SE}_{\mathrm{adj}}$ (`"ci"`). Between-subject designs use unadjusted cell $s$ and $\mathrm{SE}$.

### 1.5 Plot Builder (`jaspPlotBuilder`)

Supports arbitrary multi-tab layered graphics (standard wide data or repeated-measures wide-to-long pivoting via `_build_rm_long_frame`) composed in user-specified `layerOrder`:

- **Distributions & summaries:** Histograms (`manual` bin count via `histogram_bin_edges`), FFT KDE overlays (`count` scaled by $n \cdot \Delta x$ or `scaled` normalized to peak 1), Tukey boxplots with configurable whisker multiplier `outlierCoefBoxplotPlotBuilder` (default $1.5$), symmetric violins with configurable type 7 quantile lines, group summaries (`count`, `sum`, `mean`, `median`) rendered as bars/dashes/dots/lines/areas/text values, and stacked absolute/relative proportions.
- **Error bars, ribbons & smoothers:** Per-group range $[\min, \max]$, $\bar{y} \pm s$, $\bar{y} \pm \mathrm{SE}$, and $\bar{y} \pm t_{0.975, n - 1} \mathrm{SE}$ as capped error bars or shaded ribbons; 1D smoothers (`lm`, `loess`) via `fit_smoother_1d`.
- **Confidence ellipses (`_compute_stat_ellipse`):** Closed 64-segment bivariate ellipses centered at $(\bar{x}, \bar{y})$ using eigendecomposition of scale-normalized sample covariance with radius $\sqrt{2 F_{2, n - 2}(\text{level})}$ (`"t"`, default), $\sqrt{\chi^2_2(\text{level})}$ (`"norm"`), or Euclidean circle radius `level` (`"euclid"`).

---

## 2. QML Option Mapping & Defaults

| Analysis | UI / QML Option(s) | Python Field(s) | Default | Role & Dispatch |
|---|---|---|---|---|
| `Descriptives` | `variables`, `splitBy`, `descriptivesTableTransposed` | `variables`, `split_by`, `transposed` | `[]`, `""`, `False` | Target variables, optional factor split, table orientation (`False` = stats as rows). |
| `Descriptives` | `valid`, `missing`, `meanArithmetic`, `sd`, `minimum`, `maximum` | `valid`, `missing`, `mean_arithmetic`, `sd`, `minimum`, `maximum` | `True` | Active default summary rows; all other central tendency/dispersion/normality options default to `False`. |
| `Descriptives` | `quantilesType`, `quartiles`, `quantilesForEqualGroups*`, `percentiles`, `percentileValues` | `quantiles_type`, `quartiles`, `quantiles_for_equal_groups*`, `percentiles`, `percentile_values` | `7`, `False`, `4`, `False`, `[]` | Hyndman–Fan quantile algorithm (1–9); ordinal falls back to type 3 unless 1 or 3. |
| `Descriptives` | `meanCi*`, `sdCi*`, `varianceCi*`, `ciBootstrapSamples` | `mean_ci*`, `sd_ci*`, `variance_ci*`, `ci_bootstrap_samples` | `False`, `0.95`, `"oneSampleTTest"` / `"chiSquaredModel"`, `1000` | Parametric $t$/normal/$\chi^2$ or chunked percentile bootstrap CIs. |
| `Descriptives` | `covariance`, `correlation`, `associationMatrixUse` | `covariance`, `correlation`, `association_matrix_use` | `False`, `False`, `"everything"` | Pairwise/listwise/all-obs association matrices (requires $\ge 2$ scale variables). |
| `Descriptives` | `frequencyTables*`, `stemAndLeaf*` | `frequency_tables*`, `stem_and_leaf*` | `False`, max `10`, scale `1.0` | Additional tables; variables with $> \text{max}$ distinct values omitted with callout/footnote. |
| `Descriptives` | `distributionPlots`, `correlationPlots`, `boxPlot*`, `intervalPlot`, `pieChart`, `dotPlot`, `qqPlot*`, `scatterPlot*`, `paretoPlot*`, `likertPlot*`, `densityPlot*`, `heatmapPlot*` | Matching `snake_case` fields (`color_palette = "colorblind"`, bin rule `"sturges"`, manual `30`) | All plot toggles `False` | Delegated to `plots.py` & `jasp_graphs`; optional row/column guards protect heavy point plots. |
| `DescriptivesTimeSeries` | `dependent`, `time`, `descriptivesTableTransposed` | `dependent`, `time`, `descriptives_table_transposed` | `""`, `""`, `False` | Series variable, optional numeric/date time index, table orientation. |
| `DescriptivesTimeSeries` | `filter`, `filterBy`, `rowStart/End`, `timeStart/End`, `dateStart/End` | `filter`, `filter_by`, `row_*`, `time_*`, `date_*` | `False`, `"row"`, `1`–`100`, `""` | Subsetting by spreadsheet row, numeric time, or UTC `YYYY-MM-DD` dates (date-only end is inclusive via `+86400s` exclusive upper bound). |
| `DescriptivesTimeSeries` | `timeSeriesPlot*`, `lagPlot*`, `acf*`, `pacf*` | Matching `snake_case` fields | TS plot `True` (`"both"`, `"none"`), others `False`; `lag=1`, `max_lag=10`, `ci_level=0.95`, `"whiteNoise"`, `"listwise"` | Time series plot with optional marginal density/histogram, lag plot with LOESS/linear fit, ACF/PACF stem plots. |
| `flexplot` | `dependent`, `variables`, `paneledVars`, `alpha`, `jitx`, `jity`, `confidence`, `type`, `intervals`, `palette`, `bw`, `ghost`, `name*` | Matching `snake_case` fields | `alpha=0.4`, `jitx=0.1`, `jity=0.0`, `confidence=False`, `type="Loess"`, `intervals="Quartiles"`, `ghost=True`, `600x450` | Up to 2 predictors and 2 panel variables; `fittedLineType`/`ghostLine` aliases accepted. |
| `raincloudPlots` | `dependentVariables`, `primaryFactor`, `secondaryFactor`, `covariate`, `observationId` | Matching `snake_case` fields | `[]` / `""` | One raincloud plot (and optional statistics table) per dependent variable; `observationId` requires `primaryFactor`. |
| `raincloudPlots` | `showVio/Box/Point`, `vio*`, `box*`, `point*`, `horizontal`, `mean*`, `meanInterval*`, `customizationTable` | Matching `snake_case` fields | `show_vio/box/point=True`, `vio_smoothing=1.0`, `mean_ci_width=0.95`, `600x350` | `vio_smoothing` normalizes PercentField (`100` to `1.0`); `customizationTable` supplies per-cloud L/R orientation, custom intervals, and custom colors. |
| `jaspPlotBuilder` | `PlotBuilderTab` (list of `PlotBuilderTabSpec`), `rowSpecifications`, `fullRowSpecifications`, `getCommonLegend`, `layoutWidth/Height`, `plotSpacing` | `plot_builder_tab`, `row_specifications`, `full_row_specifications`, `get_common_legend`, `layout_*`, `plot_spacing` | 1 default tab (`isRM="noRM"`, `deleteNAListwise=True`, `380x300`), layout `500x500`, spacing `10` | Per-tab geometries, faceting (`columns/rows` or `grid`), annotations, pairwise brackets, plus combined multi-tab Vega-Lite grid. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Variable measure types & factor level preservation:** `Descriptives` resolves measure types (`scale`, `ordinal`, `nominal`, `unstructured`) from `variables.types`, column metadata, or Polars dtype. Across all 5 analyses, categorical levels are extracted via `jasp.factor_levels(series, observed_only=False)` (preserving Polars `Enum` manifest ordering rather than alphabetical sorting).
2. **Missing values & time parsing:**
   - `Descriptives` computes univariate summaries per `(variable, split_level)` dropping missing values for that variable; rows missing `splitBy` are excluded with an explicit row-count footnote. `unstructured` text columns (and `nominal` columns without `mode`) take a zero-materialization lazy Polars count path.
   - `DescriptivesTimeSeries` interprets `time` via `jasp.time.interpret_time_values`; missing, ambiguous, year-month-conflicting, or inconsistent date formats fall back to spreadsheet row order with a warning callout naming the first 5 affected rows. Unsorted valid time columns are stably sorted (preserving row order within ties) with an info callout.
   - `raincloudPlots` filters missing factor/covariate/ID rows first (reporting `N_Total`), then removes non-finite DV rows per dependent variable (reporting excluded DV counts in captions/footnotes).
   - `jaspPlotBuilder` drops missing values across active plotting/faceting columns (excluding optional data labels); RM mode supports listwise deletion before wide-to-long pivoting (`deleteNAListwise`).
3. **Resource guardrails (`report.optional`):** `Descriptives` guards heavy operations with `max_rows` / `max_cols` limits: bootstrap CIs ($50000$ rows), stem-and-leaf ($50000$ rows), correlation matrix plot ($50000$ rows, $10$ scale vars; downsamples scatter panels above $1500$ points), jittered boxplots ($50000$ rows; pure box/violin unlimited), Q-Q plots ($100000$ rows), dot plots ($5000$ rows), and pairwise scatter plots ($50000$ rows, $8$ scale vars).
4. **Content-addressed step caching (`@jasp.step`):**
   - `Descriptives` loops over `(variable, split_level)` outside `@jasp.step`, projecting only `[var, split_by]` and normalizing inactive option arguments to `None`/`False`; continuous mode, Shapiro–Wilk, and bootstrap CIs run in separate steps so toggling one option never invalidates others.
   - `raincloudPlots` loops over `dependentVariables` outside `build_raincloud_plot_step` and `compute_raincloud_stats_step`, projecting only `[dv] + extra_cols`.
   - `jaspPlotBuilder` loops over `PlotBuilderTab` outside `build_plot_builder_tab_step`, projecting only `tab.referenced_columns()` and stripping the UI-only tab label (`value`) via `canonical_render_spec_json()` so renaming or reordering tabs hits the CAS cache cleanly.
   - All node IDs use `safe_slug_id` and all labels decode D11 tokens via `data.display_name()` / `jasp.decode()`.

---

## 4. Output Tables, Plots & Footnotes

- **`Descriptives`:** Main `Descriptive Statistics` table (default stats-as-rows or transposed variables-as-rows) with footnotes for excluded `splitBy` NAs, identical values, empty-set infimum/supremum ($\infty / -\infty$), multimodality, non-positive geometric/harmonic means, and ordinal quantile-type fallback; optional `Covariance` and `Correlation` tables; per-variable `Frequencies` tables (with `Frequency`, `Percent`, `Valid Percent`, `Cumulative Percent`, `Missing`, `Total`, and omitted-variable notice); `Stem and Leaf` tables with decimal-point footnote; plus up to 12 interactive Vega-Lite v6 plot families (histograms/barplots with optional FD 10,000-bin cap caption, upper-triangle correlation matrix, box/violin/jitter, 95% normal interval plot, pie, stacked dot, standardized Q-Q with optional CI band, pairwise scatter with linear/LOESS fit + marginals, Pareto with optional 80% rule, centered diverging Likert, grouped frequency density/histogram, and 2D tile heatmap).
- **`DescriptivesTimeSeries`:** `Descriptive Statistics` table (11 statistics including `Start`, `End`, and `Lag 1 Autocorrelation`), diagnostic callouts for time parsing/sorting/row-filter gaps, interactive time series plot (with optional marginal density/histogram and semantic/temporal formatting), lag plot with linear/LOESS smoother, and ACF/PACF stem plots with white-noise or Bartlett MA bounds and missing-value notes.
- **`flexplot`:** Single Vega-Lite v6 `Flexplot` (univariate histogram/bar plot, bivariate scatter/beeswarm with smoother or summary intervals, or multi-panel faceted layout with ghost lines) citing Fife (2022).
- **`raincloudPlots`:** Per-DV interactive Vega-Lite v6 raincloud plot (optional ID connecting lines, half-violin KDE, Tukey boxplot, jittered points colored by group or continuous/discrete covariate, mean diamonds/lines/intervals) with dynamic diagnostic captions, plus optional per-DV `Statistics` tables (N, Tukey 5-number summary, mean, CI/SE/SD or custom interval) with sample-size footnotes.
- **`jaspPlotBuilder`:** One Vega-Lite v6 plot per populated tab (single-panel charts include `_row_id` `jasp_select` brushing), an `Available Plot IDs` info callout, and an optional `Combined Plot Grid` composing `rowSpecifications` (column stacks) and `fullRowSpecifications` (row strips) with automatic selection stripping, dataset hoisting, and optional harmonized common legend (`getCommonLegend`).

---

## 5. Known Differences vs. `jaspDescriptives` R & R Packages

| Area | `jaspDescriptives` R + `stats` / `ggplot2` / `flexplot` | `jasp-descriptives` (Python NEO) |
|---|---|---|
| **Continuous Mode Estimation** | Uses `diff(re) > 1` on `density(n=2^15)` grid, which can shift interior peaks by one step, miss boundary peaks (e.g., exponential), and count numerical ripples as multiple modes. | Uses exact `argmax(y_grid)` on an FFT KDE of $2^{15}$ grid points and requires interior local maxima to exceed $10^{-4}\max \hat{f}$ (`compute_mode_continuous`). |
| **Extreme-Scale Numerical Stability** | Raw `var`, `sd`, `cor`, `loess`, and `acf` can overflow or lose precision for values near $10^{\pm 200}$. | Uses centered max-abs rescaling in `jasp_stats.moments`, `skewness_spss`, `kurtosis_spss`, `loess_1d`, and `compute_sample_acf`. |
| **Bootstrap CI Resampling** | Uses R `boot` with global R RNG state. | Uses deterministic chunked NumPy `default_rng` seeded via `blake2b` per `(stat, var, level)` with ~8 MiB memory cap and a 50,000-row guardrail. |
| **Plot Rendering & Interactivity** | Static `ggplot2` / `cowplot` raster graphics. | Theme-free Vega-Lite v6 specs via Altair/`jasp-graphs` with row-level `jasp_select` brushing, tooltips, and strict VL6 multi-panel composition (`strip_selection_params`). |
| **Plot Builder Combined Grid** | `ggpubr::ggarrange` / `cowplot` with arbitrary relative width/height ratios and `theme_*` overrides. | Vega-Lite v6 `hconcat`/`vconcat` layout with unified common-legend harmonization when embedded views share a discrete color domain; specs remain theme-free for frontend theming. |
