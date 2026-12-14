"""Diagnostic checks of every registered capability (plan phase 7b).

Compiled from the wrappers (`src/agent/tools/`), the validation checks (`src/agent/checks_*.py`) and the figures of
the result panel (`src/agent/rendering.py`). `available` lists checks already computed or shown, with where they are
and the key of the metric, table or figure (for warnings and blocking checks, a fragment of their text);
`not_verified` lists assumptions no capability checks automatically. Nothing here computes anything.
"""
from __future__ import annotations


METRIC, TABLE, FIGURE = "metric", "table", "figure in the panel"
WARNING, BLOCKING = "warning", "blocking check before the calculation"

INDEPENDENCE = "independence of the observations"
RESIDUALS = ("normality of the residuals (graphical only, no test)", "constant variance of the residuals (graphical only, no test)",
             "independence of the residuals")
OTHER_RULES = "other signal rules (trend, cycles, stratification) not applied"
EXCLUDED = ("values excluded from the chart", METRIC, "n_excluded")
APPROXIMATION = ("normal approximation unreliable with fewer than 5 successes or failures", WARNING,
                 "Fewer than 5 successes or failures")
MISSING_OUTCOME = ("rows with a missing outcome excluded", METRIC, "rows_excluded_missing_outcome")
PROPORTIONS_INTERVAL = ("confidence interval of the difference of the proportions", METRIC, "ci_low")
ANOVA_RESIDUALS = (("residuals versus fitted values", FIGURE, "residuals_vs_fitted"),
                   ("Q-Q plot of the residuals", FIGURE, "qq_residuals"))
ANOVA_NOT_VERIFIED = ("homogeneity of variances between groups (no test)",
                      "normality of the residuals (graphical only, no test)", INDEPENDENCE)
REGRESSION = (("residuals versus fitted values", FIGURE, "residuals_vs_fitted"),
              ("observed versus predicted values", FIGURE, "observed_vs_predicted"),
              ("Q-Q plot of the residuals", FIGURE, "qq_residuals"),
              ("R², RMSE and MAE", METRIC, "r_squared"),
              ("coefficients with confidence intervals", TABLE, "coefficients"))
REGRESSION_NOT_VERIFIED = (*RESIDUALS, "influential points")
NORMALITY_FIGURES = (("histogram with normal curve", FIGURE, "histogram"), ("Q-Q plot", FIGURE, "qq_plot"))
# chart reading, phase B: what the figures of the analysis panels draw
QQ_READING = (("observed against normal quantiles of the Q-Q plot, in standard deviations", TABLE, "qq_quantiles"),
              ("every bar of the histogram and its number of peaks", TABLE, "histogram_bins"),
              ("technical measures behind the reading", TABLE, "shape_measures"))
BOX_READING = (("boxes by group with fences, points beyond the whiskers and standard deviation", TABLE, "group_shape"),
               ("largest / smallest standard deviation", METRIC, "spread_ratio"))
PAIRED_READING = (("pairs going up, down or unchanged", METRIC, "n_increased"),
                  ("quartiles of the differences", METRIC, "diff_q1"),
                  ("shape of the differences and link with the starting value", TABLE, "shape_measures"))
# chart reading, phase C: residual charts and the pattern within the limits of the control charts
RESIDUAL_READING = (("smooth line of the residuals against the fitted values with their spread in thirds, or median and "
                     "quartiles of each column", TABLE, "residual_curve"),
                    ("residuals beyond 2 and 3 residual standard deviations", METRIC, "n_std_residual_above_2"),
                    ("normal quantiles of the residuals, in standard deviations", TABLE, "qq_quantiles"),
                    ("technical measures behind the reading", TABLE, "shape_measures"))
PATTERN_READING = (("pattern within the limits: blocks, gradual trend, segments with a different mean, isolated points "
                    "(a description, not a signal)", TABLE, "series_blocks"),
                   ("share of points within 1, 2 and 3 sigma of the centre line", TABLE, "zone_shares"))
DOE_MAPPING = (("low/high assignment of the levels with its basis", TABLE, "level_mapping"),
               ("incomplete or unbalanced design", WARNING, "is not a balanced complete factorial"))
DOE_NOT_VERIFIED = ("statistical significance of the effects (no p-value)",
                    "low/high assignment by alphabetical or numeric order, to be confirmed")

DIAGNOSTICS: dict[str, dict[str, tuple]] = {
    "numeric_summary": {
        "available": (("missing values, skewness and kurtosis per column", TABLE, "numeric_summary"),),
        "not_verified": ()},
    "data_quality_profile": {
        "available": (("column types", TABLE, "column_types"), ("missing values per column", TABLE, "missing_values"),
                      ("duplicate rows", METRIC, "duplicate_rows"),
                      ("constant and quasi-constant columns", METRIC, "quasi_constant_column_count")),
        "not_verified": ("suitability of the data for a specific statistical method",)},
    "categorical_summary": {
        "available": (("missing values and distinct values per column", TABLE, "categorical_summary"),),
        "not_verified": ()},
    "grouped_numeric_summary": {
        "available": (("rows excluded because of missing values", METRIC, "rows_excluded"),
                      ("sample size per group", TABLE, "grouped_summary")),
        "not_verified": ("statistical differences between groups (descriptive summary, no test)",)},
    "iqr_outliers": {
        "available": (("IQR thresholds and counts per column", TABLE, "iqr_outliers"),),
        "not_verified": ("rows involved and cause of the values outside the thresholds",)},
    "normality_shapiro": {
        "available": (*NORMALITY_FIGURES, ("test limited to the first 5000 values", WARNING, "5000"), *QQ_READING),
        "not_verified": (INDEPENDENCE,)},
    "normality_anderson": {
        "available": (("critical values per significance level", TABLE, "anderson_levels"), *NORMALITY_FIGURES,
                      *QQ_READING),
        "not_verified": (INDEPENDENCE,)},
    "one_sample_ttest": {
        "available": (("confidence interval of the mean", METRIC, "ci_low"),
                      ("effect size (Cohen's d)", METRIC, "cohen_d")),
        "not_verified": ("normality of the variable (or sufficient sample size)", INDEPENDENCE)},
    "chi_square_test_dataset": {
        "available": (("observed and expected counts", TABLE, "observed"),
                      ("adjusted standardized residuals", TABLE, "residuals"),
                      ("share of expected counts below 5", METRIC, "share_cells_expected_below_5"),
                      ("sparse expected counts", WARNING, "approximation may be unreliable"),
                      ("observed shares", FIGURE, "column_shares")),
        "not_verified": (INDEPENDENCE,)},
    "two_sample_ttest": {
        "available": (("confidence interval of the difference of the means", METRIC, "ci_low"),
                      ("Levene test on the equality of variances", METRIC, "levene_p_value"),
                      ("effect size (Cohen's d)", METRIC, "cohen_d"),
                      ("summary by group", TABLE, "group_summary"), ("box plot by group", FIGURE, "plot"),
                      *BOX_READING),
        "not_verified": ("normality in each group", "independence of the observations and of the groups")},
    "mann_whitney_test": {
        "available": (("medians by group", TABLE, "group_summary"), ("box plot by group", FIGURE, "plot"),
                      *BOX_READING),
        "not_verified": ("similar shape of the two distributions (to read it as a difference of medians)",
                         "independence of the observations and of the groups")},
    "paired_ttest": {
        "available": (("confidence interval of the mean difference", METRIC, "ci_low"),
                      ("effect size for paired data", METRIC, "cohen_dz"),
                      ("before/after chart", FIGURE, "before_after"),
                      ("incomplete pairs excluded", WARNING, "incomplete, non-numeric or infinite pair"),
                      *PAIRED_READING),
        "not_verified": ("normality of the differences", "independence between the pairs")},
    "wilcoxon_test": {
        "available": (("before/after chart", FIGURE, "before_after"),
                      ("low power with fewer than 6 non-zero differences", WARNING, "Fewer than 6 non-zero differences"),
                      *PAIRED_READING),
        "not_verified": ("symmetry of the distribution of the differences", "independence between the pairs")},
    "one_proportion_test_counts": {
        "available": (APPROXIMATION,),
        "not_verified": (INDEPENDENCE,)},
    "two_proportion_test_counts": {
        "available": (APPROXIMATION, PROPORTIONS_INTERVAL),
        "not_verified": ("independence of the observations and of the two groups",)},
    "one_proportion_test_dataset": {
        "available": (APPROXIMATION, MISSING_OUTCOME),
        "not_verified": (INDEPENDENCE,)},
    "two_proportion_test_dataset": {
        "available": (APPROXIMATION, PROPORTIONS_INTERVAL, MISSING_OUTCOME),
        "not_verified": ("independence of the observations and of the two groups",)},
    "one_way_anova": {
        "available": (*ANOVA_RESIDUALS, ("box plot by group", FIGURE, "boxplot"),
                      ("Tukey post-hoc comparisons", TABLE, "tukey_table"), *BOX_READING, *RESIDUAL_READING),
        "not_verified": ANOVA_NOT_VERIFIED},
    "two_way_anova": {
        "available": (*ANOVA_RESIDUALS, ("main effects and interaction chart", FIGURE, "interaction"),
                      ("unbalanced design", WARNING, "unbalanced"),
                      ("mean of every cell of the interaction chart", TABLE, "cell_means"),
                      ("lines of the interaction chart: parallel, crossing or neither", METRIC, "lines_reading"),
                      ("effect of the first factor changing direction", METRIC, "effect_reversal"), *RESIDUAL_READING),
        "not_verified": (*ANOVA_NOT_VERIFIED, "comparisons between single levels (no post-hoc)")},
    "correlation_matrix": {
        "available": (("pairwise p-values", TABLE, "p_values"), ("complete rows used", METRIC, "n"),
                      ("correlation heatmap", FIGURE, "correlation_heatmap"),
                      ("pairs with a possible link that is not a straight line", TABLE, "nonlinear_pairs")),
        "not_verified": ("linearity of the relationship (for Pearson) and influential points",)},
    "simple_linear_regression": {
        "available": (("regression line", FIGURE, "regression_line"), *REGRESSION,
                      ("smooth curve of Y against X and whether the straight line follows it", TABLE, "xy_curve"),
                      *RESIDUAL_READING),
        "not_verified": REGRESSION_NOT_VERIFIED},
    "multiple_linear_regression": {
        "available": (*REGRESSION, ("VIF of the predictors (warning if > 5)", TABLE, "vif"),
                      ("dummy coding of the non-numeric predictors", TABLE, "encoding"), *RESIDUAL_READING),
        "not_verified": REGRESSION_NOT_VERIFIED},
    "multiple_regression_selection": {
        "available": (("reading of every candidate column with its p-values and the R² it adds", TABLE, "candidates"),
                      ("steps of the forward selection", TABLE, "steps"),
                      ("columns refused at a step, with the reason", TABLE, "not_tested"),
                      ("whether the column limit of the regression stopped the method", METRIC,
                       "column_limit_reached"),
                      ("coefficients of the final model", TABLE, "coefficients"),
                      ("VIF of the final model (warning if > 5)", TABLE, "vif"), *RESIDUAL_READING),
        "not_verified": (*REGRESSION_NOT_VERIFIED,
                         "that the provisional criterion of the application is the best choice for these data")},
    "logistic_regression": {
        "available": (("odds ratios with confidence intervals", TABLE, "coefficients"),
                      ("likelihood-ratio tests by column", TABLE, "columns"),
                      ("VIF of encoded terms", TABLE, "vif"),
                      ("observed and predicted event shares", FIGURE, "event_shares")),
        "not_verified": (INDEPENDENCE, "linearity of numeric effects on the log odds", "external validation")},
    "logistic_regression_selection": {
        "available": (("reading of every candidate", TABLE, "candidates"),
                      ("forward likelihood-ratio comparisons", TABLE, "steps"),
                      ("columns refused and the reason", TABLE, "not_tested"),
                      ("VIF of encoded terms in the final model", TABLE, "vif")),
        "not_verified": (INDEPENDENCE, "linearity of numeric effects on the log odds", "external validation")},
    "pareto_analysis": {
        "available": (("cumulative percentages and vital few", TABLE, "pareto"), ("Pareto chart", FIGURE, "pareto_chart")),
        "not_verified": ("root causes of the categories (the Pareto ranks, it does not explain)",)},
    "imr_chart": {
        "available": (("implemented rules: points outside the limits and 8 consecutive points on the same side (I chart), "
                       "points outside the limits (MR chart)", TABLE, "violations_individual"),
                      ("number of signals", METRIC, "violations_total"), ("I and MR charts", FIGURE, "i_chart"),
                      *PATTERN_READING),
        "not_verified": ("chronological order of the observations (declared by the user)", OTHER_RULES,
                         "normality and independence of the individual measurements")},
    "xbar_r_chart": {
        "available": (("implemented rules: points outside the limits and 8 consecutive points on the same side (Xbar chart), "
                       "points outside the limits (R chart)", TABLE, "violations_xbar"),
                      ("number of signals", METRIC, "violations_total"), ("Xbar and R charts", FIGURE, "xbar_chart"),
                      *PATTERN_READING),
        "not_verified": ("rationality of the subgroups and their order (declared by the user)", OTHER_RULES)},
    "p_chart": {
        "available": (("implemented rule: points outside the variable limits", TABLE, "violations"),
                      ("number of signals", METRIC, "violations_total"), ("P chart", FIGURE, "p_chart"),
                      *PATTERN_READING),
        "not_verified": ("order of the samples (declared by the user)", "independence of the inspected units",
                         OTHER_RULES)},
    "c_chart": {
        "available": (("implemented rules: points outside the limits and 8 consecutive points on the same side", TABLE,
                       "violations"), ("number of signals", METRIC, "violations_total"), ("C chart", FIGURE, "c_chart"),
                      *PATTERN_READING),
        "not_verified": ("constant defect opportunity and order of the units (declared by the user)",
                         "Poisson distribution of the counts", OTHER_RULES)},
    "normal_capability": {
        "available": (("Shapiro-Wilk normality screening up to 5000 values", METRIC, "normality_p_value"),
                      ("histogram with the specification limits", FIGURE, "capability_histogram"),
                      ("Q-Q plot", FIGURE, "qq_plot"), ("target outside the limits", WARNING, "outside the specification limits"),
                      ("values observed outside the limits, count and ppm", METRIC, "observed_ppm_outside"),
                      ("normal estimate beyond each limit", METRIC, "estimated_ppm_above_usl"),
                      ("position of the mean between the limits", METRIC, "mean_offset_from_center_sd"), *QQ_READING),
        "not_verified": ("process stability (no control chart in this analysis)",
                         "variability within the subgroups (a single overall standard deviation: Cp = Pp, Cpk = Ppk)",
                         "normality beyond 5000 values (test not computed)")},
    "cause_effect_matrix": {
        "available": (("scores allowed only 0, 1, 3 and 9, no missing cells", BLOCKING, "0, 1, 3 and 9"),
                      ("weighted scores and ranking", TABLE, "weighted_scores")),
        "not_verified": ("scores and weights (judgments of the user)",)},
    "fmea_rpn": {
        "available": (("complete integer ratings from 1 to 10", BLOCKING, "values from 1 to 10"),
                      ("RPN ranking and criticality classes", TABLE, "fmea_ranking"),
                      ("RPN ranking", FIGURE, "rpn_ranking"),
                      ("failure modes with severity 9 or 10", METRIC, "high_severity_count")),
        "not_verified": ("ratings of severity, occurrence and detection (judgments of the user)",)},
    "doe_full_factorial_2level_design": {
        "available": (("number of runs, replicates and randomization", METRIC, "n_runs"),
                      ("run order", FIGURE, "run_order")),
        "not_verified": ()},
    "doe_main_effects": {
        "available": (*DOE_MAPPING, ("main effects chart", FIGURE, "main_effects")),
        "not_verified": DOE_NOT_VERIFIED},
    "doe_two_factor_interactions": {
        "available": (*DOE_MAPPING, ("interaction chart and effects Pareto", FIGURE, "pareto_effects")),
        "not_verified": DOE_NOT_VERIFIED},
    "doe_linear_model": {
        "available": (("R², RMSE and residual degrees of freedom", METRIC, "residual_df"),
                      ("saturated model without inference", WARNING, "saturated"),
                      ("residuals", FIGURE, "residuals"), ("observed versus predicted values", FIGURE, "observed_vs_predicted"),
                      *RESIDUAL_READING),
        "not_verified": ("normality and constant variance of the residuals (graphical only, no test)", "independence of the runs")},
    "doe_response_optimization": {
        "available": (("best observed runs and predicted combinations", TABLE, "best_predicted"),
                      ("chart of the candidate combinations", FIGURE, "optimization")),
        "not_verified": ("experimental confirmation of the predicted optimum", "adequacy of the internally refitted model")},
    "histogram_chart": {
        "available": (EXCLUDED, ("every bar of the figure with counts per group", TABLE, "histogram_bins"),
                      ("location, spread, outer values and values piled at one end", METRIC, "share_at_min_pct"),
                      ("number of peaks", METRIC, "n_peaks"), ("summary per group", TABLE, "group_shape"),
                      ("technical measures behind the reading", TABLE, "shape_measures")),
        "not_verified": ("normality and stability (exploratory chart, no test)",)},
    "boxplot_chart": {
        "available": (EXCLUDED, ("quartiles, fences and points beyond the whiskers per group", TABLE, "box_stats"),
                      ("tallest / shortest box", METRIC, "spread_ratio"), ("groups with fewer than 5 values", METRIC,
                                                                            "n_small_groups")),
        "not_verified": ("differences between groups (exploratory chart, no test)",)},
    "bar_chart": {
        "available": (("missing values as a separate category", METRIC, "n_missing"),
                      ("frequencies and percentages of the 20 most frequent categories", TABLE, "frequencies"),
                      ("categories covering 80% of the rows", METRIC, "n_categories_80pct")),
        "not_verified": ()},
    "scatter_chart": {
        "available": (EXCLUDED, ("smooth curve and spread around it in thirds of X", TABLE, "xy_curve"),
                      ("6 x 6 grid of counts", TABLE, "xy_grid"), ("far points and separate clouds", METRIC, "n_far_points"),
                      ("line per group", TABLE, "group_fit"),
                      ("technical measures behind the reading", TABLE, "shape_measures")),
        "not_verified": ("relationship between the variables (OLS line graphical only, no validated regression)",)},
    "line_chart": {
        "available": (EXCLUDED, ("blocks along X", TABLE, "series_blocks"),
                      ("segments with a different mean (descriptive, not a CUSUM chart)", TABLE, "series_steps"),
                      ("isolated points", TABLE, "series_spikes"), ("means by month, weekday or hour", TABLE,
                                                                     "calendar_profile"),
                      ("spacing of X", METRIC, "n_irregular_gaps"),
                      ("technical measures behind the reading", TABLE, "shape_measures")),
        "not_verified": ("trend and stability (not a control chart)",)},
    "correlation_heatmap": {
        "available": (("complete rows", METRIC, "n_complete_rows"), ("strongest pairs", TABLE, "strong_pairs"),
                      ("pairs with a possible link that is not a straight line", TABLE, "nonlinear_pairs")),
        "not_verified": ("significance of the correlations (no p-value)",)},
}


def diagnostics_for(capability_id: str | None) -> dict[str, list[str]]:
    """Checks available for a validated result and assumptions it does not verify, as short English texts."""
    entry = DIAGNOSTICS.get(capability_id or "", {})
    return {"available": [f"{text} ({where})" for text, where, _ in entry.get("available", ())],
            "not_verified": list(entry.get("not_verified", ()))}
