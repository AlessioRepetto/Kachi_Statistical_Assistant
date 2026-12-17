"""What every registered tool produces: the names of its key values and of its tables, with their columns.

The consultation (`conversation_tools.consult_reference`) shows this list next to each tool it exposes, so the model
can tell whether a tool computes what the user asked for (LANGUAGE_INDEPENDENCE_PLAN.md, decision 2.26). The names are
those the tools produced on the valid case of the test catalogue; values that appear only with other data may be
missing. `tests/test_agent_capability_returns.py` checks that the list equals what the tools produce.
"""
from __future__ import annotations


CAPABILITY_RETURNS: dict[str, dict] = {
    "numeric_summary": {
        "values": ("row_count", "numeric_column_count"),
        "tables": {
            "numeric_summary": ("column", "count", "missing", "mean", "median", "std", "variance", "min", "q1", "q3",
                                "max", "iqr", "skewness", "kurtosis", "mean_ci_low", "mean_ci_high", "share_ci_low",
                                "share_ci_high"),
        },
    },
    "data_quality_profile": {
        "values": ("row_count", "column_count", "duplicate_rows", "duplicate_pct", "columns_with_missing",
                   "constant_column_count", "quasi_constant_column_count"),
        "tables": {
            "column_types": ("column", "dtype", "inferred_type", "non_null", "missing", "missing_pct", "unique_values"),
            "missing_values": ("column", "missing", "missing_pct"),
            "quality_messages": ("message",),
            "constant_columns": ("column",),
            "quasi_constant_columns": ("column", "top_value_share", "threshold_pct"),
        },
    },
    "categorical_summary": {
        "values": ("row_count", "categorical_column_count"),
        "tables": {
            "categorical_summary": ("column", "count", "missing", "n_unique", "top_category", "top_frequency",
                                    "top_percentage"),
        },
    },
    "grouped_numeric_summary": {
        "values": ("rows_used", "rows_excluded", "group_count"),
        "tables": {
            "grouped_summary": ("<group_col>", "count", "mean", "median", "std", "min", "max"),
        },
    },
    "iqr_outliers": {
        "values": ("columns_checked", "columns_with_outliers", "total_outliers_flagged"),
        "tables": {
            "iqr_outliers": ("column", "q1", "q3", "iqr", "lower_limit", "upper_limit", "outlier_count", "outlier_pct"),
        },
    },
    "normality_shapiro": {
        "values": ("n", "test_name", "statistic", "p_value", "alpha", "decision", "n_peaks", "n_bins", "bin_width"),
        "tables": {
            "distribution_summary": ("n", "mean", "median", "std", "min", "q1", "q3", "max", "iqr", "skewness",
                                     "kurtosis"),
            "histogram_bins": ("bin_from", "bin_to", "count", "percent"),
            "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
            "shape_measures": ("measure", "value"),
        },
    },
    "normality_anderson": {
        "values": ("n", "statistic", "levels_rejected", "levels_tested", "n_peaks", "n_bins", "bin_width"),
        "tables": {
            "anderson_levels": ("significance_level_pct", "critical_value", "statistic", "reject_normality"),
            "distribution_summary": ("n", "mean", "median", "std", "min", "q1", "q3", "max", "iqr", "skewness",
                                     "kurtosis"),
            "histogram_bins": ("bin_from", "bin_to", "count", "percent"),
            "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
            "shape_measures": ("measure", "value"),
        },
    },
    "one_sample_ttest": {
        "values": ("test_name", "n", "sample_mean", "sample_std", "target", "difference", "statistic", "p_value",
                   "alpha", "alternative", "ci_low", "ci_high", "cohen_d", "decision"),
        "tables": {
        },
    },
    "chi_square_test_dataset": {
        "values": ("chi2", "dof", "p_value", "cramers_v", "n", "rows_excluded_missing", "min_expected",
                   "share_cells_expected_below_5", "decision"),
        "tables": {"observed": ("row_level", "col_level", "count"), "expected": ("row_level", "col_level", "count"),
                   "residuals": ("row_level", "col_level", "adjusted_residual"),
                   "column_shares": ("row_level", "col_level", "share")},
    },
    "two_sample_ttest": {
        "values": ("test_name", "group_a", "group_b", "n_a", "n_b", "mean_a", "mean_b", "std_a", "std_b",
                   "difference_mean_a_minus_b", "ci_low", "ci_high", "statistic", "p_value", "alpha", "alternative",
                   "equal_var",
                   "levene_statistic", "levene_p_value", "cohen_d", "decision", "spread_ratio"),
        "tables": {
            "group_summary": ("group", "n", "mean", "std"),
            "group_shape": ("group", "n", "q1", "median", "q3", "iqr", "fence_low", "fence_high", "n_below",
                            "n_above", "median_position", "std"),
            "shape_measures": (),
        },
    },
    "mann_whitney_test": {
        "values": ("test_name", "group_a", "group_b", "n_a", "n_b", "median_a", "median_b", "statistic", "p_value",
                   "alpha", "alternative", "decision", "spread_ratio"),
        "tables": {
            "group_summary": ("group", "n", "median"),
            "group_shape": ("group", "n", "q1", "median", "q3", "iqr", "fence_low", "fence_high", "n_below",
                            "n_above", "median_position", "std"),
            "shape_measures": (),
        },
    },
    "paired_ttest": {
        "values": ("test_name", "n_pairs", "mean_before", "mean_after", "mean_difference_after_minus_before",
                   "statistic", "p_value", "alpha", "alternative", "ci_low", "ci_high", "cohen_dz", "decision",
                   "n_increased", "n_decreased", "n_unchanged", "diff_median", "diff_q1", "diff_q3"),
        "tables": {
            "shape_measures": ("measure", "value"),
        },
    },
    "wilcoxon_test": {
        "values": ("test_name", "n_pairs", "median_difference_after_minus_before", "statistic", "p_value", "alpha",
                   "alternative", "decision", "n_increased", "n_decreased", "n_unchanged", "diff_median", "diff_q1",
                   "diff_q3"),
        "tables": {
            "shape_measures": ("measure", "value"),
        },
    },
    "one_proportion_test_counts": {
        "values": ("test_name", "successes", "nobs", "observed_proportion", "target_proportion", "difference",
                   "statistic", "p_value", "alpha", "alternative", "ci_low", "ci_high", "decision"),
        "tables": {
            "counts": ("group", "successes", "nobs", "proportion"),
        },
    },
    "two_proportion_test_counts": {
        "values": ("test_name", "successes_a", "nobs_a", "successes_b", "nobs_b", "proportion_a", "proportion_b",
                   "difference_a_minus_b", "ci_low", "ci_high", "statistic", "p_value", "alpha", "alternative",
                   "decision"),
        "tables": {
            "counts": ("group", "successes", "nobs", "proportion"),
        },
    },
    "one_proportion_test_dataset": {
        "values": ("test_name", "successes", "nobs", "observed_proportion", "target_proportion", "difference",
                   "statistic", "p_value", "alpha", "alternative", "ci_low", "ci_high", "decision",
                   "rows_excluded_missing_outcome"),
        "tables": {
            "counts": ("group", "successes", "nobs", "proportion"),
        },
    },
    "two_proportion_test_dataset": {
        "values": ("test_name", "successes_a", "nobs_a", "successes_b", "nobs_b", "proportion_a", "proportion_b",
                   "difference_a_minus_b", "ci_low", "ci_high", "statistic", "p_value", "alpha", "alternative",
                   "decision",
                   "rows_excluded_missing_outcome"),
        "tables": {
            "counts": ("group", "successes", "nobs", "proportion"),
        },
    },
    "one_way_anova": {
        "values": ("n", "groups", "alpha", "p_value", "decision", "f_statistic", "df_between", "df_within",
                   "spread_ratio", "residual_sd", "n_distinct_fitted", "n_std_residual_above_2",
                   "n_std_residual_above_3", "residual_bend", "residual_fan", "residual_n_peaks"),
        "tables": {
            "anova_table": ("term", "sum_sq", "df", "F", "PR(>F)"),
            "group_summary": ("<group_col>", "n", "mean", "std", "median", "min", "max"),
            "tukey_table": ("group1", "group2", "meandiff", "p-adj", "lower", "upper", "reject"),
            "group_shape": ("group", "n", "q1", "median", "q3", "iqr", "fence_low", "fence_high", "n_below",
                            "n_above", "median_position", "std"),
            "shape_measures": ("measure", "value"),
            "residual_curve": ("group", "fitted", "n", "q1", "median", "q3", "iqr"),
            "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
        },
    },
    "two_way_anova": {
        "values": ("n", "alpha", "factor_a", "factor_b", "factor_a_levels", "factor_b_levels", "include_interaction",
                   "residual_df", "lines_reading", "effect_reversal", "residual_sd", "n_distinct_fitted",
                   "n_std_residual_above_2", "n_std_residual_above_3", "residual_bend", "residual_fan",
                   "residual_n_peaks"),
        "tables": {
            "anova_table": ("term", "label", "sum_sq", "df", "F", "PR(>F)"),
            "decisions": ("term", "label", "p_value", "decision"),
            "cell_means": ("level_a", "level_b", "n", "mean"),
            "interaction_lines": ("level_b", "n_means", "mean_at_first_a", "mean_at_last_a", "change_first_to_last",
                                  "effect_range"),
            "shape_measures": ("measure", "value"),
            "residual_curve": (),
            "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
        },
    },
    "correlation_matrix": {
        "values": ("n", "method", "columns"),
        "tables": {
            "correlation": ("variable", "<columns>"),
            "p_values": ("variable", "<columns>"),
            "nonlinear_pairs": (),
            "shape_measures": (),
        },
    },
    "simple_linear_regression": {
        "values": ("n", "r_squared", "adj_r_squared", "rmse", "mae", "alpha", "y_col", "x_cols", "xy_reading",
                   "turning_x", "n_off_trend", "residual_sd", "n_distinct_fitted", "n_std_residual_above_2",
                   "n_std_residual_above_3", "residual_bend", "residual_fan", "residual_n_peaks"),
        "tables": {
            "coefficients": ("term", "coefficient", "std_error", "t_value", "p_value", "ci_low", "ci_high"),
            "xy_curve": ("x", "y_curve", "spread_in_third"),
            "residual_curve": (),
            "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
            "shape_measures": ("measure", "value"),
        },
    },
    "multiple_linear_regression": {
        "values": ("n", "n_predictors_after_encoding", "r_squared", "adj_r_squared", "rmse", "mae", "alpha", "y_col",
                   "x_cols", "residual_sd", "n_distinct_fitted", "n_std_residual_above_2", "n_std_residual_above_3",
                   "residual_bend", "residual_fan", "residual_n_peaks"),
        "tables": {
            "coefficients": ("term", "coefficient", "std_error", "t_value", "p_value", "ci_low", "ci_high"),
            "vif": ("variable", "vif"),
            "encoding": ("variable", "reference_level", "encoded_columns"),
            "residual_curve": (),
            "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
            "shape_measures": ("measure", "value"),
        },
    },
    "multiple_regression_selection": {
        "values": ("y_col", "x_cols", "group_cols", "alpha", "method", "test", "threshold", "vif_limit", "n_candidates",
                   "selected_columns", "n_selected", "column_limit",
                   "column_limit_reached", "rows_in_table", "rows_left_out", "y_two_values", "n",
                   "n_predictors_after_encoding", "r_squared", "adj_r_squared", "rmse", "mae", "residual_sd",
                   "n_distinct_fitted", "n_std_residual_above_2", "n_std_residual_above_3", "residual_bend",
                   "residual_fan", "residual_n_peaks"),
        "tables": {
            "candidates": ("column", "read_as", "terms", "reading", "not_separable_from", "blocked_by_vif",
                           "p_value_alone", "p_value_in_model", "p_value_if_added", "tested_with", "n_tested",
                           "p_value_alone_same_rows", "n_alone", "r_squared_alone", "r_squared_added", "reason"),
            "steps": ("step", "column", "p_value", "columns_in_model", "n", "r_squared", "r_squared_added", "max_vif",
                      "residual_bend", "residual_fan"),
            "not_tested": ("step", "column", "reason"),
            "coefficients": ("term", "coefficient", "std_error", "t_value", "p_value", "ci_low", "ci_high"),
            "vif": ("variable", "vif"),
            "encoding": ("variable", "reference_level", "encoded_columns"),
            "residual_curve": ("fitted", "residual_curve", "spread_in_third"),
            "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
            "shape_measures": ("measure", "value"),
        },
    },
    "logistic_regression": {
        "values": ("n", "events", "non_events", "rows_excluded", "llr_statistic", "llr_dof", "llr_p_value",
                   "mcfadden_r2", "converged", "y_col", "success_value", "x_cols", "alpha"),
        "tables": {"coefficients": ("term", "coefficient", "std_error", "z", "p_value", "odds_ratio", "ci_low", "ci_high"),
                   "columns": ("column", "lr_statistic", "dof", "p_value", "mcfadden_r2_added"),
                   "encoding": ("variable", "reference_level", "encoded_columns"), "vif": ("variable", "vif"),
                   "event_shares": ("group", "n", "observed_share", "predicted_share")},
    },
    "logistic_regression_selection": {
        "values": ("y_col", "success_value", "x_cols", "group_cols", "alpha", "method", "test", "threshold",
                   "vif_limit", "n_candidates", "selected_columns", "n_selected", "column_limit", "column_limit_reached",
                   "rows_in_table", "n", "events", "non_events", "rows_excluded", "llr_statistic", "llr_dof",
                   "llr_p_value", "mcfadden_r2", "converged"),
        "tables": {"candidates": ("column", "read_as", "terms", "reading", "not_separable_from", "blocked_by_vif",
                                  "p_value_alone", "p_value_in_model", "p_value_if_added", "tested_with",
                                  "n_tested", "p_value_alone_same_rows", "n_alone", "mcfadden_r2_added", "reason"),
                   "steps": ("step", "column", "p_value", "columns_in_model", "n", "mcfadden_r2", "mcfadden_r2_added", "max_vif"),
                   "not_tested": ("step", "column", "reason"),
                   "coefficients": ("term", "coefficient", "std_error", "z", "p_value", "odds_ratio", "ci_low", "ci_high"),
                   "columns": ("column", "lr_statistic", "dof", "p_value", "mcfadden_r2_added"),
                   "encoding": ("variable", "reference_level", "encoded_columns"), "vif": ("variable", "vif"),
                   "event_shares": ("group", "n", "observed_share", "predicted_share")},
    },
    "pareto_analysis": {
        "values": ("category_count", "total_count", "vital_few_count"),
        "tables": {
            "pareto": ("rank", "category", "count", "percentage", "cumulative_count", "cumulative_percentage",
                       "is_vital_few"),
        },
    },
    "imr_chart": {
        "values": ("n", "center", "ucl", "lcl", "sigma", "mr_center", "mr_ucl", "mr_lcl",
                   "violations_individual_count", "violations_mr_count", "violations_total", "order_basis",
                   "pattern_reading", "n_steps", "repeat_every_points", "n_spikes", "total_change",
                   "share_within_1_sigma_pct", "zone_reading"),
        "tables": {
            "individual_limits": ("center", "ucl", "lcl", "sigma"),
            "mr_limits": ("center", "ucl", "lcl"),
            "violations_individual": ("index", "value", "rule", "lcl", "ucl"),
            "violations_mr": ("index", "value", "rule", "lcl", "ucl"),
            "series_blocks": ("x_from", "x_to", "n", "mean", "std"),
            "series_steps": (),
            "series_spikes": ("x_at", "direction"),
            "zone_shares": (),
            "shape_measures": ("measure", "value"),
        },
    },
    "xbar_r_chart": {
        "values": ("n_subgroups", "subgroup_size", "subgroup_sizes", "chart_type", "xbar_center", "xbar_ucl",
                   "xbar_lcl", "r_center", "r_ucl", "r_lcl", "s_center", "s_ucl", "s_lcl", "violations_xbar_count",
                   "violations_r_count", "violations_total", "order_basis",
                   "pattern_reading", "n_steps", "repeat_every_points", "n_spikes", "total_change",
                   "share_within_1_sigma_pct", "zone_reading"),
        "tables": {
            "summary": ("<subgroup_col>", "xbar", "n", "range", "s", "x_lcl", "x_ucl", "s_center", "s_lcl", "s_ucl"),
            "limits": ("chart", "center", "ucl", "lcl"),
            "violations_xbar": (),
            "violations_r": ("index", "value", "rule", "lcl", "ucl"),
            "violations_s": ("index", "value", "rule", "lcl", "ucl"),
            "series_blocks": ("x_from", "x_to", "n", "mean", "std"),
            "series_steps": (),
            "series_spikes": (),
            "zone_shares": (),
            "shape_measures": (),
        },
    },
    "p_chart": {
        "values": ("input_mode", "n_samples", "center", "total_defectives", "total_inspected", "violations_total",
                   "order_basis", "pattern_reading", "n_steps", "repeat_every_points", "n_spikes", "total_change",
                   "share_within_1_sigma_pct", "zone_reading"),
        "tables": {
            "p_chart_data": ("<defective_col>", "<sample_size_col>", "<order_col>", "p", "center", "ucl", "lcl"),
            "violations": (),
            "series_blocks": ("x_from", "x_to", "n", "mean", "std"),
            "series_steps": (),
            "series_spikes": (),
            "zone_shares": (),
            "shape_measures": ("measure", "value"),
        },
    },
    "c_chart": {
        "values": ("n_units", "center", "ucl", "lcl", "total_defects", "violations_total", "order_basis",
                   "pattern_reading", "n_steps", "repeat_every_points", "n_spikes", "total_change",
                   "share_within_1_sigma_pct", "zone_reading"),
        "tables": {
            "limits": ("center", "ucl", "lcl"),
            "violations": (),
            "series_blocks": ("x_from", "x_to", "n", "mean", "std"),
            "series_steps": (),
            "series_spikes": (),
            "zone_shares": (),
            "shape_measures": ("measure", "value"),
        },
    },
    "normal_capability": {
        "values": ("n", "mean", "std_overall", "lsl", "usl", "target", "cp", "cpk", "pp", "ppk", "estimated_dpmo",
                   "estimated_sigma_level", "normality_statistic", "normality_p_value", "cpk_threshold", "alpha",
                   "stability_verified", "observed_below_lsl", "observed_above_usl", "observed_outside_limits",
                   "observed_ppm_below_lsl", "observed_ppm_above_usl", "observed_ppm_outside",
                   "estimated_ppm_below_lsl", "estimated_ppm_above_usl", "mean_offset_from_center_sd",
                   "mean_offset_from_center_pct", "n_peaks", "n_bins", "bin_width", "optimistic_estimate_beyond"),
        "tables": {
            "capability_summary": ("n", "mean", "std_overall", "lsl", "usl", "target", "cp", "cpk", "pp", "ppk",
                                   "estimated_dpmo", "estimated_sigma_level", "normality_statistic",
                                   "normality_p_value", "cpk_threshold", "alpha", "stability_verified"),
            "histogram_bins": ("bin_from", "bin_to", "count", "percent"),
            "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
            "shape_measures": ("measure", "value"),
        },
    },
    "cause_effect_matrix": {
        "values": ("n_inputs", "n_ctqs", "max_possible_score", "top_input", "top_score"),
        "tables": {
            "weighted_scores": ("input_variable", "weighted_score", "max_possible_score", "score_percentage", "rank"),
        },
    },
    "fmea_rpn": {
        "values": ("n_failure_modes", "max_rpn", "high_count", "medium_count", "low_count", "high_severity_count"),
        "tables": {
            "fmea_ranking": ("rank", "process_step", "failure_mode", "severity", "occurrence", "detection", "rpn",
                             "criticality_class"),
        },
    },
    "doe_full_factorial_2level_design": {
        "values": ("n_factors", "n_runs", "n_unique_treatment_combinations", "n_replicates", "randomized", "seed"),
        "tables": {
            "factors": ("name", "low", "high"),
            "plan_preview": ("run_order", "standard_order", "replicate", "<factors>_coded", "<factors>"),
        },
    },
    "doe_main_effects": {
        "values": ("n_observations", "n_factors", "top_factor", "top_effect"),
        "tables": {
            "main_effects": ("rank", "factor", "low_level", "high_level", "mean_low", "mean_high", "effect",
                             "absolute_effect"),
            "level_mapping": ("factor", "low_level", "high_level", "basis"),
        },
    },
    "doe_two_factor_interactions": {
        "values": ("n_observations", "n_factors", "n_interactions", "top_interaction", "top_interaction_effect"),
        "tables": {
            "interactions": ("rank", "interaction", "factor_a", "factor_b", "mean_product_low", "mean_product_high",
                             "effect", "absolute_effect"),
            "combined_effects": ("rank", "term", "effect", "absolute_effect", "type"),
            "level_mapping": ("factor", "low_level", "high_level", "basis"),
        },
    },
    "doe_linear_model": {
        "values": ("n_observations", "n_parameters", "residual_df", "r_squared", "adjusted_r_squared", "rmse",
                   "saturated_or_no_error_df", "inference_available", "include_interactions", "confidence_level",
                   "residual_sd", "n_distinct_fitted", "n_std_residual_above_2", "n_std_residual_above_3",
                   "residual_bend", "residual_fan", "residual_n_peaks"),
        "tables": {
            "coefficients": ("term", "technical_term", "coefficient", "effect_equivalent", "std_error", "t_value",
                             "p_value", "ci_low", "ci_high"),
            "predictions": ("observed", "predicted", "residual"),
            "residual_curve": (),
            "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
            "shape_measures": ("measure", "value"),
        },
    },
    "doe_response_optimization": {
        "values": ("objective", "target", "best_observed_response", "best_predicted_response", "n_candidates",
                   "include_interactions"),
        "tables": {
            "best_observed": ("<factor_cols>", "<response_col>"),
            "best_predicted": ("<factor_cols>", "predicted_response"),
        },
    },
    "histogram_chart": {
        "values": ("n_values", "n_excluded", "n_groups", "mean", "median", "std", "q1", "q3", "min", "max",
                   "n_distinct", "share_at_min_pct", "share_at_max_pct", "n_outliers_low", "n_outliers_high",
                   "n_peaks", "n_bins", "bin_width"),
        "tables": {
            "histogram_bins": ("bin_from", "bin_to", "count", "percent"),
            "shape_measures": ("measure", "value"),
        },
    },
    "boxplot_chart": {
        "values": ("n_values", "n_excluded", "n_groups", "spread_ratio", "n_small_groups"),
        "tables": {
            "box_stats": ("group", "n", "q1", "median", "q3", "iqr", "fence_low", "fence_high", "n_below", "n_above",
                          "median_position"),
        },
    },
    "bar_chart": {
        "values": ("n_rows", "n_categories", "n_missing", "top_category", "top_share_pct", "n_categories_80pct",
                   "n_rare_categories"),
        "tables": {
            "frequencies": ("category", "count", "percent"),
        },
    },
    "scatter_chart": {
        "values": ("n_pairs", "n_excluded", "n_groups", "slope", "intercept", "r", "r_squared", "n_distinct_x",
                   "n_at_most_common_x", "share_y_at_min_pct", "share_y_at_max_pct", "reading", "turning_x",
                   "n_off_trend", "n_far_points", "n_clouds", "centre_share_pct"),
        "tables": {
            "xy_curve": ("x", "y_curve", "spread_in_third"),
            "xy_grid": (),
            "shape_measures": ("measure", "value"),
        },
    },
    "line_chart": {
        "values": ("n_points", "n_excluded", "n_groups", "typical_gap", "largest_gap", "n_irregular_gaps",
                   "n_repeated_x", "x_of_min", "x_of_max", "largest_jump", "x_of_largest_jump", "slope_per_unit",
                   "total_change", "n_spikes", "gap_unit", "reading", "n_steps", "repeat_every_points"),
        "tables": {
            "series_blocks": ("x_from", "x_to", "n", "mean", "std"),
            "series_steps": (),
            "series_spikes": ("x_at", "direction"),
            "calendar_profile": (),
            "shape_measures": ("measure", "value"),
        },
    },
    "correlation_heatmap": {
        "values": ("n_columns", "n_rows", "n_complete_rows", "n_per_pair", "n_pairs_above_07", "n_isolated_variables"),
        "tables": {
            "correlation": ("variable", "<columns>"),
            "strong_pairs": ("var_a", "var_b", "r", "n"),
            "nonlinear_pairs": (),
            "shape_measures": (),
        },
    },
}


# What the five counting tools add when they count a label (DATA_AGGREGATION_PLAN.md section 4.5): the label and its
# rows, and the counts by the columns of the call (sample, period, point of the line, category or group).
LABEL_VALUES = ("counted_label", "label_rows", "label_rows_used", "label_rows_without_value")
LABEL_TABLE = ("rows", "rows_with_value", "rows with the label", "share of rows with the label")
LABEL_BY = {"p_chart": ("<order_col>",), "c_chart": ("<order_col>",), "line_chart": ("<x_col>", "<group_col>"),
            "pareto_analysis": ("<category_col>",), "grouped_numeric_summary": ("<group_col>",)}


def returns_of(capability_id: str) -> dict:
    """Key values and tables (with their columns) of one registered tool, as plain lists for the model."""
    returns = CAPABILITY_RETURNS[capability_id]
    found = {"values": list(returns["values"]),
             "tables": {name: list(columns) for name, columns in returns["tables"].items()}}
    if capability_id in LABEL_BY:
        found["with_counted_label"] = {"values": list(LABEL_VALUES),
                                       "tables": {"label_counts": [*LABEL_BY[capability_id], *LABEL_TABLE]}}
    return found
