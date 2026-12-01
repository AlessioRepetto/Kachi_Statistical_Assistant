from __future__ import annotations

from src.agent.contracts import ParameterSpec


ALPHA = ParameterSpec("alpha", "probability", required=False, default=0.05,
                      description="Finite alpha strictly between 0 and 1.",
                      question="Which alpha level do you want to use (0 < alpha < 1)?")

ALTERNATIVE = ParameterSpec("alternative", "choice", required=False, default="two-sided",
                            choices=("two-sided", "greater", "less"),
                            description="Direction of the comparison.", question="Which alternative do you want to use?")

ORDER_MODE = ParameterSpec(
    "order_mode", "choice", choices=("column", "row_order"),
    description="Order of the observations declared by the user: 'column' (order/time column) or "
                "'row_order' (rows already in chronological order).",
    question="How are the observations ordered: by an order/time column or are the rows already "
             "in chronological order?")

# What the figures of the analysis panels draw (chart reading plan, phase B)
MEASURES = ("measure", "value")
DISTRIBUTION_FIGURE_METRICS = ("n_peaks", "n_bins", "bin_width")
DISTRIBUTION_FIGURE_TABLES = ("histogram_bins", "qq_quantiles", "shape_measures")
DISTRIBUTION_FIGURE_COLUMNS = {"histogram_bins": ("bin_from", "bin_to", "count", "percent"),
                               "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
                               "shape_measures": MEASURES}
GROUP_FIGURE_TABLES = ("group_shape", "shape_measures")
GROUP_FIGURE_COLUMNS = {"group_shape": ("group", "n", "q1", "median", "q3", "iqr", "fence_low", "fence_high", "n_below",
                                        "n_above", "median_position", "std"), "shape_measures": MEASURES}
PAIRED_FIGURE_METRICS = ("n_increased", "n_decreased", "n_unchanged", "diff_median", "diff_q1", "diff_q3")
# phase C: residual charts and the pattern within the limits of the control charts
RESIDUAL_FIGURE_METRICS = ("residual_sd", "n_distinct_fitted", "n_std_residual_above_2", "n_std_residual_above_3",
                           "residual_bend", "residual_fan", "residual_n_peaks")
RESIDUAL_FIGURE_TABLES = ("residual_curve", "qq_quantiles", "shape_measures")
RESIDUAL_FIGURE_COLUMNS = {"residual_curve": ("fitted",),
                           "qq_quantiles": ("percentile", "observed_z", "theoretical_z", "difference"),
                           "shape_measures": MEASURES}
CHART_FIGURE_METRICS = ("pattern_reading", "n_steps", "repeat_every_points", "n_spikes", "total_change",
                        "share_within_1_sigma_pct", "zone_reading")
CHART_FIGURE_NULLABLE = ("repeat_every_points", "n_spikes", "total_change", "share_within_1_sigma_pct", "zone_reading")
CHART_FIGURE_TABLES = ("series_blocks", "series_steps", "series_spikes", "zone_shares", "shape_measures")
CHART_FIGURE_COLUMNS = {"series_blocks": ("x_from", "x_to", "n", "mean", "std"),
                        "zone_shares": ("zone", "n", "percent", "expected_percent"), "shape_measures": MEASURES}

ORDER_COL = ParameterSpec(
    "order_col", "column", required=False, nullable=True,
    description="Numeric or date/time column that defines the order (only with order_mode 'column').",
    question="Which column defines the order of the observations?")
