from __future__ import annotations

from src.agent.checks_graphics import (
    bar_chart_checks,
    distribution_chart_checks,
    heatmap_checks,
    line_chart_checks,
    scatter_chart_checks,
)
from src.agent.contracts import Capability, DatasetContract, ParameterSpec, ResultContract
from src.agent.counted_label import labelled_checks, labelled_tool
from src.agent.tools.graphics_tools import (
    bar_chart_tool,
    boxplot_chart_tool,
    correlation_heatmap_tool,
    histogram_chart_tool,
    line_chart_tool,
    scatter_chart_tool,
)


CHART_LIMITATIONS = (
    "Exploratory chart: it runs no test or inference and does not replace an analysis.",
    "The figure stays in the local runtime (it is not sent to a model); missing values are declared.",
)


MEASURES = ("measure", "value")
HISTOGRAM_RESULT = ResultContract(
    ("n_values", "n_excluded", "n_groups", "mean", "median", "std", "q1", "q3", "min", "max", "n_distinct",
     "share_at_min_pct", "share_at_max_pct", "n_outliers_low", "n_outliers_high", "n_peaks", "n_bins", "bin_width"),
    ("histogram_bins",), ("shape_measures",),
    table_columns={"histogram_bins": ("bin_from", "bin_to", "count", "percent"),
                   "group_shape": ("group", "n", "mean", "median", "q1", "q3", "std"), "shape_measures": MEASURES},
    ranges={"share_at_min_pct": (0, 100), "share_at_max_pct": (0, 100)}, nullable_metrics=("std", "n_peaks"))
BOX_RESULT = ResultContract(
    ("n_values", "n_excluded", "n_groups", "spread_ratio", "n_small_groups"), ("box_stats",),
    table_columns={"box_stats": ("group", "n", "q1", "median", "q3", "iqr", "fence_low", "fence_high", "n_below",
                                 "n_above", "median_position")}, nullable_metrics=("spread_ratio",))
BAR_RESULT = ResultContract(
    ("n_rows", "n_categories", "n_missing", "top_category", "top_share_pct", "n_categories_80pct", "n_rare_categories"),
    ("frequencies",), table_columns={"frequencies": ("category", "count", "percent")},
    ranges={"top_share_pct": (0, 100)})
SCATTER_RESULT = ResultContract(
    ("n_pairs", "n_excluded", "n_groups", "slope", "intercept", "r", "r_squared", "n_distinct_x", "n_at_most_common_x",
     "share_y_at_min_pct", "share_y_at_max_pct", "reading", "turning_x", "n_off_trend", "n_far_points", "n_clouds",
     "centre_share_pct"),
    (), ("xy_curve", "xy_grid", "shape_measures"),
    table_columns={"xy_curve": ("x", "y_curve", "spread_in_third"),
                   "xy_grid": ("y_from", "y_to", "x1", "x2", "x3", "x4", "x5", "x6"),
                   "group_fit": ("group", "n", "slope", "r", "shape"), "shape_measures": MEASURES},
    nullable_metrics=("r", "r_squared", "turning_x", "n_off_trend", "n_far_points", "n_clouds", "centre_share_pct"))
LINE_RESULT = ResultContract(
    ("n_points", "n_excluded", "n_groups"), (),
    ("series_blocks", "series_steps", "series_spikes", "calendar_profile", "shape_measures"),
    table_columns={"series_blocks": ("x_from", "x_to", "n", "mean", "std"),
                   "series_steps": ("x_at", "mean_before", "mean_after", "difference", "difference_sd", "sd_before",
                                    "sd_after", "n_before", "n_after"),
                   "series_spikes": ("x_at", "direction"), "calendar_profile": ("component", "level", "n", "mean"),
                   "series_groups": ("group", "n", "reading", "total_change", "n_steps", "n_spikes",
                                     "repeat_every_points"), "shape_measures": MEASURES},
    nullable_metrics=("typical_gap", "largest_gap", "largest_jump", "x_of_largest_jump", "slope_per_unit",
                      "total_change", "n_spikes", "repeat_every_points"))
HEATMAP_RESULT = ResultContract(
    ("n_columns", "n_rows", "n_complete_rows", "n_per_pair", "n_pairs_above_07", "n_isolated_variables"),
    ("correlation", "strong_pairs"), ("nonlinear_pairs", "shape_measures"),
    table_columns={"strong_pairs": ("var_a", "var_b", "r", "n"), "nonlinear_pairs": ("var_a", "var_b", "r", "n"),
                   "pair_n": ("var_a", "var_b", "n"), "shape_measures": MEASURES},
    nullable_metrics=("n_per_pair",))


def _group() -> ParameterSpec:
    return ParameterSpec("group_col", "column", required=False, nullable=True,
                         description="Optional group column chosen by the user (at most 30 levels).",
                         question="Which column defines the groups?")


GRAPHICS_CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        id="histogram_chart", name="Histogram", category="graphics",
        purpose="Show the distribution of a numeric variable, with an optional group.",
        dataset_required=True,
        supported_request_examples=("Make me a histogram of cycle_time.",),
        unsupported_request_examples=("Prove that cycle_time is normal.",),
        limitations=CHART_LIMITATIONS,
        parameters=(ParameterSpec("column", "numeric_column", min_valid=1, description="Numeric column to plot.",
                                  question="Which numeric column do you want to plot?"), _group()),
        dataset_contract=DatasetContract(),
        result_contract=HISTOGRAM_RESULT,
        parameter_checks=distribution_chart_checks, executor=histogram_chart_tool,
    ),
    Capability(
        id="boxplot_chart", name="Box plot", category="graphics",
        purpose="Show the median, quartiles and outer values of a numeric variable, with an optional group.",
        dataset_required=True,
        supported_request_examples=("Box plot of cycle_time by machine.",),
        unsupported_request_examples=("Remove the anomalous values from the box plot.",),
        limitations=CHART_LIMITATIONS,
        parameters=(ParameterSpec("column", "numeric_column", min_valid=1, description="Numeric column to plot.",
                                  question="Which numeric column do you want to plot?"), _group()),
        dataset_contract=DatasetContract(),
        result_contract=BOX_RESULT,
        parameter_checks=distribution_chart_checks, executor=boxplot_chart_tool,
    ),
    Capability(
        id="bar_chart", name="Frequency bar chart", category="graphics",
        purpose="Show the frequencies of the values of a categorical column: the count and percent of every category.",
        dataset_required=True,
        supported_request_examples=("Bar chart of the defect types.",),
        unsupported_request_examples=("Find the main cause of the defects.",),
        limitations=(*CHART_LIMITATIONS, "At most 100 distinct values; missing values appear as a separate category."),
        parameters=(ParameterSpec("column", "column", description="Categorical column whose frequencies to show.",
                                  question="Which categorical column do you want to plot?"),),
        dataset_contract=DatasetContract(),
        result_contract=BAR_RESULT,
        parameter_checks=bar_chart_checks, executor=bar_chart_tool,
    ),
    Capability(
        id="scatter_chart", name="Scatter plot", category="graphics",
        purpose="Show the relationship between two numeric variables with a trend line, with an optional group.",
        dataset_required=True,
        supported_request_examples=("Scatter of yield versus pressure.",),
        unsupported_request_examples=("Prove that pressure causes the yield.",),
        limitations=(*CHART_LIMITATIONS, "The OLS line is a graphical aid, not a validated regression; at least 3 pairs with non-constant X are required (per group)."),
        parameters=(ParameterSpec("x_col", "numeric_column", min_valid=3, description="Numeric column on the X axis.",
                                  question="Which numeric column goes on the X axis?"),
                    ParameterSpec("y_col", "numeric_column", min_valid=3, description="Numeric column on the Y axis, different from X.",
                                  question="Which numeric column goes on the Y axis?"), _group()),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=SCATTER_RESULT,
        parameter_checks=scatter_chart_checks, executor=scatter_chart_tool,
    ),
    Capability(
        id="line_chart", name="Line chart", category="graphics",
        purpose=("Show the trend of a numeric variable against an order column, with an optional group; with "
                 "label_col and counted_label, the number or share of rows with that label for each X value."),
        dataset_required=True,
        supported_request_examples=("Line chart of cycle_time over time (timestamp column).",),
        unsupported_request_examples=("Tell me whether the process is stable.",),
        limitations=(*CHART_LIMITATIONS, "The X axis is chosen by the user and must be numeric or date/time; it is not a control chart."),
        parameters=(ParameterSpec("x_col", "column", description="Numeric or date/time column that defines the order.",
                                  question="Which column defines the order (X axis)?"),
                    ParameterSpec("y_col", "numeric_column", required=False, nullable=True, min_valid=2,
                                  description="Numeric column on the Y axis; null with label_col.",
                                  question="Which numeric column goes on the Y axis?"), _group(),
                    ParameterSpec("label_col", "column", required=False, nullable=True,
                                  description=("Column whose rows with counted_label are counted (for each value of x_col); 0/1, "
                                               "true/false or categories. Use it instead of y_col."),
                                  question="Which column holds the value to count?"),
                    ParameterSpec("counted_label", "scalar", required=False, nullable=True, level_of="label_col",
                                  description=("The value of label_col whose rows are counted, as the user's words name it (also 1, "
                                               "true or a category). When they name the event that the column's name describes (e.g. "
                                               "non-conforming pieces for a 0/1 column nonconforming, late tickets for a true/false column "
                                               "late), it is 1 for a 0/1 column and true for a true/false column. "
                                               "When their words do not say which value, leave it empty: the "
                                               "application asks the user; never choose it yourself."),
                                  question="Which value of the column is the one to count?"),
                    ParameterSpec("label_measure", "choice", required=False, default="count", choices=("count", "share"),
                                  description=("With label_col: count (number of rows with the label) or share (those "
                                               "rows over the rows with a value), as the user asks."),
                                  question="Do you want the number or the share of rows with the value?")),
        dataset_contract=DatasetContract(min_rows=2),
        result_contract=LINE_RESULT,
        parameter_checks=labelled_checks("line_chart", line_chart_checks),
        executor=labelled_tool("line_chart", line_chart_tool),
    ),
    Capability(
        id="correlation_heatmap", name="Correlation heatmap", category="graphics",
        purpose="Show the Pearson correlations between numeric variables chosen by the user.",
        dataset_required=True,
        supported_request_examples=("Correlation heatmap between pressure, temperature and yield.",),
        unsupported_request_examples=("Give me the p-values of the correlations.",),
        limitations=(*CHART_LIMITATIONS, "Descriptive and without p-values (use the correlation matrix for the table); from 2 to 20 non-constant numeric columns, pairwise calculation."),
        parameters=(ParameterSpec("columns", "column_list", min_items=2, max_items=20, column_type="numeric",
                                  description="From two to twenty numeric columns, indicated by the user.",
                                  question="Which numeric columns do you want in the heatmap?"),),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=HEATMAP_RESULT,
        parameter_checks=heatmap_checks, executor=correlation_heatmap_tool,
    ),
)
