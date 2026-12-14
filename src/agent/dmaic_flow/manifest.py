"""The registered capabilities as the project mode sees them: maturity, input, what may be concluded and from what
each result depends. The registry stays the only authority on what runs; here is only what it cannot say.

The limits are fixed English texts, as every text sent to the model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from src.agent.conversation import AGGREGATE_TABLES


MANIFEST_VERSION = "2026-10-30.1"
POLICY_VERSION = "2026-10-30.1"

Maturity = Literal["BASE", "LIMITATO", "ASSISTITO"]
Role = Literal["descriptive", "chart", "normality", "test", "proportion", "anova", "association", "regression",
               "priority", "signal", "capability", "doe_design", "doe_analysis"]
InputKind = Literal["dataset", "count_input", "structured_table", "parameters"]

ON_DATA = frozenset({"values", "definition", "measurement", "configuration", "protocol"})
DESCRIBE = ("data_description", "diagnostic_description")


@dataclass(frozen=True)
class ManifestEntry:
    capability_id: str
    maturity: Maturity
    role: Role
    input_kind: InputKind
    claims: tuple[str, ...]
    depends_on: frozenset[str]
    structure: tuple[str, ...] = ()  # confirmations that only the user can give
    independent_groups: bool = False  # rows of different groups must be different units
    limits: tuple[str, ...] = ()


def _entry(capability_id: str, maturity: Maturity, role: Role, claims: tuple[str, ...], *, input_kind: InputKind = "dataset",
           extra: tuple[str, ...] = (), structure: tuple[str, ...] = (), independent_groups: bool = False,
           limits: tuple[str, ...] = (), depends_on: frozenset[str] = ON_DATA) -> ManifestEntry:
    return ManifestEntry(capability_id, maturity, role, input_kind, claims, depends_on | set(extra), structure,
                         independent_groups, limits)


NOT_EQUIVALENCE = "Not rejecting the null hypothesis does not demonstrate equivalence or absence of effect."
NO_CAUSE = "It does not identify a cause."
APPROXIMATION = ("Normal approximation: with fewer than 5 events or non-events the p-value supports no inferential "
                 "decision; five is a caution, not a guarantee.")
SPC_LIMIT = ("A chart recalculated on this batch is not the application of frozen limits; no violation means none of "
             "the implemented signals was found, not that the process is stable in general.")
SINGLE_SIGMA = ("A single overall standard deviation is used: Cp = Pp and Cpk = Ppk, there is no separate within "
                "estimate. Stability is not verified: the indices are conditional estimates, not a certification.")
DOE_LIMIT = "Two levels, two-factor interactions at most, 95% intervals fixed; no response surface or fractional design."
OPTIMUM_LIMIT = ("Best observed and best predicted are different things; the model is refitted internally on the grid "
                 "of the design levels: neither is a confirmed or global optimum.")
PRIORITY_LIMIT = "A ranking orders the attention to give: it is not a measured probability or a verified cause."
FIGURE_LIMIT = "What a chart shows is a description, not a test or a formal signal."

_ENTRIES = (
    _entry("data_quality_profile", "BASE", "descriptive", DESCRIBE, depends_on=frozenset({"values", "protocol"}),
           limits=("Profiling is not a measurement system analysis; nothing is repaired or removed.",)),
    _entry("numeric_summary", "BASE", "descriptive", DESCRIBE, limits=("It does not compare groups or show stability.",)),
    _entry("categorical_summary", "BASE", "descriptive", DESCRIBE),
    _entry("grouped_numeric_summary", "BASE", "descriptive", DESCRIBE, extra=("grouping",),
           limits=("It groups by one column: the mix of a second factor within the groups is not returned.",)),
    _entry("iqr_outliers", "BASE", "descriptive", DESCRIBE,
           limits=("An extreme value is not an error or a special cause; no row is removed.",)),
    _entry("histogram_chart", "BASE", "chart", DESCRIBE, limits=(FIGURE_LIMIT,)),
    _entry("boxplot_chart", "BASE", "chart", DESCRIBE, limits=(FIGURE_LIMIT,)),
    _entry("bar_chart", "BASE", "chart", DESCRIBE, limits=(FIGURE_LIMIT,)),
    _entry("scatter_chart", "BASE", "chart", DESCRIBE, limits=(FIGURE_LIMIT,)),
    _entry("line_chart", "BASE", "chart", DESCRIBE, limits=(FIGURE_LIMIT,)),
    _entry("correlation_heatmap", "BASE", "chart", DESCRIBE,
           limits=(FIGURE_LIMIT, "Pairwise calculation: different pairs may use different rows.",)),
    _entry("normality_shapiro", "BASE", "normality", (*DESCRIBE, "population_inference"),
           limits=("Above 5000 values only the first 5000 clean values are tested.", NOT_EQUIVALENCE)),
    _entry("normality_anderson", "BASE", "normality", (*DESCRIBE, "population_inference"),
           limits=("Discrete critical levels only: there is no p-value.",)),
    _entry("one_sample_ttest", "BASE", "test", (*DESCRIBE, "population_inference"), limits=(NOT_EQUIVALENCE,)),
    _entry("two_sample_ttest", "BASE", "test", (*DESCRIBE, "population_inference"), extra=("grouping",),
           independent_groups=True, limits=(NOT_EQUIVALENCE, NO_CAUSE)),
    _entry("mann_whitney_test", "ASSISTITO", "test", (*DESCRIBE, "population_inference"), extra=("grouping",),
           independent_groups=True, limits=(NOT_EQUIVALENCE, "It compares ranks, not necessarily means or medians.")),
    _entry("paired_ttest", "ASSISTITO", "test", (*DESCRIBE, "population_inference"), extra=("pairing",),
           structure=("pairing",), limits=(NOT_EQUIVALENCE, NO_CAUSE)),
    _entry("wilcoxon_test", "ASSISTITO", "test", (*DESCRIBE, "population_inference"), extra=("pairing",),
           structure=("pairing",), limits=(NOT_EQUIVALENCE,)),
    _entry("one_proportion_test_counts", "BASE", "proportion", ("data_description", "population_inference"),
           input_kind="count_input", depends_on=frozenset({"counts", "protocol"}), limits=(APPROXIMATION, NOT_EQUIVALENCE)),
    _entry("two_proportion_test_counts", "BASE", "proportion", ("data_description", "population_inference"),
           input_kind="count_input", depends_on=frozenset({"counts", "protocol"}), limits=(APPROXIMATION, NOT_EQUIVALENCE)),
    _entry("one_proportion_test_dataset", "BASE", "proportion", ("data_description", "population_inference"),
           extra=("classification",), limits=(APPROXIMATION, NOT_EQUIVALENCE)),
    _entry("two_proportion_test_dataset", "BASE", "proportion", ("data_description", "population_inference"),
           extra=("classification", "grouping"), independent_groups=True, limits=(APPROXIMATION, NOT_EQUIVALENCE)),
    _entry("chi_square_test_dataset", "BASE", "test", (*DESCRIBE, "association", "population_inference"),
           extra=("grouping",), independent_groups=True, limits=(NO_CAUSE, "Sparse expected counts can weaken the approximation.")),
    _entry("one_way_anova", "ASSISTITO", "anova", (*DESCRIBE, "population_inference"), extra=("grouping",),
           independent_groups=True, limits=(NOT_EQUIVALENCE, "The assumptions on the errors are not verified.")),
    _entry("two_way_anova", "ASSISTITO", "anova", (*DESCRIBE, "population_inference"), extra=("grouping",),
           independent_groups=True, limits=("No post-hoc comparisons. Removing the interaction changes the question.",)),
    _entry("correlation_matrix", "BASE", "association", (*DESCRIBE, "association"), limits=(NO_CAUSE,)),
    _entry("simple_linear_regression", "BASE", "regression", (*DESCRIBE, "association", "model_fit"),
           limits=(NO_CAUSE, "No prediction outside the observed domain.")),
    _entry("multiple_linear_regression", "LIMITATO", "regression", (*DESCRIBE, "association", "model_fit"),
           limits=(NO_CAUSE, "Each coefficient is conditional on the predictors included; every predictor chosen stays in.")),
    _entry("multiple_regression_selection", "LIMITATO", "regression", (*DESCRIBE, "association", "model_fit"),
           limits=(NO_CAUSE, "Provisional criterion; a column left out may still have an effect: these data do not show that it has none.")),
    _entry("logistic_regression", "LIMITATO", "regression", (*DESCRIBE, "association", "model_fit"),
           extra=("classification",), limits=(NO_CAUSE, "Odds ratios describe conditional odds of the chosen event.")),
    _entry("logistic_regression_selection", "LIMITATO", "regression", (*DESCRIBE, "association", "model_fit"),
           extra=("classification",), limits=(NO_CAUSE, "Inference after variable selection is exploratory.")),
    _entry("pareto_analysis", "BASE", "priority", ("data_description", "priority"), limits=(PRIORITY_LIMIT,)),
    _entry("imr_chart", "LIMITATO", "signal", (*DESCRIBE, "statistical_signal"), extra=("order",),
           structure=("time_order",), limits=(SPC_LIMIT,)),
    _entry("xbar_r_chart", "LIMITATO", "signal", (*DESCRIBE, "statistical_signal"), extra=("order", "subgroups"),
           structure=("time_order", "rational_subgroups"), limits=(SPC_LIMIT,)),
    _entry("p_chart", "LIMITATO", "signal", (*DESCRIBE, "statistical_signal"), extra=("order", "classification"),
           structure=("time_order",), limits=(SPC_LIMIT, "Defective units, not defects.")),
    _entry("c_chart", "LIMITATO", "signal", (*DESCRIBE, "statistical_signal"), extra=("order", "exposure"),
           structure=("time_order", "constant_exposure"), limits=(SPC_LIMIT, "Defects with constant exposure only.")),
    _entry("normal_capability", "LIMITATO", "capability", DESCRIBE, extra=("specification",), limits=(SINGLE_SIGMA,)),
    _entry("cause_effect_matrix", "LIMITATO", "priority", ("priority",), input_kind="structured_table",
           depends_on=frozenset({"weights", "protocol"}), limits=(PRIORITY_LIMIT, "Scores and weights are the user's.")),
    _entry("fmea_rpn", "LIMITATO", "priority", ("priority",), input_kind="structured_table",
           depends_on=frozenset({"weights", "protocol"}),
           limits=(PRIORITY_LIMIT, "The RPN classes are thresholds of this application, not an industry standard.")),
    _entry("doe_full_factorial_2level_design", "BASE", "doe_design", (), input_kind="parameters",
           depends_on=frozenset({"design", "protocol"}), limits=("A plan holds settings: no response, no test carried out.",)),
    _entry("doe_main_effects", "LIMITATO", "doe_analysis", DESCRIBE, extra=("design",), limits=(DOE_LIMIT,)),
    _entry("doe_two_factor_interactions", "LIMITATO", "doe_analysis", DESCRIBE, extra=("design",), limits=(DOE_LIMIT,)),
    _entry("doe_linear_model", "LIMITATO", "doe_analysis", (*DESCRIBE, "model_fit", "population_inference"),
           extra=("design",), limits=(DOE_LIMIT, "A saturated model has no inference: its null values stay null.")),
    _entry("doe_response_optimization", "LIMITATO", "doe_analysis", ("data_description", "model_fit"), extra=("design",),
           limits=(DOE_LIMIT, OPTIMUM_LIMIT)),
)

MANIFEST: dict[str, ManifestEntry] = {entry.capability_id: entry for entry in _ENTRIES}

ROLES_WITHOUT_CONCLUSIONS = frozenset({"descriptive", "chart"})

# Aggregate tables kept in the project's copy: those approved for the model plus the aggregate ones it does not need.
# Anything else is left out, so a new table holding rows of data is excluded until someone looks at it.
PROJECT_TABLES = AGGREGATE_TABLES | {
    "column_types", "missing_values", "quality_messages", "constant_columns", "quasi_constant_columns",
    "anderson_levels", "counts", "encoding", "capability_summary", "factors", "plan_preview", "level_mapping",
    "best_predicted",
}

# What a chart draws: descriptions, never a test or a signal.
DESCRIPTOR_METRICS = frozenset({
    "pattern_reading", "n_steps", "repeat_every_points", "n_spikes", "total_change", "share_within_1_sigma_pct",
    "zone_reading", "n_peaks", "n_bins", "bin_width", "residual_sd", "n_distinct_fitted", "n_std_residual_above_2",
    "n_std_residual_above_3", "residual_bend", "residual_fan", "residual_n_peaks", "lines_reading", "effect_reversal",
    "xy_reading", "turning_x", "n_off_trend",
})
DESCRIPTOR_TABLES = frozenset({
    "histogram_bins", "qq_quantiles", "shape_measures", "group_shape", "box_stats", "residual_curve", "xy_curve",
    "xy_grid", "group_fit", "series_blocks", "series_steps", "series_spikes", "calendar_profile", "series_groups",
    "strong_pairs", "nonlinear_pairs", "zone_shares", "interaction_lines",
})

SIGNAL_FIELDS = {
    "imr_chart": ("violations_individual_count", "violations_mr_count", "violations_total"),
    "xbar_r_chart": ("violations_xbar_count", "violations_r_count", "violations_total"),
    "p_chart": ("violations_total",),
    "c_chart": ("violations_total",),
}
OUTSIDE_LIMITS, EIGHT_SAME_SIDE = "points_outside_limits", "eight_points_same_side"
IMPLEMENTED_RULES = {
    "imr_chart": frozenset({OUTSIDE_LIMITS, EIGHT_SAME_SIDE}),
    "xbar_r_chart": frozenset({OUTSIDE_LIMITS, EIGHT_SAME_SIDE}),
    "p_chart": frozenset({OUTSIDE_LIMITS}),
    "c_chart": frozenset({OUTSIDE_LIMITS, EIGHT_SAME_SIDE}),
}

OBSERVED_FIELDS = ("metrics.best_observed_response",)
PREDICTED_FIELDS = ("metrics.best_predicted_response", "tables.best_predicted")


def protocol_mode(entry: ManifestEntry, arguments: dict[str, Any], data: pd.DataFrame | None) -> Maturity:
    """The maturity can depend on the call: Spearman and Kendall, or a categorical predictor, are assisted."""
    if entry.capability_id == "correlation_matrix" and arguments.get("method", "pearson") != "pearson":
        return "ASSISTITO"
    if entry.capability_id == "multiple_linear_regression" and data is not None:
        for column in arguments.get("x_cols", []):
            series = data[column]
            if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                return "ASSISTITO"
    return entry.maturity


def rejects_null(capability_id: str, metrics: dict[str, Any]) -> bool | None:
    """True when the single test of a run rejects its null hypothesis, False when it does not, None when the run has
    no single decision (a table of terms, discrete levels, no test)."""
    p_value, alpha = metrics.get("p_value"), metrics.get("alpha")
    entry = MANIFEST[capability_id]
    if entry.role not in ("test", "proportion", "normality", "anova") or p_value is None or alpha is None:
        return None
    return p_value < alpha
