from __future__ import annotations

from src.agent.capabilities.common import (
    ALPHA,
    ALTERNATIVE,
    GROUP_FIGURE_COLUMNS,
    GROUP_FIGURE_TABLES,
    MEASURES,
    PAIRED_FIGURE_METRICS,
)
from src.agent.checks_hypothesis import (
    chi_square_dataset_checks,
    one_proportion_counts_checks,
    one_proportion_dataset_checks,
    paired_checks,
    two_group_checks,
    two_proportion_counts_checks,
    two_proportion_dataset_checks,
)
from src.agent.contracts import Capability, DatasetContract, ParameterSpec, ResultContract
from src.agent.tools.hypothesis_tools import (
    chi_square_test_dataset_tool,
    mann_whitney_test_tool,
    one_proportion_test_counts_tool,
    one_proportion_test_dataset_tool,
    paired_ttest_tool,
    two_proportion_test_counts_tool,
    two_proportion_test_dataset_tool,
    two_sample_ttest_tool,
    wilcoxon_test_tool,
)


MAX_COUNT = 10**9
P_VALUE = {"p_value": (0, 1)}


def _group_parameters(min_valid: int) -> tuple[ParameterSpec, ...]:
    return (
        ParameterSpec("value_col", "numeric_column", min_valid=min_valid,
                      description="Numeric column to compare.", question="Which numeric column do you want to compare?"),
        ParameterSpec("group_col", "column", description="Column that defines the two independent groups.",
                      question="Which column defines the groups?"),
        ParameterSpec("group_a", "scalar", level_of="group_col",
                      description="First level of the group (exact type of the value in the column).",
                      question="Which level is group A?"),
        ParameterSpec("group_b", "scalar", level_of="group_col",
                      description="Second level of the group, different from the first.",
                      question="Which level is group B?"),
    )


PAIRED_PARAMETERS = (
    ParameterSpec("before_col", "numeric_column", min_valid=1, description="“Before” numeric column.",
                  question="Which column contains the “before” measurement?"),
    ParameterSpec("after_col", "numeric_column", min_valid=1, description="“After” numeric column (different from “before”).",
                  question="Which column contains the “after” measurement?"),
    ParameterSpec("rows_are_pairs", "boolean", must_equal=True,
                  description="User confirmation: each row is the same unit measured twice.",
                  question="Do you confirm that each row represents the same unit measured before and after?"),
)

TARGET_PROPORTION = ParameterSpec("target_prop", "probability", description="Target proportion strictly between 0 and 1.",
                                  question="What is the target proportion (between 0 and 1, exclusive)?")


def _count(name: str, minimum: int, description: str, question: str) -> ParameterSpec:
    return ParameterSpec(name, "integer", minimum=minimum, maximum=MAX_COUNT, description=description, question=question)


EVENT_PARAMETERS = (
    ParameterSpec("outcome_col", "column", description="Outcome column.", question="Which column contains the outcome?"),
    ParameterSpec("success_value", "scalar", level_of="outcome_col",
                  description="Value that represents the event/success (chosen by the user, never inferred).",
                  question="Which value of the outcome column represents the event to count?"),
)


COMPARISON_CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        id="chi_square_test_dataset",
        name="Chi-square test of independence",
        category="hypothesis_test",
        purpose="Test association between two categorical columns from the dataset using their cross table of counts and shares.",
        dataset_required=True,
        supported_request_examples=("Is product family associated with the inspection result?",
                                    "Does the complaint rate differ among suppliers?"),
        unsupported_request_examples=("Does a numeric measurement have the same variance across shifts?",),
        limitations=("Independent observations, 2 to 30 observed levels per column. Numeric binary codes are accepted.",
                     "For a numeric response compared across groups use a t-test or ANOVA. For a comparison of event "
                     "rates between 2 specified groups, a two-proportion test can test a direction.",
                     "Uses complete rows without Yates correction. Sparse expected counts weaken the approximation.",
                     "Association only. For specified predictors of a binary outcome use logistic_regression."),
        parameters=(ParameterSpec("row_col", "column", description="Categorical column for the table rows.",
                                  question="Which column defines the table rows?"),
                    ParameterSpec("col_col", "column", description="Different categorical column for the table columns.",
                                  question="Which column defines the table columns?"), ALPHA),
        dataset_contract=DatasetContract(min_rows=2),
        result_contract=ResultContract(
            ("chi2", "dof", "p_value", "cramers_v", "n", "rows_excluded_missing", "min_expected",
             "share_cells_expected_below_5", "decision"), ("observed", "expected", "residuals", "column_shares"),
            ranges={"p_value": (0, 1), "cramers_v": (0, 1), "share_cells_expected_below_5": (0, 1)},
            table_columns={"observed": ("row_level", "col_level", "count"),
                           "expected": ("row_level", "col_level", "count"),
                           "residuals": ("row_level", "col_level", "adjusted_residual"),
                           "column_shares": ("row_level", "col_level", "share")}),
        parameter_checks=chi_square_dataset_checks,
        executor=chi_square_test_dataset_tool,
    ),
    Capability(
        id="two_sample_ttest",
        name="T-test for two independent groups",
        category="hypothesis_test",
        purpose=("Compare the mean of a numeric variable between two independent groups (Welch by default). The two "
                 "groups are any two levels of the group column, also when it has more levels: one call per pair."),
        dataset_required=True,
        supported_request_examples=("Compare the cycle time between machine A and machine B.",),
        unsupported_request_examples=("Compare before and after on the same units.", "Compare three machines."),
        limitations=(
            "Only two independent groups: for paired measurements the paired t-test is needed, for more groups the ANOVA.",
            "Each group requires at least 2 finite values; levels are compared with their exact type.",
            "By default it does not assume equal variances (Welch); equal_var must be requested explicitly.",
            "It does not demonstrate equivalence or practical relevance.",
        ),
        parameters=(*_group_parameters(2), ALPHA, ALTERNATIVE,
                    ParameterSpec("equal_var", "boolean", required=False, default=False,
                                  description="True assumes equal variances (classic t-test); false uses Welch.",
                                  question="Do you want to assume equal variances?")),
        dataset_contract=DatasetContract(min_rows=4),
        result_contract=ResultContract(
            ("n_a", "n_b", "mean_a", "mean_b", "std_a", "std_b", "difference_mean_a_minus_b", "ci_low", "ci_high",
             "statistic", "p_value", "alpha", "alternative", "equal_var", "levene_statistic", "levene_p_value", "cohen_d", "decision",
             "spread_ratio"),
            ("group_summary",), GROUP_FIGURE_TABLES, table_columns=GROUP_FIGURE_COLUMNS,
            ranges={**P_VALUE, "levene_p_value": (0, 1)}, nullable_metrics=("spread_ratio",)),
        parameter_checks=two_group_checks(2, parametric=True),
        executor=two_sample_ttest_tool,
    ),
    Capability(
        id="mann_whitney_test",
        name="Mann-Whitney test",
        category="hypothesis_test",
        purpose=("Compare two independent groups with a non-parametric rank-based test. The two groups are any two "
                 "levels of the group column, also when it has more levels: one call per pair."),
        dataset_required=True,
        supported_request_examples=("Compare the two groups with a non-parametric test.",),
        unsupported_request_examples=("Compare before and after on the same units.",),
        limitations=(
            "Only two independent groups: for paired measurements Wilcoxon is needed.",
            "It compares ranks and distributions: it does not automatically demonstrate a difference between means.",
            "Each group requires at least one finite value and the values cannot all be equal.",
        ),
        parameters=(*_group_parameters(1), ALPHA, ALTERNATIVE),
        dataset_contract=DatasetContract(min_rows=2),
        result_contract=ResultContract(
            ("n_a", "n_b", "median_a", "median_b", "statistic", "p_value", "alpha", "alternative", "decision",
             "spread_ratio"),
            ("group_summary",), GROUP_FIGURE_TABLES, table_columns=GROUP_FIGURE_COLUMNS, ranges=P_VALUE,
            nullable_metrics=("spread_ratio",)),
        parameter_checks=two_group_checks(1, parametric=False),
        executor=mann_whitney_test_tool,
    ),
    Capability(
        id="paired_ttest",
        name="Paired t-test",
        category="hypothesis_test",
        purpose="Compare two paired measurements on the same units (direction after minus before).",
        dataset_required=True,
        supported_request_examples=("Compare before and after the intervention on the same units.",),
        unsupported_request_examples=("Compare two different machines.",),
        limitations=(
            "It requires the user's confirmation that each row is the same unit measured twice.",
            "It uses only complete, finite pairs on the same row; the two series are not cleaned separately.",
            "The direction is after minus before; the differences cannot all be equal.",
        ),
        parameters=(*PAIRED_PARAMETERS, ALPHA, ALTERNATIVE),
        dataset_contract=DatasetContract(min_rows=2),
        result_contract=ResultContract(
            ("n_pairs", "mean_before", "mean_after", "mean_difference_after_minus_before", "statistic", "p_value",
             "alpha", "alternative", "ci_low", "ci_high", "cohen_dz", "decision", *PAIRED_FIGURE_METRICS), (),
            ("shape_measures",), table_columns={"shape_measures": MEASURES}, ranges=P_VALUE),
        parameter_checks=paired_checks(2, parametric=True),
        executor=paired_ttest_tool,
    ),
    Capability(
        id="wilcoxon_test",
        name="Wilcoxon test for paired data",
        category="hypothesis_test",
        purpose="Compare two paired measurements with a non-parametric signed-rank test.",
        dataset_required=True,
        supported_request_examples=("Compare before and after with a paired non-parametric test.",),
        unsupported_request_examples=("Compare two independent groups.",),
        limitations=(
            "It requires the user's confirmation that each row is the same unit measured twice.",
            "Not applicable if all the differences are zero; with fewer than 6 non-zero differences the power is low.",
            "The direction is after minus before.",
        ),
        parameters=(*PAIRED_PARAMETERS, ALPHA, ALTERNATIVE),
        dataset_contract=DatasetContract(min_rows=1),
        result_contract=ResultContract(
            ("n_pairs", "median_difference_after_minus_before", "statistic", "p_value", "alpha", "alternative",
             "decision", *PAIRED_FIGURE_METRICS), (), ("shape_measures",), table_columns={"shape_measures": MEASURES},
            ranges=P_VALUE),
        parameter_checks=paired_checks(1, parametric=False),
        executor=wilcoxon_test_tool,
    ),
    Capability(
        id="one_proportion_test_counts",
        name="One-proportion z-test (counts)",
        category="hypothesis_test",
        purpose="Compare an observed proportion with a target from counts provided by the user.",
        dataset_required=False,
        supported_request_examples=("I have 12 defectives out of 200 pieces: is the proportion different from 0.10?",),
        unsupported_request_examples=("Calculate the proportion from the outcome column of the dataset.",),
        limitations=(
            "It reads no dataset: successes and observations are provided by the user.",
            "It uses the normal approximation: unreliable with fewer than 5 successes or failures.",
            "The target must be strictly between 0 and 1.",
        ),
        parameters=(_count("successes", 0, "Number of successes/events (integer, not above the observations).",
                           "How many successes/events did you observe?"),
                    _count("nobs", 1, "Number of observations (integer, at least 1).", "Out of how many observations?"),
                    TARGET_PROPORTION, ALPHA, ALTERNATIVE),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("successes", "nobs", "observed_proportion", "target_proportion", "difference", "statistic", "p_value",
             "alpha", "alternative", "ci_low", "ci_high", "decision"), ("counts",),
            ranges={**P_VALUE, "observed_proportion": (0, 1)}),
        parameter_checks=one_proportion_counts_checks,
        executor=one_proportion_test_counts_tool,
    ),
    Capability(
        id="two_proportion_test_counts",
        name="Two-proportion z-test (counts)",
        category="hypothesis_test",
        purpose="Compare two independent proportions from counts provided by the user.",
        dataset_required=False,
        supported_request_examples=("Line A: 10 defectives out of 100; line B: 20 out of 100. Do they differ?",),
        unsupported_request_examples=("Compare the proportions using the dataset columns.",),
        limitations=(
            "It reads no dataset: successes and observations of both groups are provided by the user.",
            "It is not defined if the pooled proportion is 0 or 1.",
            "It uses the normal approximation: unreliable with fewer than 5 successes or failures per group.",
        ),
        parameters=(_count("successes_a", 0, "Successes of group A.", "How many successes in group A?"),
                    _count("nobs_a", 1, "Observations of group A (at least 1).", "How many observations in group A?"),
                    _count("successes_b", 0, "Successes of group B.", "How many successes in group B?"),
                    _count("nobs_b", 1, "Observations of group B (at least 1).", "How many observations in group B?"),
                    ALPHA, ALTERNATIVE),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("successes_a", "nobs_a", "successes_b", "nobs_b", "proportion_a", "proportion_b", "difference_a_minus_b",
             "ci_low", "ci_high", "statistic", "p_value", "alpha", "alternative", "decision"), ("counts",),
            ranges={**P_VALUE, "proportion_a": (0, 1), "proportion_b": (0, 1)}),
        parameter_checks=two_proportion_counts_checks,
        executor=two_proportion_test_counts_tool,
    ),
    Capability(
        id="one_proportion_test_dataset",
        name="One-proportion z-test (from dataset)",
        category="hypothesis_test",
        purpose=("Compare the proportion of a chosen event in a dataset column with a target. The event is any value of "
                 "any column (a 0/1 flag or a category): it tells whether the share of rows with that value differs "
                 "from, or is above or below, a target the user gives."),
        dataset_required=True,
        supported_request_examples=("In the outcome column, is the share of 'KO' different from 0.05?",),
        unsupported_request_examples=("I have 12 defectives out of 200 pieces (counts without a dataset).",),
        limitations=(
            "The event value is chosen by the user and compared with the exact type: it is not assumed that 1 means defect.",
            "Rows with a missing outcome are excluded from the number of observations and declared.",
            "It uses the normal approximation: unreliable with fewer than 5 events or non-events.",
        ),
        parameters=(*EVENT_PARAMETERS, TARGET_PROPORTION, ALPHA, ALTERNATIVE),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("successes", "nobs", "observed_proportion", "target_proportion", "difference", "statistic", "p_value",
             "alpha", "alternative", "ci_low", "ci_high", "decision", "rows_excluded_missing_outcome"), ("counts",),
            ranges={**P_VALUE, "observed_proportion": (0, 1)}),
        parameter_checks=one_proportion_dataset_checks,
        executor=one_proportion_test_dataset_tool,
    ),
    Capability(
        id="two_proportion_test_dataset",
        name="Two-proportion z-test (from dataset)",
        category="hypothesis_test",
        purpose=("Compare the proportion of a chosen event between two groups of a dataset column. The event is any "
                 "value of any column (a 0/1 flag or a category) and the two groups are any two levels of the group "
                 "column, also when it has more (e.g. two of three suppliers). To compare the rate among all the "
                 "levels of a column use chi_square_test_dataset."),
        dataset_required=True,
        supported_request_examples=("Does the share of 'KO' differ between shift 1 and shift 2?",),
        unsupported_request_examples=("Line A: 10 out of 100; line B: 20 out of 100 (counts without a dataset).",),
        limitations=(
            "Event value and group levels are chosen by the user and compared with the exact type.",
            "Rows with a missing outcome are excluded from the number of observations and declared.",
            "It is not defined if the pooled proportion is 0 or 1.",
        ),
        parameters=(*EVENT_PARAMETERS,
                    ParameterSpec("group_col", "column", description="Column that defines the two groups.",
                                  question="Which column defines the groups?"),
                    ParameterSpec("group_a", "scalar", level_of="group_col", description="First level of the group.",
                                  question="Which level is group A?"),
                    ParameterSpec("group_b", "scalar", level_of="group_col", description="Second level, different.",
                                  question="Which level is group B?"),
                    ALPHA, ALTERNATIVE),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("successes_a", "nobs_a", "successes_b", "nobs_b", "proportion_a", "proportion_b", "difference_a_minus_b",
             "ci_low", "ci_high", "statistic", "p_value", "alpha", "alternative", "decision",
             "rows_excluded_missing_outcome"), ("counts",),
            ranges={**P_VALUE, "proportion_a": (0, 1), "proportion_b": (0, 1)}),
        parameter_checks=two_proportion_dataset_checks,
        executor=two_proportion_test_dataset_tool,
    ),
)
