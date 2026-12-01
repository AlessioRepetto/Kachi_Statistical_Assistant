from __future__ import annotations

from src.agent.capabilities.common import (
    ALPHA,
    ALTERNATIVE,
    DISTRIBUTION_FIGURE_COLUMNS,
    DISTRIBUTION_FIGURE_METRICS,
    DISTRIBUTION_FIGURE_TABLES,
)
from src.agent.checks_basic import anderson_checks
from src.agent.contracts import Capability, DatasetContract, ParameterSpec, ResultContract
from src.agent.tools import normality_anderson_tool, normality_shapiro_tool, one_sample_ttest_tool


HYPOTHESIS_CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        id="normality_shapiro",
        name="Shapiro-Wilk normality",
        category="statistics",
        purpose="Assess the evidence against the normality of a numeric variable.",
        dataset_required=True,
        supported_request_examples=("Check the normality of cycle_time.",),
        unsupported_request_examples=("Automatically choose the best distribution.",),
        limitations=(
            "With more than 5000 values it tests the first 5000 cleaned values and reports the limitation.",
            "Not rejecting normality is not the same as proving it.",
        ),
        parameters=(ParameterSpec("column", "numeric_column", min_valid=3,
                                  description="A numeric column with at least 3 finite values.",
                                  question="Which numeric column do you want to analyze?"), ALPHA),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(("n", "statistic", "p_value", "alpha", "decision", *DISTRIBUTION_FIGURE_METRICS),
                                       ("distribution_summary",), DISTRIBUTION_FIGURE_TABLES,
                                       table_columns=DISTRIBUTION_FIGURE_COLUMNS, ranges={"p_value": (0, 1)},
                                       nullable_metrics=("n_peaks",)),
        executor=normality_shapiro_tool,
    ),
    Capability(
        id="normality_anderson",
        name="Anderson-Darling normality",
        category="statistics",
        purpose="Assess the evidence against the normality of a numeric variable with tabulated critical values.",
        dataset_required=True,
        supported_request_examples=("Run the Anderson-Darling test on cycle_time.",),
        unsupported_request_examples=("Give me the Anderson-Darling p-value.",),
        limitations=(
            "It requires at least 8 finite values, not all equal.",
            "It produces no p-value or continuous significance level: it uses discrete critical levels.",
            "Not rejecting normality is not the same as proving it.",
        ),
        parameters=(ParameterSpec("column", "numeric_column", min_valid=8,
                                  description="A numeric column with at least 8 finite values, not all equal.",
                                  question="Which numeric column do you want to analyze?"),),
        dataset_contract=DatasetContract(min_rows=8),
        result_contract=ResultContract(
            ("n", "statistic", "levels_rejected", "levels_tested", *DISTRIBUTION_FIGURE_METRICS),
            ("anderson_levels", "distribution_summary"), DISTRIBUTION_FIGURE_TABLES,
            table_columns={"anderson_levels": ("significance_level_pct", "critical_value", "statistic",
                                               "reject_normality"), **DISTRIBUTION_FIGURE_COLUMNS},
            nullable_metrics=("n_peaks",)),
        parameter_checks=anderson_checks,
        executor=normality_anderson_tool,
    ),
    Capability(
        id="one_sample_ttest",
        name="One-sample t-test",
        category="hypothesis_test",
        purpose="Compare the mean of a numeric variable with a specified target.",
        dataset_required=True,
        supported_request_examples=("Check whether the mean cycle time is different from 25.",),
        unsupported_request_examples=("Prove that two processes are equivalent.",),
        limitations=(
            "It is not an equivalence test and does not demonstrate practical relevance.",
            "The assumptions of the t-test must be assessed in the context of the process.",
        ),
        parameters=(ParameterSpec("column", "numeric_column", min_valid=2,
                                  description="A numeric column with at least 2 finite values.",
                                  question="Which numeric column do you want to analyze?"),
                    ParameterSpec("target", "number", description="Finite numeric target.",
                                  question="Which target value do you want to compare the mean with?"),
                    ALPHA, ALTERNATIVE),
        dataset_contract=DatasetContract(min_rows=2),
        result_contract=ResultContract(("n", "sample_mean", "sample_std", "target", "difference",
                                        "statistic", "p_value", "alpha", "alternative", "ci_low", "ci_high",
                                        "cohen_d", "decision"), ranges={"p_value": (0, 1)}),
        executor=one_sample_ttest_tool,
    ),
)
