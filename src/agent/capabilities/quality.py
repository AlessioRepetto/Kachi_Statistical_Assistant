from __future__ import annotations

from src.agent.capabilities.common import (
    ALPHA,
    CHART_FIGURE_COLUMNS,
    CHART_FIGURE_METRICS,
    CHART_FIGURE_NULLABLE,
    CHART_FIGURE_TABLES,
    DISTRIBUTION_FIGURE_COLUMNS,
    DISTRIBUTION_FIGURE_METRICS,
    DISTRIBUTION_FIGURE_TABLES,
    ORDER_COL,
    ORDER_MODE,
)
from src.agent.checks_quality import (
    c_chart_checks,
    capability_checks,
    imr_checks,
    p_chart_checks,
    xbar_r_checks,
)
from src.agent.contracts import Capability, DatasetContract, ParameterSpec, ResultContract
from src.agent.counted_label import labelled_checks, labelled_tool
from src.agent.tools import pareto_analysis_tool
from src.agent.tools.spc_tools import c_chart_tool, imr_chart_tool, normal_capability_tool, p_chart_tool, xbar_r_chart_tool
from src.agent.validation import pareto_checks


SPEC_METRICS = ("observed_below_lsl", "observed_above_usl", "observed_outside_limits", "observed_ppm_below_lsl",
                "observed_ppm_above_usl", "observed_ppm_outside", "estimated_ppm_below_lsl", "estimated_ppm_above_usl",
                "mean_offset_from_center_sd",
                "mean_offset_from_center_pct", "optimistic_estimate_beyond")


SPC_LIMITATIONS = (
    "Data structure and order are declared by the user and cannot be inferred: a date/time column alone does not confirm chronology or rational subgroups.",
    "Order by column: the column must be numeric or date/time, with no missing values and no ties that change the sequence.",
    "The implemented rules (points outside the limits; 8 points on the same side for the value charts) do not prove stability in the general sense.",
)


QUALITY_CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        id="pareto_analysis",
        name="Pareto analysis",
        category="quality",
        purpose=("Sort categories by frequency or count and calculate cumulative percentages; with label_col and "
                 "counted_label, by their rows with that label."),
        dataset_required=True,
        supported_request_examples=("Create a Pareto of the defect types.",),
        unsupported_request_examples=("Automatically find the root cause of the defects.",),
        limitations=(
            "The Pareto prioritizes categories but does not identify root causes.",
            "Aggregated counts must be non-negative and have a positive total.",
        ),
        parameters=(ParameterSpec("category_col", "column", description="A category column with usable values.",
                                  question="Which column contains the categories?"),
                    ParameterSpec("count_col", "numeric_column", required=False, nullable=True,
                                  description="Non-negative counts; null to count the rows.",
                                  question="Which column contains the counts?"),
                    ParameterSpec("label_col", "column", required=False, nullable=True,
                                  description=("Column whose rows with counted_label are counted (per category); 0/1, "
                                               "true/false or categories. Use it instead of count_col."),
                                  question="Which column holds the value to count?"),
                    ParameterSpec("counted_label", "scalar", required=False, nullable=True, level_of="label_col",
                                  description=("The value of label_col whose rows are counted, as the user's words name it (also 1, "
                                               "true or a category). When they name the event that the column's name describes (e.g. "
                                               "non-conforming pieces for a 0/1 column nonconforming, late tickets for a true/false column "
                                               "late), it is 1 for a 0/1 column and true for a true/false column. "
                                               "When their words do not say which value, leave it empty: the "
                                               "application asks the user; never choose it yourself."),
                                  question="Which value of the column is the one to count?")),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(("category_count", "total_count", "vital_few_count"), ("pareto",)),
        parameter_checks=labelled_checks("pareto_analysis", pareto_checks),
        executor=labelled_tool("pareto_analysis", pareto_analysis_tool),
    ),
    Capability(
        id="imr_chart",
        name="I-MR control chart",
        category="quality",
        purpose="Monitor individual measurements in order with the individuals and moving range chart.",
        dataset_required=True,
        supported_request_examples=("Make an I-MR chart of cycle_time ordered by timestamp.",),
        unsupported_request_examples=("Tell me whether the process is capable.", "Chart for subgroups of 5."),
        limitations=(
            "For individual measurements (one per point), at least 3 finite values.",
            *SPC_LIMITATIONS,
        ),
        parameters=(ParameterSpec("value_col", "numeric_column", min_valid=3, description="Individual numeric measurement.",
                                  question="Which numeric column contains the measurements?"), ORDER_MODE, ORDER_COL),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(
            ("n", "center", "ucl", "lcl", "sigma", "mr_center", "mr_ucl", "mr_lcl", "violations_individual_count",
             "violations_mr_count", "violations_total", "order_basis", *CHART_FIGURE_METRICS),
            ("individual_limits", "mr_limits"), ("violations_individual", "violations_mr", *CHART_FIGURE_TABLES),
            table_columns=CHART_FIGURE_COLUMNS, nullable_metrics=CHART_FIGURE_NULLABLE),
        parameter_checks=imr_checks,
        executor=imr_chart_tool,
    ),
    Capability(
        id="xbar_r_chart",
        name="Control chart of the subgroup means (Xbar-R or Xbar-S)",
        category="quality",
        purpose=("Monitor the mean and the variation of rational subgroups: Xbar-R when the subgroups have the same "
                 "size from 2 to 10, Xbar-S with the limits of each subgroup when the sizes differ (for example "
                 "after missing values) or are larger than 10."),
        dataset_required=True,
        supported_request_examples=("Make an Xbar-R chart of diameter with subgroup = lot (rational samples).",
                                    "Chart of the subgroup means when some subgroups lost values."),
        unsupported_request_examples=("Chart for individual measurements.",),
        limitations=(
            "At least 2 subgroups, each with at least 2 values; the user confirms that they are rational subgroups.",
            "With ordering by column, ties between different subgroups are blocked.",
            *SPC_LIMITATIONS,
        ),
        parameters=(ParameterSpec("value_col", "numeric_column", min_valid=4, description="Numeric measurement.",
                                  question="Which numeric column contains the measurements?"),
                    ParameterSpec("subgroup_col", "column", description="Column that identifies the subgroup.",
                                  question="Which column identifies the subgroups?"),
                    ParameterSpec("rational_subgroups_confirmed", "boolean", must_equal=True,
                                  description="User confirmation: the subgroups are rational.",
                                  question="Do you confirm that the subgroups are rational (variation only within the subgroup)?"),
                    ORDER_MODE, ORDER_COL),
        dataset_contract=DatasetContract(min_rows=4),
        result_contract=ResultContract(
            ("n_subgroups", "subgroup_size", "subgroup_sizes", "chart_type", "xbar_center", "xbar_ucl", "xbar_lcl",
             "r_center", "r_ucl", "r_lcl", "s_center", "s_ucl", "s_lcl", "violations_xbar_count",
             "violations_r_count", "violations_total", "order_basis", *CHART_FIGURE_METRICS),
            ("summary", "limits"), ("violations_xbar", "violations_r", "violations_s", *CHART_FIGURE_TABLES),
            table_columns=CHART_FIGURE_COLUMNS,
            nullable_metrics=(*CHART_FIGURE_NULLABLE, "subgroup_size", "r_center", "r_ucl", "r_lcl", "s_center",
                              "s_ucl", "s_lcl")),
        parameter_checks=xbar_r_checks,
        executor=xbar_r_chart_tool,
    ),
    Capability(
        id="p_chart",
        name="P control chart",
        category="quality",
        purpose=("Monitor the proportion of defective units, from counts with sample size or (bernoulli) from the "
                 "rows of defective_col equal to counted_label, as the user names it, in samples made of the rows with "
                 "the same value of the order column: with a period column made by the application or dates without "
                 "clock times, the share per day or per period; with clock times, a sample per exact time."),
        dataset_required=True,
        supported_request_examples=("Make a P chart with defectives and inspected pieces per day.",),
        unsupported_request_examples=("Chart for number of defects per unit.",),
        limitations=(
            "`counts` mode: non-negative integer defectives, positive integer total inspected, defectives not above the total.",
            "`bernoulli` mode: the rows with counted_label in defective_col are counted in each sample of the indicated sample column (at least 2 samples); rows without a value are left out; single rows as samples are not allowed.",
            *SPC_LIMITATIONS,
        ),
        parameters=(ParameterSpec("input_mode", "choice", choices=("counts", "bernoulli"),
                                  description="'counts' (defectives + total inspected) or 'bernoulli' (0/1 outcomes aggregated per sample).",
                                  question="Are the data counts of defectives with total inspected or 0/1 outcomes per unit?"),
                    ParameterSpec("defective_col", "column",
                                  description=("Column of the defectives (counts mode, numeric) or of the outcome "
                                               "(bernoulli mode: 0/1, true/false or categories, counted by "
                                               "counted_label)."),
                                  question="Which column contains the defectives or the outcome?"),
                    ParameterSpec("counted_label", "scalar", required=False, nullable=True, level_of="defective_col",
                                  description=("The value of defective_col whose rows are counted, as the user's words name it (also 1, "
                                               "true or a category). When they name the event that the column's name describes (e.g. "
                                               "non-conforming pieces for a 0/1 column nonconforming, late tickets for a true/false column "
                                               "late), it is 1 for a 0/1 column and true for a true/false column. "
                                               "When their words do not say which value, leave it empty: the "
                                               "application asks the user; never choose it yourself."),
                                  question="Which value of the column is the one to count?"),
                    ParameterSpec("sample_size_col", "column", required=False, nullable=True,
                                  description="Total inspected column (counts mode only).",
                                  question="Which column contains the total inspected per sample?"),
                    ORDER_MODE, ORDER_COL),
        dataset_contract=DatasetContract(min_rows=2),
        result_contract=ResultContract(
            ("input_mode", "n_samples", "center", "total_defectives", "total_inspected", "violations_total",
             "order_basis", *CHART_FIGURE_METRICS), ("p_chart_data",), ("violations", *CHART_FIGURE_TABLES),
            ranges={"center": (0, 1)}, table_columns=CHART_FIGURE_COLUMNS, nullable_metrics=CHART_FIGURE_NULLABLE),
        parameter_checks=labelled_checks("p_chart", p_chart_checks),
        executor=labelled_tool("p_chart", p_chart_tool),
    ),
    Capability(
        id="c_chart",
        name="C control chart",
        category="quality",
        purpose=("Monitor the number of defects per inspection unit of constant size; with label_col and "
                 "counted_label, the rows with that label for each value of the order column (a unit or a period)."),
        dataset_required=True,
        supported_request_examples=("Make a C chart of the defects per inspected board (constant opportunity).",),
        unsupported_request_examples=("Chart with units of variable size.", "Proportion of defective units."),
        limitations=(
            "Non-negative integer counts for at least 2 units; the user confirms that the defect opportunity is constant.",
            "Do not use with variable exposure or unit size.",
            *SPC_LIMITATIONS,
        ),
        parameters=(ParameterSpec("count_col", "numeric_column", required=False, nullable=True,
                                  description="Defect count per unit (a row per unit); null with label_col.",
                                  question="Which column contains the defect counts?"),
                    ParameterSpec("label_col", "column", required=False, nullable=True,
                                  description=("Column whose rows with counted_label are counted (for each value of order_col, which is then required); 0/1, "
                                               "true/false or categories. Use it instead of count_col."),
                                  question="Which column holds the value to count?"),
                    ParameterSpec("counted_label", "scalar", required=False, nullable=True, level_of="label_col",
                                  description=("The value of label_col whose rows are counted, as the user's words name it (also 1, "
                                               "true or a category). When they name the event that the column's name describes (e.g. "
                                               "non-conforming pieces for a 0/1 column nonconforming, late tickets for a true/false column "
                                               "late), it is 1 for a 0/1 column and true for a true/false column. "
                                               "When their words do not say which value, leave it empty: the "
                                               "application asks the user; never choose it yourself."),
                                  question="Which value of the column is the one to count?"),
                    ParameterSpec("constant_opportunity_confirmed", "boolean", must_equal=True,
                                  description="User confirmation: constant defect opportunity across units.",
                                  question="Do you confirm that each unit has the same defect opportunity?"),
                    ORDER_MODE, ORDER_COL),
        dataset_contract=DatasetContract(min_rows=2),
        result_contract=ResultContract(
            ("n_units", "center", "ucl", "lcl", "total_defects", "violations_total", "order_basis", *CHART_FIGURE_METRICS),
            ("limits",), ("violations", *CHART_FIGURE_TABLES), table_columns=CHART_FIGURE_COLUMNS,
            nullable_metrics=CHART_FIGURE_NULLABLE),
        parameter_checks=labelled_checks("c_chart", c_chart_checks),
        executor=labelled_tool("c_chart", c_chart_tool),
    ),
    Capability(
        id="normal_capability",
        name="Normal process capability",
        category="quality",
        purpose="Estimate Cp/Cpk/Pp/Ppk, DPMO and sigma level against specification limits provided by the user.",
        dataset_required=True,
        supported_request_examples=("Calculate the capability of diameter with LSL 9.5 and USL 10.5.",),
        unsupported_request_examples=("Certify that the process is capable and stable.", "Non-normal capability."),
        limitations=(
            "The indices are conditional estimates: process stability is NOT verified and normality is only checked with a screening.",
            "A single overall standard deviation: Cp = Pp and Cpk = Ppk (no within estimate).",
            "It requires at least 5 finite values with positive standard deviation and at least one limit; with both, LSL < USL.",
            "Cp and Pp are null with a single limit; the Cpk threshold (default 1.33) and the alpha of the interpretation are declared.",
        ),
        parameters=(ParameterSpec("value_col", "numeric_column", min_valid=5, description="Continuous numeric measurement.",
                                  question="Which numeric column contains the measurements?"),
                    ParameterSpec("lsl", "number", required=False, nullable=True, description="Lower specification limit.",
                                  question="What is the lower specification limit (LSL)?"),
                    ParameterSpec("usl", "number", required=False, nullable=True, description="Upper specification limit.",
                                  question="What is the upper specification limit (USL)?"),
                    ParameterSpec("target", "number", required=False, nullable=True, description="Optional target.",
                                  question="What is the target value?"),
                    ParameterSpec("cpk_threshold", "number", required=False, default=1.33, minimum=0.0,
                                  exclusive_minimum=True, description="Reference threshold of the Cpk (default 1.33).",
                                  question="Which reference Cpk threshold do you want to use?"),
                    ALPHA),
        dataset_contract=DatasetContract(min_rows=5),
        result_contract=ResultContract(
            ("n", "mean", "std_overall", "cpk", "ppk", "estimated_dpmo", "cpk_threshold", "alpha", "stability_verified",
             *SPEC_METRICS, *DISTRIBUTION_FIGURE_METRICS),
            ("capability_summary",), DISTRIBUTION_FIGURE_TABLES, table_columns=DISTRIBUTION_FIGURE_COLUMNS,
            ranges={"estimated_dpmo": (0, 1_000_000), "normality_p_value": (0, 1), "observed_ppm_outside": (0, 1_000_000),
                    "estimated_ppm_below_lsl": (0, 1_000_000), "estimated_ppm_above_usl": (0, 1_000_000)},
            nullable_metrics=("lsl", "usl", "target", "cp", "pp", "estimated_sigma_level", "normality_statistic",
                              "normality_p_value", "observed_below_lsl", "observed_above_usl", "observed_ppm_below_lsl",
                              "observed_ppm_above_usl", "estimated_ppm_below_lsl", "estimated_ppm_above_usl",
                              "mean_offset_from_center_sd", "mean_offset_from_center_pct",
                              "n_peaks")),
        parameter_checks=capability_checks,
        executor=normal_capability_tool,
    ),
)
