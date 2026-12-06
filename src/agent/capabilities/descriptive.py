from __future__ import annotations

from src.agent.checks_basic import (
    categorical_dataset_checks,
    data_quality_checks,
    grouped_summary_checks,
    iqr_dataset_checks,
)
from src.agent.contracts import Capability, DatasetContract, ParameterSpec, ResultContract
from src.agent.counted_label import labelled_checks, labelled_tool
from src.agent.tools import (
    categorical_summary_tool,
    data_quality_profile_tool,
    grouped_numeric_summary_tool,
    iqr_outliers_tool,
    numeric_summary_tool,
)
from src.agent.validation import numeric_summary_checks


DESCRIPTIVE_CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        id="numeric_summary",
        name="Numeric descriptive statistics",
        category="descriptive",
        purpose=("Calculate descriptive statistics for all numeric columns, or only for the columns chosen. With a 0/1 "
                 "column the mean is the share of 1s; minimum and maximum show which values a column takes (equal when "
                 "it is constant)."),
        dataset_required=True,
        supported_request_examples=("Summarize the numeric variables.",),
        unsupported_request_examples=("Summarize the categories.",),
        limitations=(
            "It considers only columns already recognized as numeric.",
            "It does not compare groups and produces no statistical inference.",
        ),
        parameters=(),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(("row_count", "numeric_column_count"), ("numeric_summary",)),
        dataset_checks=numeric_summary_checks,
        executor=numeric_summary_tool,
    ),
    Capability(
        id="data_quality_profile",
        name="Data quality profile",
        category="descriptive",
        purpose="Summarize column types, missing values, duplicates, constant and quasi-constant columns of the whole dataset.",
        dataset_required=True,
        supported_request_examples=("Check the data quality.", "Are there missing values or duplicates?"),
        unsupported_request_examples=("Fix the missing values.", "Remove the duplicates."),
        limitations=(
            "It only describes: it does not repair, impute or remove observations.",
            "It does not establish whether the data are suitable for a specific statistical method.",
            "Percentages are calculated on the number of rows of the dataset.",
        ),
        parameters=(),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("row_count", "column_count", "duplicate_rows", "duplicate_pct", "columns_with_missing",
             "constant_column_count", "quasi_constant_column_count"),
            ("column_types", "missing_values", "quality_messages"),
            ("constant_columns", "quasi_constant_columns"), ranges={"duplicate_pct": (0, 100)}),
        dataset_checks=data_quality_checks,
        executor=data_quality_profile_tool,
    ),
    Capability(
        id="categorical_summary",
        name="Categorical descriptive statistics",
        category="descriptive",
        purpose=("Summarize the non-numeric columns: counts, missing values, distinct values and most frequent category. "
                 "It gives only the most frequent category of each column: the count of every category is in the bar "
                 "chart or the Pareto analysis, and it does not cross two columns."),
        dataset_required=True,
        supported_request_examples=("Summarize the categorical variables.",),
        unsupported_request_examples=("Compare the categories with a test.",),
        limitations=(
            "It considers the non-numeric columns (text, categories, booleans, dates).",
            "It does not compare groups and produces no statistical inference.",
        ),
        parameters=(),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("row_count", "categorical_column_count"), ("categorical_summary",),
            table_columns={"categorical_summary": ("column", "count", "missing", "n_unique", "top_category",
                                                   "top_frequency", "top_percentage")}),
        dataset_checks=categorical_dataset_checks,
        executor=categorical_summary_tool,
    ),
    Capability(
        id="grouped_numeric_summary",
        name="Numeric statistics by group",
        category="descriptive",
        purpose=("Summarize a numeric variable separately for each level of a group column. With a 0/1 column the mean "
                 "of each group is the share of 1s in it; with label_col and counted_label, the number and share of "
                 "rows with that label; the group column can be any column, also dates without clock times or a period column made "
                 "by the application (calendar date, week, month), for one value per day or per period. With "
                 "group_col_2 its rows are the combinations of two group columns."),
        dataset_required=True,
        supported_request_examples=("Show me the mean and median of cycle_time by machine.",
                                    "Share of late orders for each region within each month.",
                                    "Mean waiting time by clinic and by weekday, one row per combination."),
        unsupported_request_examples=("Check whether the machines differ.",),
        limitations=(
            "It is descriptive: it does not statistically compare the groups.",
            "Rows with a missing value in the numeric column or in the group are excluded and declared.",
        ),
        parameters=(ParameterSpec("numeric_col", "numeric_column", required=False, nullable=True, min_valid=1,
                                  description="Numeric column to summarize; null with label_col.",
                                  question="Which numeric column do you want to summarize?"),
                    ParameterSpec("group_col", "column", description="Column that defines the groups.",
                                  question="Which column defines the groups?"),
                    ParameterSpec("group_col_2", "column", required=False, nullable=True,
                                  description=("Optional second group column, different from group_col: the table "
                                               "then has a row for each combination of the two (a cross table). "
                                               "Null for groups of one column.")),
                    ParameterSpec("label_col", "column", required=False, nullable=True,
                                  description=("Column whose rows with counted_label are counted (per group); 0/1, "
                                               "true/false or categories. Use it instead of numeric_col."),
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
        result_contract=ResultContract(
            ("rows_used", "rows_excluded", "group_count"), ("grouped_summary",),
            table_columns={"grouped_summary": ("count", "mean", "median", "std", "min", "max")}),
        parameter_checks=labelled_checks("grouped_numeric_summary", grouped_summary_checks),
        executor=labelled_tool("grouped_numeric_summary", grouped_numeric_summary_tool),
    ),
    Capability(
        id="iqr_outliers",
        name="Potential outliers with the IQR rule",
        category="descriptive",
        purpose="Count, for each numeric column, the values beyond the thresholds Q1 − 1.5·IQR and Q3 + 1.5·IQR.",
        dataset_required=True,
        supported_request_examples=("Are there anomalous values in cycle_time?", "Check the outliers with the IQR rule."),
        unsupported_request_examples=("List the anomalous rows for me.", "Remove the outliers."),
        limitations=(
            "It returns thresholds and counts per column, not the anomalous rows.",
            "A value outside the thresholds is not automatically an error; it is never removed.",
            "With explicit columns the check is a local projection: the values remain unchanged.",
        ),
        parameters=(),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("columns_checked", "columns_with_outliers", "total_outliers_flagged"), ("iqr_outliers",),
            table_columns={"iqr_outliers": ("column", "q1", "q3", "iqr", "lower_limit", "upper_limit",
                                            "outlier_count", "outlier_pct")}),
        dataset_checks=iqr_dataset_checks,
        executor=iqr_outliers_tool,
    ),
)
