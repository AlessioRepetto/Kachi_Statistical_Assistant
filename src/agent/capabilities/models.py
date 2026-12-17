from __future__ import annotations

from dataclasses import replace

from src.agent.capabilities.common import (
    ALPHA,
    GROUP_FIGURE_COLUMNS,
    GROUP_FIGURE_TABLES,
    MEASURES,
    RESIDUAL_FIGURE_COLUMNS,
    RESIDUAL_FIGURE_METRICS,
    RESIDUAL_FIGURE_TABLES,
)
from src.agent.checks_models import (
    logistic_regression_checks,
    logistic_selection_checks,
    multiple_regression_checks,
    multiple_regression_selection_checks,
    one_way_anova_checks,
    simple_regression_checks,
    two_way_anova_checks,
)
from src.agent.contracts import Capability, DatasetContract, ParameterSpec, ResultContract
from src.agent.capabilities.comparisons import EVENT_PARAMETERS
from src.agent.tools import correlation_matrix_tool
from src.agent.tools.logistic_tools import (
    MODEL_METRICS,
    MODEL_TABLE_COLUMNS,
    SELECTION_TABLE_COLUMNS,
    logistic_regression_selection_tool,
    logistic_regression_tool,
)
from src.agent.tools.model_tools import (
    multiple_linear_regression_tool,
    one_way_anova_tool,
    simple_linear_regression_tool,
    two_way_anova_tool,
)
from src.agent.tools.selection_tools import (
    CANDIDATE_COLUMNS,
    FINAL_METRICS,
    FINAL_TABLES,
    NOT_TESTED_COLUMNS,
    STEP_COLUMNS,
    multiple_regression_selection_tool,
)
from src.agent.validation import correlation_checks
from src.stats.logistic import MODEL_COLUMN_LIMIT


COEFFICIENT_COLUMNS = ("term", "coefficient", "std_error", "t_value", "p_value", "ci_low", "ci_high")
REGRESSION_METRICS = ("n", "r_squared", "adj_r_squared", "rmse", "mae", "alpha", "y_col", "x_cols")
LOGISTIC_PARAMETERS = (
    replace(EVENT_PARAMETERS[0], name="y_col", description="Binary response column with exactly 2 observed values."),
    replace(EVENT_PARAMETERS[1], level_of="y_col"),
)
LOGISTIC_RESULT_METRICS = ("y_col", "success_value", "x_cols", "alpha", *MODEL_METRICS)
LOGISTIC_MODEL_P_COLUMNS = {"coefficients": ("p_value",), "columns": ("p_value",)}
LOGISTIC_METRIC_RANGES = {"llr_p_value": (0, 1), "mcfadden_r2": (0, 1)}


MODEL_CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        id="one_way_anova",
        name="One-way ANOVA with Tukey",
        category="statistics",
        purpose="Compare the mean of a numeric variable between two or more independent groups.",
        dataset_required=True,
        supported_request_examples=("Do the machines have different mean times? Run an ANOVA on cycle_time by machine.",),
        unsupported_request_examples=("Compare before and after on the same units.", "Repeated-measures ANOVA."),
        limitations=(
            "Independent groups: not for paired or repeated measures.",
            "It requires at least 2 levels and at least 2 observations per level (at most 30 levels); non-zero within-group variance.",
            "It includes the Tukey post-hoc comparisons; the assumptions (normal residuals, homogeneous variances) are not verified automatically.",
            "Rows with missing or non-numeric values are excluded and declared.",
        ),
        parameters=(ParameterSpec("response_col", "numeric_column", min_valid=3,
                                  description="Numeric response variable.",
                                  question="Which numeric column is the response?"),
                    ParameterSpec("group_col", "column", description="Factor/group column.",
                                  question="Which column defines the groups?"), ALPHA),
        dataset_contract=DatasetContract(min_rows=4),
        result_contract=ResultContract(
            ("n", "groups", "alpha", "p_value", "decision", "f_statistic", "df_between", "df_within", "spread_ratio",
             *RESIDUAL_FIGURE_METRICS),
            ("anova_table", "group_summary", "tukey_table"), (*GROUP_FIGURE_TABLES, *RESIDUAL_FIGURE_TABLES),
            ranges={"p_value": (0, 1)},
            table_columns={"anova_table": ("term", "sum_sq", "df", "F", "PR(>F)"),
                           "tukey_table": ("group1", "group2", "meandiff", "p-adj", "lower", "upper", "reject"),
                           **GROUP_FIGURE_COLUMNS, **RESIDUAL_FIGURE_COLUMNS,
                           "residual_curve": ("group", "fitted", "n", "q1", "median", "q3", "iqr")},
            p_value_columns={"anova_table": ("PR(>F)",), "tukey_table": ("p-adj",)}, nullable_p_columns=True,
            nullable_metrics=("spread_ratio", *RESIDUAL_FIGURE_METRICS)),
        parameter_checks=one_way_anova_checks,
        executor=one_way_anova_tool,
    ),
    Capability(
        id="two_way_anova",
        name="Two-way ANOVA",
        category="statistics",
        purpose=("Assess the effect of two categorical factors, with or without interaction, on a numeric variable. Its "
                 "table cell_means gives the number of rows (n) and the mean of the response for every pair of levels "
                 "of the two factors: with a 0/1 response it is a cross table of shares (e.g. the defect rate of each "
                 "machine with each supplier), and its n alone is the cross table of counts of the two factors; useful "
                 "also when the test itself is not of interest, and to compare one factor within each level of the "
                 "other."),
        dataset_required=True,
        supported_request_examples=("Assess the effect of operator and shift on cycle_time, with interaction.",),
        unsupported_request_examples=("ANOVA with three factors.", "Post-hoc test for the two-way."),
        limitations=(
            "Exactly two distinct factors with at least 2 levels each (at most 30).",
            "Non-estimable designs (missing cells with interaction, no residual degrees of freedom) are blocked: cells are not invented.",
            "An unbalanced design produces a warning; the assumptions are not verified automatically.",
            "It does not include post-hoc comparisons.",
        ),
        parameters=(ParameterSpec("response_col", "numeric_column", min_valid=3, description="Numeric response variable.",
                                  question="Which numeric column is the response?"),
                    ParameterSpec("factor_a", "column", description="First categorical factor.",
                                  question="Which column is factor A?"),
                    ParameterSpec("factor_b", "column", description="Second categorical factor, different from the first.",
                                  question="Which column is factor B?"),
                    ALPHA,
                    ParameterSpec("include_interaction", "boolean", required=False, default=True,
                                  description="True includes the A×B interaction (default).",
                                  question="Do you want to include the A×B interaction?")),
        dataset_contract=DatasetContract(min_rows=4),
        result_contract=ResultContract(
            ("n", "alpha", "factor_a", "factor_b", "factor_a_levels", "factor_b_levels", "include_interaction",
             "residual_df", "lines_reading", "effect_reversal", *RESIDUAL_FIGURE_METRICS),
            ("anova_table", "decisions", "cell_means"), ("interaction_lines", *RESIDUAL_FIGURE_TABLES),
            table_columns={"anova_table": ("term", "label", "sum_sq", "df"), "decisions": ("term", "label", "p_value", "decision"),
                           "cell_means": ("level_a", "level_b", "n", "mean"),
                           "interaction_lines": ("level_b", "n_means", "mean_at_first_a", "mean_at_last_a",
                                                 "change_first_to_last", "effect_range"),
                           **RESIDUAL_FIGURE_COLUMNS},
            p_value_columns={"anova_table": ("PR(>F)",), "decisions": ("p_value",)}, nullable_p_columns=True,
            nullable_metrics=("effect_reversal", *RESIDUAL_FIGURE_METRICS)),
        parameter_checks=two_way_anova_checks,
        executor=two_way_anova_tool,
    ),
    Capability(
        id="correlation_matrix",
        name="Correlation matrix",
        category="statistics",
        purpose="Calculate correlations and p-values between at least two numeric variables.",
        dataset_required=True,
        supported_request_examples=("Calculate the Pearson correlation between pressure and yield.",),
        unsupported_request_examples=("Prove that pressure causes the yield.",),
        limitations=(
            "It uses only complete rows on the selected columns.",
            "Correlation does not demonstrate causality.",
        ),
        parameters=(ParameterSpec("columns", "column_list", min_items=2, column_type="numeric",
                                  description="At least two distinct, non-constant numeric columns.",
                                  question="Which columns do you want to correlate (at least two)?"),
                    ParameterSpec("method", "choice", required=False, default="pearson",
                                  choices=("pearson", "spearman", "kendall"),
                                  description="Correlation method.", question="Which method do you want to use?")),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(("n", "method", "columns"), ("correlation", "p_values"),
                                       ("nonlinear_pairs", "shape_measures"),
                                       table_columns={"nonlinear_pairs": ("var_a", "var_b", "r", "n"),
                                                      "shape_measures": ("measure", "value")}),
        parameter_checks=correlation_checks,
        executor=correlation_matrix_tool,
    ),
    Capability(
        id="simple_linear_regression",
        name="Simple linear regression",
        category="statistics",
        purpose="Model a numeric response with a single numeric predictor.",
        dataset_required=True,
        supported_request_examples=("Run a regression of yield on pressure.",),
        unsupported_request_examples=("Prove that pressure causes the yield.", "Choose the best model."),
        limitations=(
            "It describes an association conditional on the model: it does not demonstrate causality.",
            "It requires at least 3 complete finite pairs, non-constant X and non-constant Y; perfect fit blocked.",
            "The residuals must be read in the diagnostic charts before trusting the model.",
        ),
        parameters=(ParameterSpec("y_col", "numeric_column", min_valid=3, description="Numeric response variable.",
                                  question="Which numeric column is the response Y?"),
                    ParameterSpec("x_col", "numeric_column", min_valid=3,
                                  description="Numeric predictor, different from Y.",
                                  question="Which numeric column is the predictor X?"), ALPHA),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(
            (*REGRESSION_METRICS, "xy_reading", "turning_x", "n_off_trend", *RESIDUAL_FIGURE_METRICS), ("coefficients",),
            ("xy_curve", *RESIDUAL_FIGURE_TABLES), ranges={"r_squared": (0, 1)},
            table_columns={"coefficients": COEFFICIENT_COLUMNS, "xy_curve": ("x", "y_curve", "spread_in_third"),
                           **RESIDUAL_FIGURE_COLUMNS},
            p_value_columns={"coefficients": ("p_value",)},
            nullable_metrics=("turning_x", "n_off_trend", *RESIDUAL_FIGURE_METRICS)),
        parameter_checks=simple_regression_checks,
        executor=simple_linear_regression_tool,
    ),
    Capability(
        id="multiple_linear_regression",
        name="Multiple linear regression",
        category="statistics",
        purpose=("Model a numeric response with several predictors chosen by the user (categorical ones become "
                 "dummies). The coefficient of a predictor is its association with the response with the other "
                 "predictors held fixed: for a categorical predictor, the difference of each level from the reference "
                 "level at equal values of the others (e.g. whether one supplier is slower also at equal order size)."),
        dataset_required=True,
        supported_request_examples=("Model yield as a function of pressure, temperature and shift.",),
        unsupported_request_examples=("Prove that temperature causes the yield.",),
        limitations=(
            "The predictors are an explicit list chosen by the user (at most 10), all kept in the model; to choose "
            "among candidate columns those that hold, use multiple_regression_selection.",
            "Non-numeric variables are encoded with dummy drop_first=True: reference and columns are declared (categorical with at most 20 levels, at most 30 encoded columns).",
            "Constant predictors, conflicting names after encoding, perfect collinearity and insufficient observations are blocked.",
            "The VIF is calculated by the existing code on the predictor columns without intercept: it must be read with caution.",
            "It does not demonstrate causality; the residuals must be read in the diagnostic charts.",
        ),
        parameters=(ParameterSpec("y_col", "numeric_column", min_valid=5, description="Numeric response variable.",
                                  question="Which numeric column is the response Y?"),
                    ParameterSpec("x_cols", "column_list", min_items=1, max_items=10,
                                  description="Explicit list of predictors (numeric or categorical), different from Y.",
                                  question="Which columns do you want to use as predictors?"), ALPHA),
        dataset_contract=DatasetContract(min_rows=5),
        result_contract=ResultContract(
            (*REGRESSION_METRICS, "n_predictors_after_encoding", *RESIDUAL_FIGURE_METRICS), ("coefficients", "vif"),
            ("encoding", *RESIDUAL_FIGURE_TABLES), ranges={"r_squared": (0, 1)},
            table_columns={"coefficients": COEFFICIENT_COLUMNS, "vif": ("variable", "vif"), **RESIDUAL_FIGURE_COLUMNS},
            p_value_columns={"coefficients": ("p_value",)}, nullable_metrics=RESIDUAL_FIGURE_METRICS),
        parameter_checks=multiple_regression_checks,
        executor=multiple_linear_regression_tool,
    ),
    Capability(
        id="multiple_regression_selection",
        name="Multiple linear regression with selection of the columns",
        category="statistics",
        purpose=("Choose, among candidate columns, those that explain a numeric response together (forward selection: "
                 "partial F test of each column, every VIF of the model below 5): for every candidate whether it "
                 "holds, adds no demonstrated evidence, does not hold or is excluded by the VIF limit, with the order "
                 "of entry and the final model."),
        dataset_required=True,
        supported_request_examples=("Which of temperature, pressure, shift and supplier explain the yield together?",
                                    "Choose the columns that matter for the cycle time among these candidates."),
        unsupported_request_examples=("Prove that temperature causes the yield.",
                                      "Logistic regression of a yes/no outcome."),
        limitations=(
            "Criterion of the application (user decision of 10 December 2026, not a protocol of the course material): "
            "always forward selection; a column enters when the p-value of the partial F test of all its terms is "
            "below alpha divided by the number of candidate columns and every VIF of the model stays below 5 with it; "
            "among those, the lowest p-value enters; it stops when no column can enter. A column significant but kept "
            "out by the VIF is not separable from the columns it overlaps with; a column that passes alone and not "
            "with the others has no demonstrated additional evidence, which is not inseparability.",
            "Every model is the registered multiple regression: at most 10 columns per model and the same checks; when "
            "the limit stops the selection the result says so, and the columns refused at a step are listed with "
            "the reason.",
            "Refused, with the reason of every column, when no model can be estimated.",
            "Each model uses the rows complete for its own columns; a column left out may still have an effect (these "
            "data do not show that it has none), "
            "and columns that matter only together can stay out.",
            "For a response with two values (yes/no, 0/1, an event) use logistic_regression_selection: a linear "
            "regression on 0/1 is not a method for a binary response.",
            "It does not demonstrate causality; the residuals of the final model must be read.",
        ),
        parameters=(ParameterSpec("y_col", "numeric_column", min_valid=5, description="Numeric response variable.",
                                  question="Which numeric column is the response Y?"),
                    ParameterSpec("x_cols", "column_list", min_items=2, max_items=30,
                                  description="Candidate columns (numeric or categorical), different from Y.",
                                  question="Which columns are the candidates?"),
                    ParameterSpec("group_cols", "column_list", required=False, nullable=True, min_items=1,
                                  description="Numeric candidate columns to read by groups (one term per group).",
                                  question="Which numeric candidate columns should be read by groups?"), ALPHA),
        dataset_contract=DatasetContract(min_rows=5),
        result_contract=ResultContract(
            ("y_col", "x_cols", "group_cols", "alpha", "method", "test", "threshold", "vif_limit", "n_candidates",
             "selected_columns", "n_selected", "column_limit",
             "column_limit_reached", "rows_in_table", "rows_left_out", "y_two_values", *FINAL_METRICS),
            ("candidates",), ("steps", "not_tested", *FINAL_TABLES), ranges={"r_squared": (0, 1)},
            table_columns={"candidates": CANDIDATE_COLUMNS, "steps": STEP_COLUMNS, "not_tested": NOT_TESTED_COLUMNS,
                           "coefficients": COEFFICIENT_COLUMNS, "vif": ("variable", "vif"),
                           **RESIDUAL_FIGURE_COLUMNS},
            p_value_columns={"candidates": ("p_value_alone", "p_value_in_model", "p_value_if_added",
                                            "p_value_alone_same_rows"), "steps": ("p_value",),
                             "coefficients": ("p_value",)}, nullable_p_columns=True,
            nullable_metrics=("rows_left_out", *FINAL_METRICS)),
        parameter_checks=multiple_regression_selection_checks,
        executor=multiple_regression_selection_tool,
    ),
    Capability(
        id="logistic_regression",
        name="Logistic regression",
        category="statistics",
        purpose="Model the odds of a chosen binary event as a function of specified numeric or categorical predictors.",
        dataset_required=True,
        supported_request_examples=("Model the odds of a rejected part using pressure and shift.",
                                    "Does account age relate to the chance of renewal after adjusting for plan?"),
        unsupported_request_examples=("Model a numeric cycle time.", "Fit an interaction for an outcome with 3 classes."),
        limitations=("Use linear regression for a numeric response. The user must specify which observed value "
                     "is the event. Ask if it is unclear and keep the original value type.",
                     "Uses complete rows and fits main effects.",
                     "Separation, insufficient cases and VIF at least 5 are refused. Categories use reference encoding.",
                     "Odds ratios describe conditional odds. Inference assumes independent rows and linear effects "
                     "of numeric predictors on the log odds. The model describes associations."),
        parameters=(*LOGISTIC_PARAMETERS,
                    ParameterSpec("x_cols", "column_list", min_items=1, max_items=MODEL_COLUMN_LIMIT,
                                  description="Numeric or categorical predictors, distinct from the binary response.",
                                  question="Which columns should be predictors?"), ALPHA),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(
            LOGISTIC_RESULT_METRICS, ("coefficients", "columns", "vif", "event_shares"), ("encoding",),
            ranges=LOGISTIC_METRIC_RANGES, table_columns=MODEL_TABLE_COLUMNS, p_value_columns=LOGISTIC_MODEL_P_COLUMNS),
        parameter_checks=logistic_regression_checks,
        executor=logistic_regression_tool,
    ),
    Capability(
        id="logistic_regression_selection",
        name="Logistic regression with selection of the columns",
        category="statistics",
        purpose="Select predictors of a chosen binary event by forward likelihood-ratio tests and report each candidate.",
        dataset_required=True,
        supported_request_examples=("Which candidate conditions are associated with the odds of a rejected part?",
                                    "Among the possible predictors, which jointly explain whether a shipment arrives on time?"),
        unsupported_request_examples=("Select predictors for a numeric yield.",),
        limitations=("For a numeric response use multiple_regression_selection. The user must specify which observed "
                     "value is the event. Ask if it is unclear and keep the original value type.",
                     "At each forward step the lowest likelihood-ratio p-value must be below alpha divided by the number "
                     "of candidates and every VIF must stay below 5.",
                     "Both fits in a likelihood-ratio comparison use the same complete rows. Models may use different rows across steps.",
                     "Uses the registered logistic regression with at most 10 columns per model. The selection is exploratory."),
        parameters=(*LOGISTIC_PARAMETERS,
                    ParameterSpec("x_cols", "column_list", min_items=2, max_items=30,
                                  description="Candidate numeric or categorical columns, distinct from the binary response.",
                                  question="Which columns are the candidates?"),
                    ParameterSpec("group_cols", "column_list", required=False, nullable=True, min_items=1,
                                  description="Numeric candidates to read as categories.",
                                  question="Which numeric candidates should be read by groups?"), ALPHA),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(
            (*LOGISTIC_RESULT_METRICS, "group_cols", "method", "test", "threshold", "vif_limit", "n_candidates",
             "selected_columns", "n_selected", "column_limit", "column_limit_reached", "rows_in_table"),
            ("candidates",), ("steps", "not_tested", *MODEL_TABLE_COLUMNS), ranges=LOGISTIC_METRIC_RANGES,
            table_columns={**SELECTION_TABLE_COLUMNS, **MODEL_TABLE_COLUMNS}, nullable_metrics=MODEL_METRICS,
            p_value_columns={**LOGISTIC_MODEL_P_COLUMNS,
                             "candidates": ("p_value_alone", "p_value_in_model", "p_value_if_added",
                                            "p_value_alone_same_rows"),
                             "steps": ("p_value",)}, nullable_p_columns=True),
        parameter_checks=logistic_selection_checks,
        executor=logistic_regression_selection_tool,
    ),
)
