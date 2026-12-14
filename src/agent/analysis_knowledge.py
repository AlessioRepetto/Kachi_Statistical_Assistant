from __future__ import annotations

from dataclasses import dataclass

from src.agent.variable_profile import StatisticalType, Suitability


@dataclass(frozen=True)
class AnalyticalOperation:
    id: str
    method_name: str
    meaning: str
    requirements: str
    limits: str


@dataclass(frozen=True)
class AnalysisGoal:
    id: str
    description: str
    operations: tuple[str, ...]
    essential: tuple[str, ...]
    conditions: tuple[tuple[str, str], ...] = ()
    open_ended: bool = False

    def condition_for(self, operation: str) -> str | None:
        return dict(self.conditions).get(operation)


@dataclass(frozen=True)
class AnalyticalQuestion:
    """A question above the operations. `automatic` lists the operations a broad request may run without a choice the
    user must make; the others in `operations` stay proposals until the user supplies what `needs` describes."""

    id: str
    title: str
    meaning: str
    operations: tuple[str, ...]
    automatic: tuple[str, ...] = ()
    needs: str | None = None
    answered_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class KnowledgeConcept:
    id: str
    title: str
    text: str
    operations: tuple[str, ...] = ()


# Conditions are finite identifiers evaluated by Python; the model never supplies logic.
CONDITIONS = {
    "time_order_confirmed": ("The user confirmed which column defines the time order of the observations or that the rows are "
                             "already in chronological order."),
}


OPERATIONS = (
    AnalyticalOperation(
        "describe_numeric_distribution", "Numeric descriptive summary",
        "Summarize location, spread and missing values of numeric variables.",
        "One or more numeric columns with finite values.",
        "It is descriptive: it does not demonstrate the absence of anomalies, stability or capability of the process.",
    ),
    AnalyticalOperation(
        "describe_categorical_distribution", "Categorical descriptive summary",
        "Summarize counts, missing values, distinct values and most frequent category of the non-numeric columns.",
        "At least one non-numeric column.",
        "It is descriptive: it does not compare groups or produce inference.",
    ),
    AnalyticalOperation(
        "describe_numeric_by_group", "Numeric statistics by group",
        "Summarize a numeric variable separately for each group.",
        "A numeric column and a column that defines the groups, indicated by the user.",
        "It is descriptive: it does not statistically compare the groups.",
    ),
    AnalyticalOperation(
        "profile_data_quality", "Data quality profile",
        "Assess column types, missing values, duplicates and constant columns of the whole dataset.",
        "A loaded dataset.",
        "It only describes: it does not repair, impute or remove observations.",
    ),
    AnalyticalOperation(
        "detect_outliers", "Detection of extreme observations (IQR rule)",
        "Identify, for each numeric column, how many values exceed the thresholds of the IQR rule.",
        "One or more numeric columns with finite values.",
        ("It reports thresholds and counts per column, not the rows: an extreme value is not automatically an "
         "error. It is meaningless on two-valued flags or identifiers."),
    ),
    AnalyticalOperation(
        "test_normality_shapiro", "Shapiro-Wilk normality test",
        "Assess the evidence against the normality of a single numeric variable.",
        "A numeric column with at least 3 finite values.",
        "It concerns only normality; not rejecting the hypothesis does not prove that the data are normal.",
    ),
    AnalyticalOperation(
        "test_normality_anderson", "Anderson-Darling normality test",
        "Assess the evidence against the normality of a numeric variable with tabulated critical values.",
        "A numeric column with at least 8 finite values, not all equal.",
        "It produces no p-value; not rejecting the hypothesis does not prove normality.",
    ),
    AnalyticalOperation(
        "compare_mean_to_target", "One-sample t-test",
        "Compare the mean of a numeric variable with a target value indicated by the user.",
        "A numeric column, a numeric target and at least 2 finite values.",
        "It is not an equivalence test nor a check of conformity to specifications or of practical relevance.",
    ),
    AnalyticalOperation(
        "compare_two_group_means", "T-test for two independent groups (Welch)",
        "Compare the mean of a numeric variable between two independent groups indicated by the user.",
        "A numeric column, a group column and two distinct levels, with at least 2 values per group.",
        "Independent groups: it does not apply to paired or repeated measures; it does not demonstrate equivalence.",
    ),
    AnalyticalOperation(
        "compare_two_group_distributions", "Mann-Whitney test",
        "Compare two independent groups with a non-parametric rank-based test.",
        "A numeric column, a group column and two distinct levels, with observations in both.",
        "It concerns ranks and distributions: it does not automatically demonstrate a difference between the means.",
    ),
    AnalyticalOperation(
        "compare_paired_means", "Paired t-test",
        "Compare two paired measurements on the same units (for example before and after).",
        ("Two different numeric columns, rows that represent the same units and confirmation by the user of "
         "the paired structure."),
        "The pairs are the rows: the direction is after minus before; it does not apply to independent groups.",
    ),
    AnalyticalOperation(
        "compare_paired_distributions", "Wilcoxon test for paired data",
        "Compare two paired measurements with a non-parametric signed-rank test.",
        "Two different numeric columns, rows that represent the same units, differences not all zero.",
        "Not applicable if all the differences are zero; it does not apply to independent groups.",
    ),
    AnalyticalOperation(
        "test_one_proportion_counts", "One-proportion z-test (counts)",
        "Compare an observed proportion with a target proportion starting from counts provided by the user.",
        "Number of successes, number of observations and target proportion between 0 and 1 (exclusive); no dataset.",
        "It uses the normal approximation: unreliable with few events or small samples.",
    ),
    AnalyticalOperation(
        "test_two_proportions_counts", "Two-proportion z-test (counts)",
        "Compare two independent proportions starting from counts provided by the user.",
        "Successes and observations of both groups; no dataset.",
        "It uses the normal approximation: not defined if the pooled proportion is 0 or 1.",
    ),
    AnalyticalOperation(
        "test_one_proportion_dataset", "One-proportion z-test (from dataset)",
        "Compare the proportion of an event in a dataset column with a target proportion.",
        "Outcome column, value that represents the event chosen by the user and target proportion.",
        "The event value is never inferred; rows with a missing outcome are excluded.",
    ),
    AnalyticalOperation(
        "test_two_proportions_dataset", "Two-proportion z-test (from dataset)",
        "Compare the proportion of an event between two groups of a dataset column.",
        "Outcome column, event value, group column and two distinct levels chosen by the user.",
        "The event value and the groups are never inferred; rows with a missing outcome are excluded.",
    ),
    AnalyticalOperation(
        "test_categorical_independence", "Chi-square test of independence",
        "Test association between two categorical variables using their observed and expected counts.",
        "Two distinct categorical or binary columns and independent observations.",
        "Sparse expected counts can weaken the approximation. Association does not establish a cause.",
    ),
    AnalyticalOperation(
        "compare_group_means_anova", "One-way ANOVA with Tukey comparisons",
        "Compare the mean of a numeric variable between two or more independent groups.",
        "A numeric column, a group column with at least 2 levels and at least 2 observations per level.",
        "It does not apply to paired measures; significance does not indicate which groups differ (see Tukey).",
    ),
    AnalyticalOperation(
        "analyze_two_factor_anova", "Two-way ANOVA",
        "Assess the effect of two categorical factors, with or without interaction, on a numeric variable.",
        "A numeric column, two distinct factor columns and enough cells to estimate the model.",
        "Non-estimable designs (missing cells, no residual degrees of freedom) are blocked.",
    ),
    AnalyticalOperation(
        "assess_numeric_association", "Correlation between numeric variables",
        "Measure the association between at least two numeric variables.",
        "At least two non-constant numeric columns with complete rows.",
        "It does not demonstrate causality and does not replace a regression.",
    ),
    AnalyticalOperation(
        "fit_simple_regression", "Simple linear regression",
        "Model a numeric response with a single numeric predictor.",
        "A response column Y and a column X, numeric and distinct, at least 3 complete pairs and non-constant X.",
        "It describes an association conditional on the model: it does not demonstrate causality.",
    ),
    AnalyticalOperation(
        "fit_multiple_regression", "Multiple linear regression",
        "Model a numeric response with several predictors chosen by the user (categorical ones become dummies).",
        "A numeric response and an explicit list of predictors; enough observations after encoding.",
        "Every predictor chosen stays in the model (choosing among candidates is the selection of the columns); it "
        "does not demonstrate causality.",
    ),
    AnalyticalOperation(
        "select_regression_columns", "Multiple linear regression with selection of the columns",
        "Choose, among candidate columns, those that explain a numeric response together, and read each candidate.",
        "A numeric response and at least two candidate columns; at least one model the regression can estimate.",
        "Provisional criterion of the application; a column left out may still have an effect (these data do not show "
        "that it has none); it does not "
        "demonstrate causality.",
    ),
    AnalyticalOperation(
        "fit_logistic_regression", "Logistic regression",
        "Model the odds of a chosen binary event as a function of specified predictors.",
        "A binary response, its typed event value and one or more numeric or categorical predictors.",
        "Odds ratios describe conditional odds. The model describes associations.",
    ),
    AnalyticalOperation(
        "select_logistic_columns", "Logistic regression with selection of the columns",
        "Select predictors for a chosen binary event by forward likelihood-ratio tests.",
        "A binary response, its typed event value and at least two candidate columns.",
        "The selection is exploratory. A column left out may still be associated with the outcome.",
    ),
    AnalyticalOperation(
        "rank_category_contributions", "Pareto analysis",
        "Sort categories by frequency or count and calculate the cumulative percentages.",
        "A category column, with an optional column of non-negative counts.",
        "It prioritizes the categories but does not identify the root cause.",
    ),
    AnalyticalOperation(
        "assess_process_stability", "Stability assessment (SPC)",
        "Check whether the process is under statistical control and detect special causes of variation.",
        ("The data structure declared by the user (individual measurements, rational subgroups, proportions of "
         "defectives or counts of defects) and an order confirmed by the user."),
        ("The chart is chosen from the declared structure, never inferred; a descriptive summary does not "
         "replace a chart."),
    ),
    AnalyticalOperation(
        "imr_chart", "I-MR control chart",
        "Monitor individual measurements in order with the individuals and moving range chart.",
        "A numeric measurement with at least 3 values and an order declared by the user.",
        "The implemented rules (points outside the limits, 8 points on the same side) do not prove general stability.",
    ),
    AnalyticalOperation(
        "xbar_r_chart", "Control chart of the subgroup means (X-bar R or X-bar S)",
        ("Monitor the mean and the variation of rational subgroups: X-bar R with subgroups of the same size from 2 "
         "to 10, X-bar S with the limits of each subgroup when the sizes differ or are larger than 10."),
        ("A numeric measurement, a subgroup identifier, at least 2 subgroups of at least 2 measurements each and "
         "confirmation that the subgroups are rational."),
        "It requires a subgroup structure defined by the user.",
    ),
    AnalyticalOperation(
        "p_chart", "P control chart",
        "Monitor the proportion of defective units over time.",
        "Counts of defectives with sample size, or 0/1 outcomes with the column that defines the samples.",
        "Not suitable for counts of defects per unit; it requires a declared order.",
    ),
    AnalyticalOperation(
        "c_chart", "C control chart",
        "Monitor the number of defects per inspection unit of constant size.",
        "Non-negative integer counts, at least 2 units and constant defect opportunity confirmed by the user.",
        "Do not use with variable exposure or unit size.",
    ),
    AnalyticalOperation(
        "assess_normal_process_capability", "Process capability (Cp/Cpk/Pp/Ppk)",
        "Compare the variability of the process with the specification limits.",
        ("A numeric measurement, at least one specification limit provided by the user and a stable process "
         "with approximately normal data."),
        "The indices make sense only if the process is stable; not replaceable with a t-test.",
    ),
    AnalyticalOperation(
        "prioritize_inputs_cause_effect", "Cause & Effect matrix",
        "Prioritize the process inputs against the CTQs with relationship scores 0/1/3/9 and CTQ weights.",
        "A structured table provided by the user with inputs, CTQs, weights 1-10 and complete scores.",
        "The scores are user judgments: no score is inferred or completed.",
    ),
    AnalyticalOperation(
        "prioritize_failure_modes_fmea", "FMEA with RPN ranking",
        "Prioritize the failure modes with RPN = severity × occurrence × detection.",
        "A structured FMEA table provided by the user with complete integer ratings from 1 to 10.",
        "A very high severity may require action even with a low RPN; the ratings belong to the user.",
    ),
    AnalyticalOperation(
        "design_factorial_experiment", "Two-level full factorial DOE plan",
        "Generate the run plan of a two-level full factorial experiment.",
        ("From 2 to 8 factors with a name and two different levels, replicates from 1 to 10, randomization and "
         "seed; no dataset."),
        "The plan contains experimental settings, not measurements: the responses must be measured by the user.",
    ),
    AnalyticalOperation(
        "analyze_doe_main_effects", "DOE: main effects",
        "Estimate the main effects of the two-level factors of an experiment already carried out.",
        "A measured numeric response and two-level factors indicated by the user.",
        "With few replicates it is screening, not definitive inference.",
    ),
    AnalyticalOperation(
        "analyze_doe_interactions", "DOE: two-factor interactions",
        "Estimate the two-factor interactions and the combined ranking of the effects.",
        "A measured numeric response and at least two two-level factors.",
        "With few replicates it is screening, not definitive inference.",
    ),
    AnalyticalOperation(
        "fit_doe_model", "DOE: linear model",
        "Fit a linear model on the coded factors (with or without interactions) and report the diagnostics.",
        "A measured numeric response and two-level factors; residual degrees of freedom for inference.",
        "A saturated model has no reliable inference (p-values and intervals not available).",
    ),
    AnalyticalOperation(
        "optimize_doe_response", "DOE: simple optimization",
        "Indicate the best combinations observed and predicted by the model for a chosen objective.",
        "Measured response, two-level factors and explicit objective (maximize, minimize or target).",
        "The predicted combinations are model estimates, not an optimum confirmed experimentally.",
    ),
    AnalyticalOperation(
        "plot_histogram", "Histogram",
        "Show the distribution of a numeric variable, with an optional group.",
        "A numeric column; optional group indicated by the user.",
        "It is an exploratory chart: it runs no test or inference.",
    ),
    AnalyticalOperation(
        "plot_boxplot", "Box plot",
        "Show the median, quartiles and outer values of a numeric variable, with an optional group.",
        "A numeric column; optional group indicated by the user.",
        "It is an exploratory chart: it runs no test or inference.",
    ),
    AnalyticalOperation(
        "plot_bar_chart", "Frequency bar chart",
        "Show the frequencies of the values of a categorical variable.",
        "A categorical column.",
        "It is an exploratory chart: it runs no test or inference.",
    ),
    AnalyticalOperation(
        "plot_scatter", "Scatter plot",
        "Show the relationship between two numeric variables, with trend line and optional group.",
        "Two distinct numeric columns; optional group indicated by the user.",
        "It is an exploratory chart: the line is not a validated regression nor does it prove causality.",
    ),
    AnalyticalOperation(
        "plot_line", "Line chart",
        "Show the trend of a numeric variable against an order column, with an optional group.",
        "An X column indicated by the user as order, a numeric Y column; optional group.",
        "It is an exploratory chart: it proves neither stability nor trend.",
    ),
    AnalyticalOperation(
        "plot_correlation_heatmap", "Correlation heatmap",
        "Show the correlations between numeric variables chosen by the user.",
        "At least two non-constant numeric columns indicated by the user.",
        "It is a descriptive chart: it produces no p-value or inference.",
    ),
)

OPERATION_REGISTRY = {operation.id: operation for operation in OPERATIONS}

# Manual page of the application that covers each operation (executable or not): drives the chat availability.
MANUAL_PAGES = {
    "describe_numeric_distribution": "02 — Data Overview",
    "test_normality_shapiro": "04 — Normality",
    "compare_mean_to_target": "05 — Hypothesis Tests",
    "assess_numeric_association": "07 — Regression",
    "rank_category_contributions": "08 — Pareto Analysis",
    "describe_categorical_distribution": "02 — Data Overview",
    "describe_numeric_by_group": "02 — Data Overview",
    "profile_data_quality": "02 — Data Overview",
    "detect_outliers": "02 — Data Overview",
    "test_normality_anderson": "04 — Normality",
    "compare_two_group_means": "05 — Hypothesis Tests",
    "compare_two_group_distributions": "05 — Hypothesis Tests",
    "compare_paired_means": "05 — Hypothesis Tests",
    "compare_paired_distributions": "05 — Hypothesis Tests",
    "test_one_proportion_counts": "05 — Hypothesis Tests",
    "test_two_proportions_counts": "05 — Hypothesis Tests",
    "test_one_proportion_dataset": "05 — Hypothesis Tests",
    "test_two_proportions_dataset": "05 — Hypothesis Tests",
    "test_categorical_independence": "05 — Hypothesis Tests",
    "compare_group_means_anova": "06 — ANOVA",
    "analyze_two_factor_anova": "06 — ANOVA",
    "fit_simple_regression": "07 — Regression",
    "fit_multiple_regression": "07 — Regression",
    "select_regression_columns": "07 — Regression",
    "fit_logistic_regression": "07 — Regression",
    "select_logistic_columns": "07 — Regression",
    "assess_process_stability": "09 — Control Charts",
    "imr_chart": "09 — Control Charts",
    "xbar_r_chart": "09 — Control Charts",
    "p_chart": "09 — Control Charts",
    "c_chart": "09 — Control Charts",
    "assess_normal_process_capability": "10 — Capability Analysis",
    "prioritize_inputs_cause_effect": "11 — Cause & Effect Matrix",
    "prioritize_failure_modes_fmea": "12 — FMEA",
    "design_factorial_experiment": "13 — DOE",
    "analyze_doe_main_effects": "13 — DOE",
    "analyze_doe_interactions": "13 — DOE",
    "fit_doe_model": "13 — DOE",
    "optimize_doe_response": "13 — DOE",
    "plot_histogram": "03 — Graphical Analysis",
    "plot_boxplot": "03 — Graphical Analysis",
    "plot_bar_chart": "03 — Graphical Analysis",
    "plot_scatter": "03 — Graphical Analysis",
    "plot_line": "03 — Graphical Analysis",
    "plot_correlation_heatmap": "03 — Graphical Analysis",
}


GOALS = (
    AnalysisGoal(
        "descriptive_overview", "Descriptive overview of numeric and categorical variables.",
        ("describe_numeric_distribution", "describe_categorical_distribution"), ("describe_numeric_distribution",),
    ),
    AnalysisGoal(
        "categorical_overview", "Describe the distribution of a categorical variable (frequencies and bar chart).",
        ("describe_categorical_distribution", "plot_bar_chart"), ("describe_categorical_distribution", "plot_bar_chart"),
    ),
    AnalysisGoal(
        "data_quality_check", "Check the data quality (missing values, duplicates, constants, extreme values).",
        ("profile_data_quality", "detect_outliers", "describe_numeric_distribution"), ("profile_data_quality",),
    ),
    AnalysisGoal(
        "grouped_description", "Describe a numeric variable by group.",
        ("describe_numeric_by_group",), ("describe_numeric_by_group",),
    ),
    AnalysisGoal(
        "numeric_diagnostic", "Understand whether a numeric variable shows problems or anomalous behavior.",
        ("describe_numeric_distribution", "assess_process_stability", "detect_outliers"),
        ("describe_numeric_distribution",),
        conditions=(("assess_process_stability", "time_order_confirmed"),),
    ),
    AnalysisGoal(
        "process_stability", "Assess process stability and special causes of variation.",
        ("assess_process_stability", "describe_numeric_distribution"), ("assess_process_stability",),
        conditions=(("assess_process_stability", "time_order_confirmed"),),
    ),
    AnalysisGoal(
        "process_capability", "Assess the process capability against specification limits.",
        ("assess_normal_process_capability", "describe_numeric_distribution"), ("assess_normal_process_capability",),
    ),
    AnalysisGoal(
        "normality_check", "Check the normality of a numeric variable.",
        ("test_normality_shapiro", "test_normality_anderson"), ("test_normality_shapiro",),
    ),
    AnalysisGoal(
        "mean_vs_target", "Compare the mean of a variable with a target.",
        ("compare_mean_to_target",), ("compare_mean_to_target",),
    ),
    AnalysisGoal(
        "two_group_comparison", "Compare a numeric variable between two independent groups.",
        ("compare_two_group_means", "compare_two_group_distributions", "describe_numeric_by_group"),
        ("compare_two_group_means",),
    ),
    AnalysisGoal(
        "multi_group_comparison", "Compare the mean of a numeric variable between several groups.",
        ("compare_group_means_anova", "describe_numeric_by_group"), ("compare_group_means_anova",),
    ),
    AnalysisGoal(
        "two_factor_effects", "Assess the effect of two categorical factors on a numeric variable.",
        ("analyze_two_factor_anova",), ("analyze_two_factor_anova",),
    ),
    AnalysisGoal(
        "paired_comparison", "Compare two paired measurements on the same units (before/after).",
        ("compare_paired_means", "compare_paired_distributions"), ("compare_paired_means",),
    ),
    AnalysisGoal(
        "one_proportion_check", "Compare a proportion with a target.",
        ("test_one_proportion_counts", "test_one_proportion_dataset"),
        ("test_one_proportion_counts", "test_one_proportion_dataset"),
    ),
    AnalysisGoal(
        "two_proportion_comparison", "Compare two independent proportions.",
        ("test_two_proportions_counts", "test_two_proportions_dataset"),
        ("test_two_proportions_counts", "test_two_proportions_dataset"),
    ),
    AnalysisGoal(
        "numeric_association", "Assess the association between numeric variables.",
        ("assess_numeric_association",), ("assess_numeric_association",),
    ),
    AnalysisGoal(
        "regression_modeling", "Model a numeric response with one or more predictors chosen by the user.",
        ("fit_simple_regression", "fit_multiple_regression", "select_regression_columns"),
        ("fit_simple_regression", "fit_multiple_regression", "select_regression_columns"),
    ),
    AnalysisGoal(
        "category_prioritization", "Prioritize categories of defects or events.",
        ("rank_category_contributions",), ("rank_category_contributions",),
    ),
    AnalysisGoal(
        "cause_effect_prioritization", "Prioritize the process inputs against the CTQs.",
        ("prioritize_inputs_cause_effect",), ("prioritize_inputs_cause_effect",),
    ),
    AnalysisGoal(
        "failure_mode_prioritization", "Prioritize the failure modes with the FMEA.",
        ("prioritize_failure_modes_fmea",), ("prioritize_failure_modes_fmea",),
    ),
    AnalysisGoal(
        "experiment_design", "Generate the plan of a factorial experiment.",
        ("design_factorial_experiment",), ("design_factorial_experiment",),
    ),
    AnalysisGoal(
        "doe_analysis", "Analyze a factorial experiment already carried out.",
        ("analyze_doe_main_effects", "analyze_doe_interactions", "fit_doe_model", "optimize_doe_response"),
        ("analyze_doe_main_effects",),
    ),
    AnalysisGoal(
        "graphical_exploration", "Explore the data with a chart.",
        ("plot_histogram", "plot_boxplot", "plot_bar_chart", "plot_scatter", "plot_line", "plot_correlation_heatmap"),
        ("plot_histogram", "plot_boxplot", "plot_bar_chart", "plot_scatter", "plot_line", "plot_correlation_heatmap"),
    ),
    AnalysisGoal(
        "problem_investigation", "Investigate a broad question about the problem of a response variable.",
        ("profile_data_quality", "describe_numeric_distribution", "plot_histogram", "plot_boxplot"),
        ("profile_data_quality", "describe_numeric_distribution", "plot_histogram"),
    ),
    AnalysisGoal(
        "explicit_methods", "The user explicitly requested one or more specific methods.",
        tuple(operation.id for operation in OPERATIONS), (), open_ended=True,
    ),
)

GOAL_REGISTRY = {goal.id: goal for goal in GOALS}


QUESTIONS = (
    AnalyticalQuestion(
        "assess_data_adequacy", "Data adequacy",
        ("Check completeness and quality of the data before interpreting them (missing values, duplicates, "
         "constant columns)."),
        ("profile_data_quality", "detect_outliers"), ("profile_data_quality",),
        answered_by=("profile_data_quality",),
    ),
    AnalyticalQuestion(
        "characterize_outcome", "Behavior of the response variable",
        "Describe location, spread and shape of the response variable.",
        ("describe_numeric_distribution", "plot_histogram", "plot_boxplot", "test_normality_shapiro",
         "test_normality_anderson", "describe_categorical_distribution", "plot_bar_chart"),
        ("describe_numeric_distribution", "plot_histogram"), "the response variable (Y/CTQ)",
        answered_by=("describe_numeric_distribution", "test_normality_shapiro", "test_normality_anderson",
                     "describe_categorical_distribution"),
    ),
    AnalyticalQuestion(
        "assess_performance_against_criterion", "Performance against a criterion",
        "Assess whether the observed level is acceptable against a target, specifications or a benchmark.",
        ("assess_normal_process_capability", "compare_mean_to_target", "test_one_proportion_counts",
         "test_one_proportion_dataset"), (),
        "a target, specification limits or a benchmark provided by the user",
        answered_by=("assess_normal_process_capability", "compare_mean_to_target", "test_one_proportion_counts",
                     "test_one_proportion_dataset"),
    ),
    AnalyticalQuestion(
        "assess_process_stability", "Process stability",
        "Assess whether the variation is due only to common causes, with observations in order.",
        ("assess_process_stability", "imr_chart", "xbar_r_chart", "p_chart", "c_chart"), (),
        "the order column and the structure of the observations",
        answered_by=("assess_process_stability", "imr_chart", "xbar_r_chart", "p_chart", "c_chart"),
    ),
    AnalyticalQuestion(
        "compare_outcome_across_groups", "Differences between groups",
        "Compare the response variable across the levels of a grouping variable.",
        ("describe_numeric_by_group", "compare_two_group_means", "compare_group_means_anova",
         "compare_two_group_distributions"), (),
        "the grouping variable",
        answered_by=("compare_two_group_means", "compare_group_means_anova", "compare_two_group_distributions"),
    ),
    AnalyticalQuestion(
        "assess_numeric_associations", "Associations with numeric variables",
        "Assess the association between the response variable and other numeric variables (it is not causality).",
        ("plot_scatter", "plot_correlation_heatmap", "assess_numeric_association", "fit_simple_regression"), (),
        "the numeric variables to consider", answered_by=("assess_numeric_association", "fit_simple_regression"),
    ),
    AnalyticalQuestion(
        "assess_multivariable_explanation", "Multivariable explanation",
        "Model the response variable with several explanatory variables chosen by the user.",
        ("fit_multiple_regression", "select_regression_columns", "analyze_two_factor_anova"), (),
        "the predictors or factors to use",
        answered_by=("fit_multiple_regression", "select_regression_columns", "analyze_two_factor_anova"),
    ),
    AnalyticalQuestion(
        "identify_investigation_priorities", "Investigation priorities",
        "Sort categories of events or defects by frequency to decide where to investigate.",
        ("rank_category_contributions", "prioritize_inputs_cause_effect", "prioritize_failure_modes_fmea"), (),
        "the category column to prioritize",
        answered_by=("rank_category_contributions", "prioritize_inputs_cause_effect", "prioritize_failure_modes_fmea"),
    ),
    AnalyticalQuestion(
        "assess_action_readiness", "Readiness for an action",
        ("Establish whether the evidence allows proposing an intervention: with only observed associations, "
         "investigation priorities and hypotheses are formulated, not proven levers."),
        ("design_factorial_experiment", "analyze_doe_main_effects", "analyze_doe_interactions", "fit_doe_model",
         "optimize_doe_response"), (), "evidence beyond mere association",
    ),
)

QUESTION_REGISTRY = {question.id: question for question in QUESTIONS}


CONCEPTS = (
    KnowledgeConcept(
        "process_stability",
        "Process stability and common/special causes",
        ("A process is stable when its variation is due only to common causes. Special causes are variations "
         "attributable to specific events and are detected with control charts applied to data in time order "
         "or to rational subgroups. The chart is chosen from the data structure declared by the user. A "
         "descriptive summary is not enough to establish stability and the absence of signals in the "
         "implemented rules does not prove general stability."),
        ("assess_process_stability", "imr_chart", "xbar_r_chart", "p_chart", "c_chart"),
    ),
    KnowledgeConcept(
        "process_capability",
        "Process capability",
        ("The capability indices (Cp, Cpk, Pp, Ppk) compare the process variability with the specification "
         "limits and must be interpreted only if the process is stable and, for the normal version, the data "
         "are approximately normal. The specification limits must be provided by the user. The implementation "
         "uses a single overall standard deviation: Cp equals Pp and Cpk equals Ppk."),
        ("assess_normal_process_capability",),
    ),
    KnowledgeConcept(
        "distribution_shape",
        "Distribution shape and normality",
        ("The shape of the distribution is assessed with graphical tools (histogram, Q-Q plot) and tests such "
         "as Shapiro-Wilk or Anderson-Darling. A test does not replace graphical inspection and not rejecting "
         "normality does not prove it."),
        ("test_normality_shapiro", "test_normality_anderson"),
    ),
    KnowledgeConcept(
        "outliers",
        "Extreme observations",
        ("An extreme observation is far from the rest of the data; it may be a measurement error or a real "
         "event. It must be flagged and investigated, not removed automatically."),
        ("detect_outliers",),
    ),
    KnowledgeConcept(
        "association",
        "Association and causality",
        ("Correlation measures the association between numeric variables; it does not demonstrate that one "
         "causes the other."),
        ("assess_numeric_association", "fit_simple_regression", "fit_multiple_regression", "select_regression_columns"),
    ),
    KnowledgeConcept(
        "pareto",
        "Pareto principle",
        ("The Pareto ranks the categories of a factor by how much they contribute to the total of a phenomenon "
         "(number of events or sum of an additive quantity, such as pieces, costs or minutes), with cumulative "
         "share: a few categories often explain most of the phenomenon and become the priorities. It does not "
         "compare means between groups and does not identify the root cause."),
        ("rank_category_contributions",),
    ),
    KnowledgeConcept(
        "mean_vs_target",
        "Comparison of a mean with a target",
        ("The one-sample t-test assesses whether the mean differs from a stated target. Statistical "
         "significance and practical relevance are different things; the test does not verify conformity to "
         "specifications."),
        ("compare_mean_to_target",),
    ),
    KnowledgeConcept(
        "group_comparison",
        "Comparison between groups",
        ("To compare the means of two independent groups the t-test (Welch version) is used, for more groups "
         "the ANOVA with Tukey comparisons; non-parametric tests compare ranks. For measurements on the same "
         "units (before/after) paired tests are needed: confusing independent groups and pairs is a "
         "methodological error."),
        ("compare_two_group_means", "compare_two_group_distributions", "compare_paired_means",
         "compare_paired_distributions", "compare_group_means_anova"),
    ),
    KnowledgeConcept(
        "experiment_design",
        "Design of experiments (DOE)",
        ("A two-level full factorial experiment tries all the combinations of the factor levels. The plan "
         "contains the settings of the runs, not the measurements: the response must be measured by the user "
         "before the analysis of the effects."),
        ("design_factorial_experiment", "analyze_doe_main_effects", "analyze_doe_interactions", "fit_doe_model",
         "optimize_doe_response"),
    ),
    KnowledgeConcept(
        "dmaic",
        "DMAIC",
        ("DMAIC is the Lean Six Sigma cycle Define, Measure, Analyze, Improve, Control for improving an existing "
         "process. The assistant follows a project phase by phase with the approved DMAIC knowledge, runs only "
         "registered analyses and helps in words with the work done outside the application."),
    ),
)

CONCEPT_REGISTRY = {concept.id: concept for concept in CONCEPTS}


def knowledge_prompt_payload() -> dict:
    """Concise approved index for prompts: ids and meanings, never executable capability ids."""
    return {
        "operations": [{"id": op.id, "meaning": op.meaning, "requirements": op.requirements} for op in OPERATIONS],
        "goals": [{"id": goal.id, "description": goal.description, "operations": list(goal.operations),
                   "essential_operations": list(goal.essential),
                   "conditions": dict(goal.conditions)} for goal in GOALS],
        "conditions": CONDITIONS,
        "concepts": [{"id": concept.id, "title": concept.title} for concept in CONCEPTS],
        "questions": [{"id": question.id, "meaning": question.meaning} for question in QUESTIONS],
    }


@dataclass(frozen=True)
class SuitabilityRule:
    """Methodological verdict of a variable's statistical type in a role of an operation (approved knowledge only:
    the capability registry still decides what is executable and the capability validators still run)."""

    role: str
    statistical_type: StatisticalType
    verdict: Suitability
    reason: str
    operation: str = "*"


_DISCRETE_IQR = (("has few distinct values (discrete variable): if the values are concentrated the IQR rule flags only "
                  "values different from the mode, which are not automatically errors or anomalies"))
SUITABILITY_RULES = (
    SuitabilityRule("outlier_target", StatisticalType.BINARY, Suitability.UNSUITABLE,
                    "is a two-valued variable (flag): the IQR rule is meaningless on an indicator",
                    "detect_outliers"),
    SuitabilityRule("outlier_target", StatisticalType.IDENTIFIER, Suitability.UNSUITABLE,
                    "is an identifier: its values are labels, not measurements", "detect_outliers"),
    SuitabilityRule("outlier_target", StatisticalType.NUMERIC_DISCRETE, Suitability.SUITABLE_WITH_CAUTION,
                    _DISCRETE_IQR, "detect_outliers"),
    SuitabilityRule("outlier_target", StatisticalType.NUMERIC_CONTINUOUS, Suitability.SUITABLE, "", "detect_outliers"),
    SuitabilityRule("group", StatisticalType.IDENTIFIER, Suitability.UNSUITABLE,
                    "is an identifier (almost every value is unique): it does not define comparable groups"),
    SuitabilityRule("group", StatisticalType.NUMERIC_CONTINUOUS, Suitability.UNSUITABLE,
                    ("is a numeric variable with many distinct values: it does not define comparable groups (the creation "
                     "of bins is not available in the assistant)")),
    SuitabilityRule("group", StatisticalType.NUMERIC_DISCRETE, Suitability.SUITABLE_WITH_CAUTION,
                    "has numeric values that would be treated as categories: use only if they are group codes"),
    SuitabilityRule("group", StatisticalType.BINARY, Suitability.SUITABLE, ""),
    SuitabilityRule("group", StatisticalType.CATEGORICAL, Suitability.SUITABLE, ""),
    SuitabilityRule("predictor", StatisticalType.IDENTIFIER, Suitability.UNSUITABLE,
                    "is an identifier: it is not a substantive explanatory variable"),
    SuitabilityRule("predictor", StatisticalType.BINARY, Suitability.SUITABLE_WITH_CAUTION,
                    "has only two values: the estimated effect is a difference between two levels, not a slope"),
    SuitabilityRule("association", StatisticalType.IDENTIFIER, Suitability.UNSUITABLE,
                    "is an identifier: an association with a label has no meaning"),
    SuitabilityRule("association", StatisticalType.BINARY, Suitability.SUITABLE_WITH_CAUTION,
                    "has only two values: the correlation with an indicator must be read with caution"),
    SuitabilityRule("response", StatisticalType.IDENTIFIER, Suitability.UNSUITABLE,
                    "is an identifier: it is not a measurement to analyze"),
    SuitabilityRule("response", StatisticalType.BINARY, Suitability.SUITABLE, "", "fit_logistic_regression"),
    SuitabilityRule("response", StatisticalType.BINARY, Suitability.SUITABLE, "", "select_logistic_columns"),
    SuitabilityRule("predictor", StatisticalType.BINARY, Suitability.SUITABLE, "", "fit_logistic_regression"),
    SuitabilityRule("predictor", StatisticalType.BINARY, Suitability.SUITABLE, "", "select_logistic_columns"),
    SuitabilityRule("response", StatisticalType.BINARY, Suitability.SUITABLE_WITH_CAUTION,
                    ("has only two values: the mean is a proportion and the hypotheses on the numeric distribution do not "
                     "hold")),
)

# Capability parameters that play a substantive role; plots and descriptive summaries stay free (exploration).
PARAMETER_ROLES = {
    "group_col": "group", "factor_a": "group", "factor_b": "group", "factor_cols": "group",
    "row_col": "group", "col_col": "group",
    "x_col": "predictor", "x_cols": "predictor",
    "y_col": "response", "response_col": "response", "value_col": "response", "numeric_col": "response",
}
ASSOCIATION_OPERATIONS = {"assess_numeric_association"}
ROLE_EXEMPT_OPERATIONS = {"describe_numeric_by_group"}


def suitability_rule(role: str, statistical_type: StatisticalType, operation: str) -> SuitabilityRule | None:
    """Most specific rule: the operation's own first, then the wildcard rule of the role."""
    specific = [rule for rule in SUITABILITY_RULES
                if rule.role == role and rule.statistical_type == statistical_type and rule.operation == operation]
    general = [rule for rule in SUITABILITY_RULES
               if rule.role == role and rule.statistical_type == statistical_type and rule.operation == "*"]
    return (specific or general or [None])[0]


# ---------------------------------------------------------------- DMAIC route knowledge (approved texts, IT/EN)
# Reason codes are the only explanation the route may carry: the model selects codes, Python expands these texts.
REASON_TEXTS: dict[str, tuple[str, str]] = {
    "define_measure_and_success": (
        "Define which variable measures the problem and how success is judged (an objective, limits or a benchmark).",
        "Define which variable measures the problem and how success is judged (a target, limits or a benchmark)."),
    "establish_baseline": (
        "Establish the starting situation on the data provided, without yet judging it.",
        "Establish the starting situation on the data provided, without judging it yet."),
    "check_data_adequacy": (
        "Check that the data are adequate (completeness, duplicates, constant columns) before interpreting them.",
        "Check that the data are adequate (completeness, duplicates, constant columns) before interpreting them."),
    "characterize_distribution": (
        "Describe location, spread and shape of the response variable.",
        "Describe location, spread and shape of the response variable."),
    "compare_selected_groups": (
        ("Compare the response between the groups you choose: an observed difference is a hypothesis to "
         "investigate, not a cause."),
        "Compare the response across the groups you choose: an observed difference is a hypothesis to investigate, not a cause."),
    "explore_selected_association": (
        ("Explore the relationships with the variables you choose: an association does not demonstrate that "
         "one causes the other."),
        "Explore relationships with the variables you choose: an association does not show that one causes the other."),
    "require_performance_criterion": (
        ("Without a criterion (target, specifications, benchmark) one cannot say whether the observed level is "
         "acceptable."),
        "Without a criterion (target, specifications, benchmark) one cannot say whether the observed level is acceptable."),
    "assess_temporal_variation": (
        "If the observations have an order in time, assess the variation with a control chart.",
        "If the observations have an order in time, assess variation with a control chart."),
    "validate_intervention_hypothesis": (
        ("Check the intervention hypotheses that came up before deciding on an action: associations alone are "
         "not enough."),
        "Verify the intervention hypotheses that emerged before deciding on an action: associations alone are not enough."),
    "monitor_sustained_performance": (
        "Define how to monitor the performance over time (monitoring requirements).",
        "Define how performance will be monitored over time (monitoring requirements)."),
    "prioritize_investigation": (
        "Sort the categories to decide where to investigate first: it does not identify the root cause.",
        "Rank categories to decide where to investigate first: it does not identify the root cause."),
    "explain_execution_gap": (
        "This step concerns a method that the assistant cannot run: objective and requirements are described.",
        "This step concerns a method the assistant cannot execute: its purpose and requirements are described."),
}
assert len(REASON_TEXTS) == 12

PHASE_TEXTS: dict[str, tuple[str, str]] = {
    "Define": ("Define — define the problem, measure and success criterion", "Define — problem, measure and success criterion"),
    "Measure": ("Measure — measure the starting situation", "Measure — measure the starting situation"),
    "Analyze": ("Analyze — look for relationships and differences to investigate", "Analyze — look for relationships and differences to investigate"),
    "Improve": ("Improve — verify the intervention hypotheses", "Improve — verify intervention hypotheses"),
    "Control": ("Control — monitor the performance over time", "Control — monitor performance over time"),
}

# Phase where each approved question belongs in the methodological route (a question never completes a phase).
QUESTION_PHASE: dict[str, str] = {
    "assess_performance_against_criterion": "Define", "assess_data_adequacy": "Measure", "characterize_outcome": "Measure",
    "assess_process_stability": "Measure", "compare_outcome_across_groups": "Analyze",
    "assess_numeric_associations": "Analyze", "assess_multivariable_explanation": "Analyze",
    "identify_investigation_priorities": "Analyze", "assess_action_readiness": "Improve",
}
PHASE_DEFAULT_REASONS: dict[str, tuple[str, ...]] = {
    "Define": ("define_measure_and_success", "require_performance_criterion"),
    "Measure": ("establish_baseline", "check_data_adequacy", "characterize_distribution"),
    "Analyze": ("compare_selected_groups", "explore_selected_association"),
    "Improve": ("validate_intervention_hypothesis",),
    "Control": ("monitor_sustained_performance",),
}
QUESTION_REASON: dict[str, str] = {
    "assess_data_adequacy": "check_data_adequacy", "characterize_outcome": "characterize_distribution",
    "assess_performance_against_criterion": "require_performance_criterion",
    "assess_process_stability": "assess_temporal_variation", "compare_outcome_across_groups": "compare_selected_groups",
    "assess_numeric_associations": "explore_selected_association",
    "assess_multivariable_explanation": "explore_selected_association",
    "identify_investigation_priorities": "prioritize_investigation",
    "assess_action_readiness": "validate_intervention_hypothesis",
}

# Question -> estimand -> operations that answer it (in full) or contribute (in part). The table describes the
# question: coverage is always computed from the validated evidence of the instance, never granted by a category.
ESTIMAND_ANSWERED_BY: dict[str, tuple[str, ...]] = {
    "DATA_QUALITY": ("profile_data_quality",),
    "NUMERIC_DISTRIBUTION": ("describe_numeric_distribution",),
    "NORMALITY_ASSESSMENT": ("test_normality_shapiro", "test_normality_anderson"),
    "CATEGORY_FREQUENCIES": ("describe_categorical_distribution",),
    "GROUP_MEAN_DIFFERENCE": ("compare_two_group_means", "compare_group_means_anova"),
    "GROUP_DISTRIBUTION_DIFFERENCE": ("compare_two_group_distributions", "test_categorical_independence"),
    "NUMERIC_ASSOCIATION": ("assess_numeric_association", "fit_simple_regression"),
    "MODEL_RELATIONSHIP": ("fit_multiple_regression", "select_regression_columns", "analyze_two_factor_anova",
                           "fit_logistic_regression", "select_logistic_columns"),
    "MEAN_VS_TARGET": ("compare_mean_to_target",),
    "SPECIFICATION_PERFORMANCE": ("assess_normal_process_capability",),
    "EVENT_PROPORTION": ("test_one_proportion_counts", "test_one_proportion_dataset"),
    "THRESHOLD_EVENT": (),
    "TEMPORAL_STABILITY": ("assess_process_stability", "imr_chart", "xbar_r_chart", "p_chart", "c_chart"),
    "PRIORITY_RANKING": ("rank_category_contributions", "prioritize_inputs_cause_effect", "prioritize_failure_modes_fmea"),
    "ACTION_READINESS": (),
    "UNSPECIFIED": (),
}
ESTIMAND_PARTIAL_BY: dict[str, tuple[str, ...]] = {
    "DATA_QUALITY": ("detect_outliers",),
    "NUMERIC_DISTRIBUTION": ("plot_histogram", "plot_boxplot"),
    "CATEGORY_FREQUENCIES": ("plot_bar_chart",),
    "GROUP_MEAN_DIFFERENCE": ("describe_numeric_by_group",),
    "NUMERIC_ASSOCIATION": ("plot_scatter", "plot_correlation_heatmap"),
    "ACTION_READINESS": ("design_factorial_experiment",),
}
