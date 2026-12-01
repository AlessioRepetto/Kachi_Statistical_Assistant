from __future__ import annotations

from src.agent.capabilities.common import RESIDUAL_FIGURE_COLUMNS, RESIDUAL_FIGURE_METRICS, RESIDUAL_FIGURE_TABLES
from src.agent.checks_doe import design_checks, doe_dataset_checks, optimization_checks
from src.agent.contracts import Capability, DatasetContract, ParameterSpec, ResultContract
from src.agent.tools.doe_tools import (
    doe_full_factorial_2level_design_tool,
    doe_linear_model_tool,
    doe_main_effects_tool,
    doe_response_optimization_tool,
    doe_two_factor_interactions_tool,
)


EFFECT_COLUMNS = ("rank", "factor", "low_level", "high_level", "mean_low", "mean_high", "effect", "absolute_effect")
DOE_ANALYSIS_LIMITATIONS = (
    "It requires an experiment already carried out with a response measured by the user: the assistant does not simulate responses.",
    "Factors with exactly two levels (also in the complete rows), at most 8; service columns (run_order, standard_order, replicate, *_coded), conflicting names and perfectly confounded factors are rejected, never removed silently.",
    "The low/high assignment of the levels is declared in the result with its basis (-1/+1 coding, recognized labels or alphabetical order) and must be verified by the user.",
    "With few replicates the results are screening, not definitive inference.",
)


def _response() -> ParameterSpec:
    return ParameterSpec("response_col", "numeric_column", min_valid=3, description="Measured numeric response.",
                         question="Which numeric column contains the measured response?")


def _factors(min_items: int) -> ParameterSpec:
    return ParameterSpec("factor_cols", "column_list", min_items=min_items, max_items=8,
                         description="Columns of the two-level factors, indicated by the user (at most 8).",
                         question="Which columns are the experimental factors?")


INCLUDE_INTERACTIONS = ParameterSpec("include_interactions", "boolean", required=False, default=True,
                                     description="True includes the two-factor interactions in the model (default).",
                                     question="Do you want to include the two-factor interactions?")


DESIGN_CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        id="doe_full_factorial_2level_design",
        name="Two-level full factorial DOE plan",
        category="doe",
        purpose="Generate the run plan of a two-level full factorial experiment.",
        dataset_required=False,
        supported_request_examples=("Generate a DOE plan with temperature 150/180 and pressure 2/4, 2 replicates.",),
        unsupported_request_examples=("Analyze this experiment.", "Simulate the responses of the plan."),
        limitations=(
            "It reads no dataset: factors and levels are provided by the user (2-8 factors with a unique name and two different levels).",
            "The plan contains experimental settings, not measurements: no response is simulated and the plan does not replace the dataset.",
            "Replicates from 1 to 10 (default 2), randomization (default yes) and seed 0-999999 (default 42), like the DOE page; at most 2560 runs.",
            "The complete plan is a downloadable artifact (CSV/Excel); the result shows only a preview.",
        ),
        parameters=(ParameterSpec("factors", "factor_list", min_items=2, max_items=8,
                                  description="From 2 to 8 factors, each {name, low, high} with different levels.",
                                  question="Which factors do you want to include (name and two low/high levels)?"),
                    ParameterSpec("replicates", "integer", required=False, default=2, minimum=1, maximum=10,
                                  description="Number of whole replicates (1-10, default 2).",
                                  question="How many replicates do you want (1-10)?"),
                    ParameterSpec("randomize", "boolean", required=False, default=True,
                                  description="True randomizes the run order (default).",
                                  question="Do you want to randomize the run order?"),
                    ParameterSpec("seed", "integer", required=False, default=42, minimum=0, maximum=999999,
                                  description="Randomization seed (0-999999, default 42).",
                                  question="Which randomization seed do you want to use (0-999999)?")),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("n_factors", "n_runs", "n_unique_treatment_combinations", "n_replicates", "randomized", "seed"),
            ("factors", "plan_preview"), ranges={"n_runs": (1, 2560)}, nullable_metrics=("seed",)),
        parameter_checks=design_checks,
        executor=doe_full_factorial_2level_design_tool,
    ),
    Capability(
        id="doe_main_effects",
        name="DOE: main effects",
        category="doe",
        purpose="Estimate the main effects (high mean − low mean) of two-level factors in an experiment already carried out.",
        dataset_required=True,
        supported_request_examples=("Calculate the main effects of temperature and pressure on yield.",),
        unsupported_request_examples=("Generate the run plan.", "Simulate the response."),
        limitations=DOE_ANALYSIS_LIMITATIONS,
        parameters=(_response(), _factors(1)),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(
            ("n_observations", "n_factors", "top_factor", "top_effect"), ("main_effects", "level_mapping"),
            table_columns={"main_effects": EFFECT_COLUMNS, "level_mapping": ("factor", "low_level", "high_level", "basis")}),
        dataset_checks=None,
        parameter_checks=doe_dataset_checks(1),
        executor=doe_main_effects_tool,
    ),
    Capability(
        id="doe_two_factor_interactions",
        name="DOE: two-factor interactions",
        category="doe",
        purpose="Estimate the two-factor interactions and the combined ranking of the effects in an experiment already carried out.",
        dataset_required=True,
        supported_request_examples=("Estimate the interactions between the factors of my DOE.",),
        unsupported_request_examples=("Three-factor interactions.",),
        limitations=DOE_ANALYSIS_LIMITATIONS,
        parameters=(_response(), _factors(2)),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(
            ("n_observations", "n_factors", "n_interactions", "top_interaction", "top_interaction_effect"),
            ("interactions", "combined_effects", "level_mapping"),
            table_columns={"interactions": ("rank", "interaction", "factor_a", "factor_b", "effect", "absolute_effect"),
                           "combined_effects": ("rank", "term", "effect", "absolute_effect", "type")}),
        parameter_checks=doe_dataset_checks(2),
        executor=doe_two_factor_interactions_tool,
    ),
    Capability(
        id="doe_linear_model",
        name="DOE: linear model",
        category="doe",
        purpose="Fit an OLS model on the coded factors (with or without interactions) and report the diagnostics.",
        dataset_required=True,
        supported_request_examples=("Fit a linear model to my DOE with the interactions.",),
        unsupported_request_examples=("Choose the 99% confidence interval.", "Quadratic model."),
        limitations=(
            *DOE_ANALYSIS_LIMITATIONS,
            "The confidence intervals are fixed at 95% in the implementation: an alpha is not accepted.",
            "A saturated model (no residual degrees of freedom) shows descriptive effects; p-values, standard errors and intervals are null with an explicit reason.",
            "Designs with aliasing (incomplete rank) are rejected.",
        ),
        parameters=(_response(), _factors(1), INCLUDE_INTERACTIONS),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(
            ("n_observations", "n_parameters", "residual_df", "r_squared", "adjusted_r_squared", "rmse",
             "saturated_or_no_error_df", "inference_available", "include_interactions", "confidence_level",
             *RESIDUAL_FIGURE_METRICS),
            ("coefficients", "predictions"), RESIDUAL_FIGURE_TABLES, ranges={"r_squared": (0, 1)},
            table_columns={"coefficients": ("term", "technical_term", "coefficient", "effect_equivalent", "std_error",
                                            "t_value", "p_value", "ci_low", "ci_high"),
                           "predictions": ("observed", "predicted", "residual"), **RESIDUAL_FIGURE_COLUMNS},
            nullable_metrics=("r_squared", "adjusted_r_squared", *RESIDUAL_FIGURE_METRICS),
            p_value_columns={"coefficients": ("p_value",)},
            nullable_p_columns=True),
        parameter_checks=doe_dataset_checks(1),
        executor=doe_linear_model_tool,
    ),
    Capability(
        id="doe_response_optimization",
        name="DOE: simple optimization",
        category="doe",
        purpose="Indicate the best combinations observed and predicted by the model for an explicit objective.",
        dataset_required=True,
        supported_request_examples=("Which combination maximizes the yield in my DOE?",),
        unsupported_request_examples=("Confirm the optimum experimentally.", "Optimize outside the levels of the plan."),
        limitations=(
            *DOE_ANALYSIS_LIMITATIONS,
            "The objective (maximize, minimize or target) is chosen by the user; the target is finite and only for the target objective.",
            "The grid is limited to the levels of the design (2^k combinations); the implementation refits the model internally.",
            "The predicted combinations are model estimates, not an optimum confirmed experimentally; no response is simulated.",
        ),
        parameters=(_response(), _factors(1),
                    ParameterSpec("objective", "choice", choices=("maximize", "minimize", "target"),
                                  description="Objective: maximize, minimize or target.",
                                  question="Do you want to maximize, minimize or reach a target value of the response?"),
                    ParameterSpec("target", "number", required=False, nullable=True,
                                  description="Finite target value (only with the target objective).",
                                  question="What is the target value of the response?"),
                    INCLUDE_INTERACTIONS),
        dataset_contract=DatasetContract(min_rows=3),
        result_contract=ResultContract(
            ("objective", "best_observed_response", "best_predicted_response", "n_candidates", "include_interactions"),
            ("best_observed", "best_predicted"), nullable_metrics=("target",),
            table_columns={"best_predicted": ("predicted_response",)}),
        parameter_checks=optimization_checks,
        executor=doe_response_optimization_tool,
    ),
)
