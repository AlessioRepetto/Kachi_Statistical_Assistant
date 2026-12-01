from __future__ import annotations

from src.agent.checks_tables import cause_effect_table_checks, fmea_table_checks
from src.agent.contracts import Capability, DatasetContract, ParameterSpec, ResultContract
from src.agent.tools.structured_tools import cause_effect_matrix_tool, fmea_rpn_tool


def _table_ref(kind: str, label: str) -> ParameterSpec:
    return ParameterSpec("table_ref", "table_ref", required=False, table_kind=kind,
                         description=f"Reference to the structured {label} table (if there is only one, it is used).",
                         question=f"Which {label} table do you want to use?")


STRUCTURED_CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        id="cause_effect_matrix",
        name="Cause & Effect matrix",
        category="quality",
        purpose="Prioritize the process inputs against the CTQs with scores 0/1/3/9 and weights 1-10.",
        dataset_required=False,
        table_kind="cause_effect",
        supported_request_examples=("Calculate the ranking of my Cause & Effect matrix.",),
        unsupported_request_examples=("Invent the relationship scores.", "Fill in the matrix yourself."),
        limitations=(
            "It uses a structured table provided by the user (“Structured data” panel), not the analytical dataset.",
            "Only the scores 0, 1, 3, 9 are allowed and no cells may be missing (no cell is converted to zero); CTQ weights from 1 to 10, complete.",
            "Input identifiers unique and non-empty (at most 50 inputs and 10 CTQs).",
            "Scores and weights are user judgments: the assistant neither infers nor proposes them.",
        ),
        parameters=(_table_ref("cause_effect", "Cause & Effect"),),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("n_inputs", "n_ctqs", "max_possible_score", "top_input", "top_score"), ("weighted_scores",),
            table_columns={"weighted_scores": ("input_variable", "weighted_score", "max_possible_score",
                                               "score_percentage", "rank")}),
        table_checks=cause_effect_table_checks,
        executor=cause_effect_matrix_tool,
    ),
    Capability(
        id="fmea_rpn",
        name="FMEA with RPN ranking",
        category="quality",
        purpose="Prioritize the failure modes with RPN = severity × occurrence × detection.",
        dataset_required=False,
        table_kind="fmea",
        supported_request_examples=("Calculate the RPN of my FMEA and give me the ranking.",),
        unsupported_request_examples=("Assign severity, occurrence and detection yourself.", "Fill in the FMEA for me."),
        limitations=(
            "It uses a structured FMEA table provided by the user (“Structured data” panel), not the analytical dataset.",
            "Complete integer ratings from 1 to 10 for severity, occurrence and detection and a described failure mode per row (at most 200 rows): an empty form is not an analysis.",
            "Implemented RPN thresholds: Low up to 99, Medium 100-249, High from 250; a very high severity may require action even with a low RPN.",
            "Descriptions, causes and actions belong to the user and stay in the local artifact; it is a simplified FMEA, not a validated company procedure.",
        ),
        parameters=(_table_ref("fmea", "FMEA"),),
        dataset_contract=DatasetContract(),
        result_contract=ResultContract(
            ("n_failure_modes", "max_rpn", "high_count", "medium_count", "low_count", "high_severity_count"),
            ("fmea_ranking",),
            table_columns={"fmea_ranking": ("rank", "failure_mode", "severity", "occurrence", "detection", "rpn",
                                            "criticality_class")}),
        table_checks=fmea_table_checks,
        executor=fmea_rpn_tool,
    ),
)
