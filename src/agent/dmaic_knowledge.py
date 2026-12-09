"""Approved DMAIC knowledge: English sections translated from the Italian originals (DMAIC_KNOWLEDGE_PLAN.md).

The sections are consulted with `consult_reference` (`dmaic_ids`). They are methodological text: they authorise no
calculation. `SECTION_TOOLS` lists the registered tools that serve a section, `SECTION_NOT_AVAILABLE` the methods the
section describes that this application cannot run, `SECTION_NOTES` how the application computes where it differs
from the material.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge" / "dmaic"
FILES = (("00_overview.md", "overview"), ("01_define.md", "define"), ("02_measure.md", "measure"),
         ("03_analyze.md", "analyze"), ("03a_inference.md", "inference"), ("03b_regression.md", "regression"),
         ("04_improve.md", "improve"), ("05_control.md", "control"))
MAX_SECTION_CHARS = 7000
SECTION_TITLE = re.compile(r"^##\s+(\d+)\.\s+(.*)$")


@dataclass(frozen=True)
class DmaicSection:
    id: str
    phase: str
    title: str
    text: str


def _split(section_id: str, body: str) -> list[tuple[str, str, str]]:
    """(id, title suffix, text) of a section; over the limit it splits at the `### ` boundary nearest to the middle."""
    if len(body) <= MAX_SECTION_CHARS:
        return [(section_id, "", body)]
    offsets = [match.start() for match in re.finditer(r"^### ", body, re.MULTILINE)]
    if not offsets:
        raise ValueError(f"{section_id}: over {MAX_SECTION_CHARS} characters and no subsection boundary")
    cut = min(offsets, key=lambda offset: abs(offset - len(body) / 2))
    parts = [(f"{section_id}a", " (part 1 of 2)", body[:cut].rstrip("\n") + "\n"),
             (f"{section_id}b", " (part 2 of 2)", body[cut:])]
    if any(len(text) > MAX_SECTION_CHARS for _, _, text in parts):
        raise ValueError(f"{section_id}: a part is still over {MAX_SECTION_CHARS} characters")
    return parts


def _file_sections(text: str, phase: str) -> list[DmaicSection]:
    sections: list[DmaicSection] = []
    current: tuple[str, str] | None = None
    lines: list[str] = []

    def close() -> None:
        if current is None:
            return
        body = "\n".join(lines).strip("\n") + "\n"
        for section_id, suffix, part in _split(current[0], body):
            sections.append(DmaicSection(section_id, phase, current[1] + suffix, part))

    for line in text.splitlines():
        if line.startswith("## "):
            close()
            match = SECTION_TITLE.match(line)
            current = (f"{phase}_{int(match.group(1)):02d}", match.group(2).strip()) if match else None
            lines = [line]
        elif current is not None or not line.startswith("# "):
            lines.append(line)
    close()
    return sections


@lru_cache(maxsize=None)
def _load(directory: Path) -> dict[str, DmaicSection]:
    sections: dict[str, DmaicSection] = {}
    for name, phase in FILES:
        for section in _file_sections((directory / name).read_text(encoding="utf-8"), phase):
            sections[section.id] = section
    return sections


def load_sections(directory: Path = KNOWLEDGE_DIR) -> dict[str, DmaicSection]:
    """All sections in the order of the files and of the text, keyed by id (read once per directory)."""
    return _load(directory)


def dmaic_index() -> str:
    """One line «id: title» per section, the compact index sent in the reference index."""
    return "\n".join(f"{section.id}: {section.title}" for section in load_sections().values())


# Registered tools that serve each section (ids of the registry) and methods the section describes that this
# application cannot run (short English names, never ids).
SECTION_TOOLS: dict[str, tuple[str, ...]] = {
    'overview_01': (),
    'overview_02': ('histogram_chart', 'line_chart', 'imr_chart',),
    'overview_03': (),
    'overview_04': (),
    'overview_05': (),
    'overview_06': (),
    'overview_07': (),
    'overview_08': ('normal_capability',),
    'overview_09': (),
    'define_01': (),
    'define_02': (),
    'define_03': ('categorical_summary', 'grouped_numeric_summary', 'pareto_analysis',),
    'define_04': (),
    'define_05': (),
    'define_06': (),
    'define_07': ('numeric_summary', 'line_chart', 'imr_chart', 'normal_capability',),
    'define_08': (),
    'define_09': (),
    'define_10': (),
    'define_11': (),
    'define_12': (),
    'measure_01': (),
    'measure_02': ('histogram_chart', 'line_chart', 'numeric_summary',),
    'measure_03': ('data_quality_profile', 'categorical_summary',),
    'measure_04': (),
    'measure_05': ('line_chart', 'histogram_chart', 'boxplot_chart',),
    'measure_06': ('numeric_summary', 'grouped_numeric_summary', 'boxplot_chart', 'iqr_outliers',),
    'measure_07': ('normality_shapiro', 'normality_anderson', 'histogram_chart',),
    'measure_08': (),
    'measure_09': (),
    'measure_10a': ('normal_capability', 'normality_shapiro', 'imr_chart', 'xbar_r_chart',),
    'measure_10b': ('normal_capability', 'normality_shapiro', 'imr_chart', 'xbar_r_chart',),
    'measure_11': ('normal_capability', 'one_proportion_test_counts',),
    'measure_12': (),
    'measure_13': ('line_chart', 'imr_chart',),
    'measure_14': (),
    'measure_15': (),
    'analyze_01': (),
    'analyze_02': ('grouped_numeric_summary', 'boxplot_chart', 'one_way_anova', 'two_sample_ttest', 'scatter_chart', 'correlation_matrix',),
    'analyze_03': ('grouped_numeric_summary', 'boxplot_chart', 'two_way_anova', 'line_chart',),
    'analyze_04': (),
    'analyze_05': ('fmea_rpn', 'cause_effect_matrix',),
    'analyze_06': ('pareto_analysis', 'bar_chart',),
    'analyze_07': (),
    'analyze_08': ('two_sample_ttest', 'one_way_anova', 'two_proportion_test_dataset', 'simple_linear_regression', 'multiple_linear_regression',),
    'analyze_09': (),
    'analyze_10': (),
    'inference_01': (),
    'inference_02': ('numeric_summary',),
    'inference_03': ('one_sample_ttest',),
    'inference_04': ('one_sample_ttest',),
    'inference_05': ('two_sample_ttest', 'paired_ttest', 'mann_whitney_test', 'wilcoxon_test',),
    'inference_06': (),
    'inference_07': ('one_proportion_test_counts', 'one_proportion_test_dataset', 'two_proportion_test_counts', 'two_proportion_test_dataset',),
    'inference_08': (),
    'inference_09': (),
    'inference_10': ('normality_shapiro', 'normality_anderson', 'two_sample_ttest',),
    'inference_11': ('one_sample_ttest', 'two_sample_ttest', 'paired_ttest', 'mann_whitney_test', 'wilcoxon_test', 'one_way_anova', 'one_proportion_test_dataset', 'two_proportion_test_dataset',),
    'inference_12': ('one_way_anova', 'two_way_anova', 'doe_linear_model',),
    'inference_13': (),
    'regression_01': (),
    'regression_02': ('scatter_chart',),
    'regression_03': ('correlation_matrix', 'correlation_heatmap', 'scatter_chart',),
    'regression_04': ('simple_linear_regression',),
    'regression_05': ('simple_linear_regression', 'multiple_linear_regression',),
    'regression_06': ('simple_linear_regression', 'multiple_linear_regression',),
    'regression_07': ('simple_linear_regression',),
    'regression_08': ('multiple_linear_regression', 'doe_linear_model',),
    'regression_09': (),
    'regression_10': (),
    'regression_11': (),
    'improve_01': (),
    'improve_02': (),
    'improve_03': (),
    'improve_04': (),
    'improve_05': ('doe_full_factorial_2level_design',),
    'improve_06': ('doe_full_factorial_2level_design', 'doe_main_effects', 'doe_two_factor_interactions', 'doe_linear_model',),
    'improve_07': ('doe_main_effects', 'doe_two_factor_interactions', 'doe_linear_model', 'doe_response_optimization',),
    'improve_08': ('doe_linear_model', 'doe_two_factor_interactions',),
    'improve_09': ('doe_linear_model', 'doe_main_effects', 'doe_two_factor_interactions', 'doe_response_optimization',),
    'improve_10': (),
    'improve_11': ('two_sample_ttest', 'mann_whitney_test', 'two_proportion_test_dataset', 'imr_chart', 'normal_capability',),
    'improve_12': (),
    'improve_13': (),
    'improve_14': ('normal_capability', 'imr_chart', 'two_sample_ttest',),
    'improve_15': (),
    'control_01': (),
    'control_02': (),
    'control_03': (),
    'control_04': ('imr_chart', 'xbar_r_chart', 'normal_capability',),
    'control_05': ('imr_chart', 'xbar_r_chart',),
    'control_06': ('imr_chart', 'xbar_r_chart',),
    'control_07': ('imr_chart', 'xbar_r_chart',),
    'control_08': (),
    'control_09': ('p_chart', 'c_chart',),
    'control_10': ('normal_capability', 'imr_chart', 'two_sample_ttest',),
    'control_11': (),
    'control_12': (),
    'control_13': (),
}


SECTION_NOT_AVAILABLE: dict[str, tuple[str, ...]] = {
    'overview_01': (),
    'overview_02': (),
    'overview_03': ('Value Stream Map',),
    'overview_04': (),
    'overview_05': (),
    'overview_06': (),
    'overview_07': (),
    'overview_08': (),
    'overview_09': (),
    'define_01': (),
    'define_02': ('project selection matrix',),
    'define_03': (),
    'define_04': (),
    'define_05': (),
    'define_06': ('Kano analysis',),
    'define_07': (),
    'define_08': (),
    'define_09': (),
    'define_10': ('Value Stream Map',),
    'define_11': (),
    'define_12': (),
    'measure_01': (),
    'measure_02': (),
    'measure_03': (),
    'measure_04': ('sample size calculation',),
    'measure_05': ('run tests',),
    'measure_06': ('coefficient of variation',),
    'measure_07': ('binomial and Poisson probabilities',),
    'measure_08': ('Gage R&R / MSA study',),
    'measure_09': ('Gage R&R / MSA study',),
    'measure_10a': ('within (short-term) capability indices', 'capability for non-normal data',),
    'measure_10b': ('within (short-term) capability indices', 'capability for non-normal data',),
    'measure_11': ('Rolled Throughput Yield', 'DPMO from counted defects and opportunities',),
    'measure_12': ('Value Stream Map', 'flow metrics (takt time', 'lead time', 'process cycle efficiency)',),
    'measure_13': (),
    'measure_14': (),
    'measure_15': (),
    'analyze_01': (),
    'analyze_02': (),
    'analyze_03': ('Multi-Vari chart',),
    'analyze_04': (),
    'analyze_05': ('probability–impact matrix',),
    'analyze_06': (),
    'analyze_07': (),
    'analyze_08': (),
    'analyze_09': (),
    'analyze_10': (),
    'inference_01': (),
    'inference_02': (),
    'inference_03': (),
    'inference_04': ('Z test for a mean with known σ',),
    'inference_05': ('Z test for two means with known σ',),
    'inference_06': ('confidence interval for a variance', 'F-test on variances',),
    'inference_07': (),
    'inference_08': (),
    'inference_09': ('power and sample size calculation',),
    'inference_10': ('F-test on variances', 'Levene test',),
    'inference_11': (),
    'inference_12': (),
    'inference_13': (),
    'regression_01': (),
    'regression_02': (),
    'regression_03': (),
    'regression_04': (),
    'regression_05': (),
    'regression_06': (),
    'regression_07': (),
    'regression_08': ('regression with interaction terms on observational data',),
    'regression_09': (),
    'regression_10': ('prediction intervals',),
    'regression_11': (),
    'improve_01': (),
    'improve_02': (),
    'improve_03': (),
    'improve_04': ('Pugh matrix and weighted evaluation',),
    'improve_05': (),
    'improve_06': ('fractional factorial design',),
    'improve_07': (),
    'improve_08': (),
    'improve_09': (),
    'improve_10': ('centre points and curvature test', 'response surface methodology',),
    'improve_11': (),
    'improve_12': (),
    'improve_13': (),
    'improve_14': (),
    'improve_15': (),
    'control_01': (),
    'control_02': (),
    'control_03': (),
    'control_04': (),
    'control_05': (),
    'control_06': ('I-MR-R chart',),
    'control_07': ('Nelson tests other than the rules implemented here',),
    'control_08': (),
    'control_09': ('u chart', 'np chart',),
    'control_10': (),
    'control_11': (),
    'control_12': (),
    'control_13': (),
}


# How the application computes where it differs from the material; they prevail over the section. Each note lists the
# sections it belongs to.
_NOTES = (
    ("This application computes the capability with one overall standard deviation: Cp equals Pp and Cpk equals Ppk; "
     "within (short-term) indices are not computed here.",
     ("measure_10a", "measure_10b", "control_04", "overview_08")),
    ("The sigma level reported here includes the conventional 1.5 shift and is derived from the DPMO estimated with the "
     "normal model.", ("overview_08", "measure_11")),
    ("The DPMO reported here is estimated from the normal model and the specification limits, not counted from defects "
     "and opportunities.", ("measure_11", "overview_08")),
    ("Here a signal is a point beyond the control limits or 8 consecutive points on the same side of the centre line "
     "(the material mentions 9); for the range charts and the P chart only the limits apply; the other Nelson tests are "
     "not applied, and the chart readings describe patterns without calling them signals.",
     ("control_07", "control_06", "control_08")),
    ("The two-sample t-test here uses Welch by default; the pooled version runs only when equal variances are "
     "requested explicitly. The Levene check between the two groups is only a diagnostic.",
     ("inference_05", "inference_10", "inference_11")),
    ("The chart of the subgroup means here is Xbar-R for subgroups of the same size from 2 to 10 and Xbar-S, with the "
     "limits of each subgroup, when the sizes differ or are larger than 10; the subgroups are confirmed as rational "
     "by the user. There is no I-MR-R, u or np chart.", ("control_05", "control_06")),
    ("The P chart here has control limits computed point by point with the size of each sample and kept between 0 and "
     "1, and only the rule of points beyond the limits; the C chart assumes a constant area of opportunity, which the "
     "user confirms.", ("control_09",)),
    ("Multiple regression here has no interaction terms; interactions are estimated only in the DOE model on two-level "
     "factors. Categorical predictors enter as indicator variables and a VIF table is reported.", ("regression_08",)),
    ("The error of a regression model is reported here as RMSE and MAE, both computed with divisor n.",
     ("regression_05",)),
    ("Normality is screened with Shapiro-Wilk; the Anderson-Darling test is reported against critical values, without a "
     "p-value.", ("measure_07", "measure_10b", "inference_10")),
    ("The one-proportion Z test here uses the standard error of the target proportion and gives a Wilson confidence "
     "interval; the two-proportion test gives no interval for the difference.", ("inference_07",)),
    ("In the DOE analysis here an effect is the mean at the high level minus the mean at the low level, the coded "
     "coefficient is half the effect, and the optimisation indicates the best observed run, even when it is a single "
     "run.", ("improve_06",)),
    ("FMEA scales here run from 1 to 10 and RPN = severity × occurrence × detection; the classes Low (below 100), "
     "Medium (100-249) and High (250 or more) are conventions of this application.", ("analyze_05",)),
)
SECTION_NOTES: dict[str, tuple[str, ...]] = {
    section_id: tuple(text for text, ids in _NOTES if section_id in ids) for section_id in SECTION_TOOLS}
