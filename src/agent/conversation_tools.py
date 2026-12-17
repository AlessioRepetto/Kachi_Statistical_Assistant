"""Native tool descriptions and the finite controller of the conversational prototype."""
from __future__ import annotations

import json
import re
from typing import Any
from uuid import uuid4

from src.agent import summary_table
from src.agent.analysis_knowledge import CONCEPT_REGISTRY, OPERATION_REGISTRY
from src.agent.application_guide import AVAILABILITY_SECTION, GUIDE_TOPICS, load_guide_sections
from src.agent.capability_registry import CAPABILITIES, get_capability
from src.agent.capability_returns import returns_of
from src.agent.column_fit import TYPED_ANALYSES, eligible_typed_analyses, exact_fits, typed_fits
from src.agent.dmaic_knowledge import (
    SECTION_NOT_AVAILABLE, SECTION_NOTES, SECTION_TOOLS, load_sections)
from src.agent.match_vocabulary import MATCH_TEXT
from src.agent.hypothesis_direction import alternative_description
from src.agent.nodes.assess_suitability import assess_suitability_node
from src.agent.nodes.execute_tool import execute_next_step_node, validate_step_result_node
from src.agent.nodes.prepare_execution import prepare_execution_plan_node
from src.agent.nodes.resolve_dataset import resolve_dataset_node
from src.agent.nodes.validate_dataset import validate_dataset_for_plan_node
from src.agent.planning import CAPABILITY_OPERATION, PROJECTION_OPERATIONS
from src.agent.schemas import (
    IssueCode, PlanStep, PlanSupport, ResolvedPlan, StepResolution, WorkflowStatus, _bounded_arguments, issue_status,
)
from src.agent.state import failure, merge_information, merge_issues, trace_step
from src.agent.validation import dataset_fingerprint
from src.agent.word_edges import named


MAX_STEPS = 5
MAX_VISIBLE = 10
# characters of one user-guide section a consultation shows: it follows the longest section, which grows with what the
# application does (8,000 until the readings of the selection were added to the guide of the assessment; 8,100 until
# the internal dialogue of the assessment was hidden, 17 December 2026)
GUIDE_SECTION_CHARS = 9000
CONSULT = "consult_reference"
# The language the user writes in, declared by the model in every analysis call (user decisions 2.24 and 2.10 of
# LANGUAGE_INDEPENDENCE_PLAN.md, 2026-10-27): never a calculation parameter, removed by Python before validation.
USER_LANGUAGE = "_user_language"
USER_LANGUAGE_SCHEMA = {"type": "string", "description": (
    "BCP 47 tag of the user's language as the response language policy says (column names, data values and quotes "
    "do not count), with script or region when it matters (e.g. fr, pt-BR, zh-Hant, fil).")}
LANGUAGE_TAG = re.compile(r"[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*")


def declared_language(calls: list[dict]) -> tuple[list[dict], str | None]:
    """The calls without the declared language and the first well-formed tag among them (None if there is none)."""
    tag, kept = None, []
    for call in calls:
        args = call.get("args")
        if isinstance(args, dict) and USER_LANGUAGE in args:
            value = args[USER_LANGUAGE]
            if tag is None and isinstance(value, str) and LANGUAGE_TAG.fullmatch(value.strip()):
                tag = value.strip()
            call = {**call, "args": {key: item for key, item in args.items() if key != USER_LANGUAGE}}
        kept.append(call)
    return kept, tag

# Advice can describe a project; only registered calls can perform its calculations.
DMAIC = """DMAIC (Define, Measure, Analyze, Improve, Control) is the Lean Six Sigma cycle for improving an existing
process when the problem is real and its cause or solution is not yet known. Define states the problem, the customer
and how success is measured; Measure establishes today's performance and whether the data can be trusted; Analyze
verifies which factors explain the problem; Improve tests a change and verifies it; Control keeps the result.
A known and feasible solution is a quick win; a new process or product to design follows DMADV/DFSS.
Only registered tools compute: the other work of a phase is done by the team, and you can help with words and drafts."""

DMAIC_NOTE = ("The dmaic sections are the approved DMAIC knowledge of this application: use them as the methodological "
              "source, above your general knowledge. «Explicit source» marks what the sources teach directly, "
              "«Methodological synthesis» a link reconstructed from several sources, «To be verified» a limit or "
              "conflict of the sources: state it when it matters. The numbers in their examples belong to those "
              "examples, never to the user's data. tools_here are the registered tools that serve the section: those "
              "listed in capabilities can be called in this turn. not_available_here are methods the section describes "
              "that this application cannot run: say so, explain them if useful, do not replace them with a similar "
              "tool. application_notes say how this application computes and prevail over the section.")


def parameter_schema(spec) -> dict[str, Any]:
    """Translate the registry's declared parameter contract, without inventing model defaults."""
    kind = spec.kind
    if kind in {"column", "numeric_column", "table_ref"}:
        schema = {"type": "string", "maxLength": 200}
    elif kind == "text":  # the contract's own limit, so the model never cuts a text the application would accept
        schema = {"type": "string", "maxLength": int(spec.maximum or 200)}
    elif kind == "column_list":
        schema = {"type": "array", "items": {"type": "string"}, "maxItems": spec.max_items or 12}
    elif kind == "factor_list":
        scalar = {"type": ["string", "number"]}
        schema = {"type": "array", "maxItems": spec.max_items or 8, "items": {
            "type": "object", "properties": {"name": {"type": "string"}, "low": scalar, "high": scalar},
            "required": ["name", "low", "high"], "additionalProperties": False}}
    elif kind == "choice":
        schema = {"enum": list(spec.choices)}
    elif kind == "choice_list":
        schema = {"type": "array", "items": {"enum": list(spec.choices)}, "maxItems": spec.max_items or len(spec.choices)}
    elif kind == "scalar":  # a value of a column: true/false for a true/false column, as the validation matches it
        schema = {"type": ["string", "number", "boolean"]}
    else:
        schema = {"type": {"integer": "integer", "boolean": "boolean"}.get(kind, "number")}
    if kind in {"number", "probability", "integer"}:
        if spec.minimum is not None:
            schema["exclusiveMinimum" if spec.exclusive_minimum else "minimum"] = spec.minimum
        if spec.maximum is not None:
            schema["maximum"] = spec.maximum
    if kind in {"column_list", "factor_list"} and spec.min_items:
        schema["minItems"] = spec.min_items
    if spec.nullable:
        schema = {"anyOf": [schema, {"type": "null"}]}
    schema["description"] = ("Required to run. " if spec.required else "Optional. ") + (
        spec.description or spec.question or spec.name)
    return schema


def capability_tool(capability, *, summary: bool = True, execute: str | None = None) -> dict[str, Any]:
    """Describe one registered calculation with explicit propose/execute intent.

    Arguments remain untrusted and pass every registry gate before execution.
    A proposal performs no calculation. Dataset/table objects are supplied locally,
    never by the model. The return contains only validated results or precise issues.
    `summary` False leaves out the summary table parameter (the control charts of the Statistical Assessment).
    `execute`: the description of `_execute` where it means something else (the conducted Statistical Assessment, where
    every call is a request to run it); None keeps the description of the conversation.
    """
    properties = {spec.name: parameter_schema(spec) for spec in capability.parameters}
    if "alternative" in properties and (meaning := alternative_description(capability.id)):
        properties["alternative"]["description"] = "Optional. " + meaning
    if CAPABILITY_OPERATION[capability.id] in PROJECTION_OPERATIONS:
        properties["columns"] = {"type": "array", "items": {"type": "string"}, "maxItems": 12,
                                 "description": "Only explicitly chosen columns; omit for the whole dataset."}
    if summary and capability.id in summary_table.TOOLS:
        properties[summary_table.FIELD] = json.loads(json.dumps(summary_table.SCHEMA))
    properties["_execute"] = {"type": "boolean", "description": execute or
                             "true only for a calculation requested by the user; false to propose a plan without running it."}
    properties[USER_LANGUAGE] = dict(USER_LANGUAGE_SCHEMA)
    note = USAGE_NOTES.get(capability.id)
    return {"type": "function", "function": {"name": capability.id,
            "description": (capability.purpose + (" " + note if note else "") + " Input: " + capability.input_kind
                            + ". Limitations: " + "; ".join(capability.limitations))[:1800],
            "parameters": {"type": "object", "properties": properties, "additionalProperties": False,
                           "required": ["_execute", USER_LANGUAGE]}}}


UNKNOWN_ID = re.compile(r"[\w.-]{1,60}")
# A wrong guess of an identifier is not a missing calculation: the need may be met by a registered tool under another
# name (a cross table, a share per group); only when none produces it is the calculation unavailable.
NOT_REGISTERED_NOTE = ("These identifiers do not exist in the registry, in the guide or in the approved knowledge. "
                       "Before saying that the calculation cannot be done, check whether a tool you can call, or one in "
                       "references.capabilities with its purpose, produces exactly what the user asks for, also under "
                       "another name (a cross table, a share per group, a comparison of two of the levels): if you can "
                       "call it, call or propose it; if it is only in references.capabilities, tell the user that this "
                       "tool computes it here. If no registered tool produces it, say that it is not available here, "
                       "explain the method if useful and do not replace it with a different analysis.")
# The consulted tools are bound to the next decision of the same turn; without this note the model sometimes said they
# were not available or asked to confirm defaults instead of calling them. With only «call it now» it also ran a similar
# tool in place of a calculation it does not do; the list in returns lets it tell (decision 2.26).
CALLABLE_NOTE = ("The tools in capabilities can now be called in this turn, like the others. Each one lists in returns "
                 "the values and tables it produces: a value not listed there is not computed by that tool. If one of "
                 "them performs the calculation the user asked for, call it now: optional parameters take their "
                 "defaults, do not ask to confirm them, and never say it is not available. If none of them computes "
                 "what the user asked for, say that it is not available here and do not run another analysis in its "
                 "place. The guide sections describe the manual pages of the application: in this chat the "
                 "calculations run only through the tools.")

CONSULT_TOOL = {"type": "function", "function": {"name": CONSULT,
    "description": ("Consults the approved guide, a method or the signatures of "
                    "registered tools. Read-only, one consultation per turn."),
    "parameters": {"type": "object", "properties": {
        "capability_ids": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_VISIBLE},
        "topic_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "operation_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
        "additionalProperties": False}}}


def consult_reference(arguments: dict[str, Any]) -> tuple[dict, list[str]]:
    """Read approved local guide, DMAIC and method sections and expose requested registered tools.

    Accepts at most ten capability ids and three guide, method and DMAIC section ids each. Excessive lists
    or extra arguments are rejected. Unknown ids are never exposed: they are listed
    as not registered, so the model can say the method is not available here
    instead of the whole turn failing. Each exposed tool carries the list of the
    values and tables it produces (`returns`), and a fixed note says that they can
    be called in this turn when they compute what the user asked for, and that a
    value not listed is not computed. The tools that serve the consulted DMAIC sections
    are exposed after the explicit ones, within the limit of ten. No filesystem path
    or dataset is accepted. Returns bounded reference text and the exact visible capability ids.
    """
    keys = ("capability_ids", "topic_ids", "operation_ids", "dmaic_ids")
    if not isinstance(arguments, dict) or set(arguments) - set(keys):
        raise ValueError("Invalid consultation.")
    ids, topics, operations, phases = (arguments.get(name, []) for name in keys)
    for values, maximum in ((ids, MAX_VISIBLE), (topics, 3), (operations, 3), (phases, 3)):
        if not isinstance(values, list) or len(values) > maximum or any(type(item) is not str for item in values):
            raise ValueError("Invalid consultation.")
    sections = load_guide_sections() if topics else {}
    dmaic = load_sections() if phases else {}
    unknown = {"capability_ids": [item for item in ids if get_capability(item) is None],
               "topic_ids": [item for item in topics if item not in sections],
               "operation_ids": [item for item in operations if item not in OPERATION_REGISTRY],
               "dmaic_ids": [item for item in phases if item not in dmaic]}
    ids = [item for item in ids if item not in unknown["capability_ids"]]
    topics = [item for item in topics if item not in unknown["topic_ids"]]
    operations = [item for item in operations if item not in unknown["operation_ids"]]
    phases = list(dict.fromkeys(item for item in phases if item not in unknown["dmaic_ids"]))
    exposed = list(dict.fromkeys([*ids, *(tool for item in phases for tool in SECTION_TOOLS[item])]))[:MAX_VISIBLE]
    reference = {"capabilities": [{**get_capability(item).prompt_summary(), "returns": returns_of(item)} for item in exposed],
                 "guide": {item: AVAILABILITY_SECTION.sub("", "\n" + sections[item])[:GUIDE_SECTION_CHARS] for item in topics},
                 "methods": [{"id": item, "meaning": OPERATION_REGISTRY[item].meaning,
                              "requirements": OPERATION_REGISTRY[item].requirements,
                              "limits": OPERATION_REGISTRY[item].limits} for item in operations],
                 "dmaic": {item: {"title": dmaic[item].title, "text": dmaic[item].text,
                                  "tools_here": list(SECTION_TOOLS[item]),
                                  "not_available_here": list(SECTION_NOT_AVAILABLE[item]),
                                  **({"application_notes": list(SECTION_NOTES[item])} if SECTION_NOTES[item] else {})}
                           for item in phases}}
    if exposed:
        reference["capabilities_note"] = CALLABLE_NOTE
    if phases:
        reference["dmaic_note"] = DMAIC_NOTE
    if any(unknown.values()):
        reference["not_registered"] = {
            key: [item[:60] if UNKNOWN_ID.fullmatch(item[:60]) else "<invalid identifier>" for item in values]
            for key, values in unknown.items() if values}
        reference["not_registered_note"] = NOT_REGISTERED_NOTE
    return reference, exposed


def reference_index() -> dict:
    return {"capabilities": [{"id": cap.id, "name": cap.name, "purpose": cap.purpose} for cap in CAPABILITIES],
            "guide": [{"id": topic.id, "title": topic.title} for topic in GUIDE_TOPICS],
            "methods": [{"id": op.id, "name": op.method_name} for op in OPERATION_REGISTRY.values()],
            "knowledge": [concept.text for concept in CONCEPT_REGISTRY.values() if concept.id != "dmaic"],
            "dmaic": DMAIC}


# Italian/English wording and notation absent from the registry texts; visibility only, never an authorisation.
# A variable compared across the groups of a factor («confronta X per reparto», «cambia da una macchina all'altra»):
# the group comparisons must be visible, not only the grouped summary. Visibility only: every call is validated as usual.
# Read in the user's message only: the assistant's own prose often mentions comparisons and must not push out the tools
# the user's reply needs.
GROUP_TESTS = frozenset({"one_way_anova", "two_sample_ttest"})
GROUP_COMPARISON = (r"(?:confront\w*|compar\w*|differisc\w*|(?<!che )(?<!qual è la )differenz\w*|cambia\w*|differs?|"
                    r"different)\b[^.?!]{0,60}"
                    r"\b(?:per|tra|fra|between|across|among|by)\b|da un\w* \w+ all['’]altr|from one \w+ to (?:another|the other)")
SYNONYMS = {
    "numeric_summary": (r"riepilogh?[oi]\b|\bsummary\b|numeri riassuntiv|riassunto numeric|\bstats?\b|"
                        r"descriptive stat|media e (?:la )?deviazione|mean and (?:the )?(?:sd|standard deviation)"),
    "grouped_numeric_summary": (r"(?:riepilogh?[oi]|statistiche|medie|differenze)\b[^.?!]{0,40}\bper\b|per gruppo|"
                                r"(?:summary|statistics|means|differences)\b[^.?!]{0,40}\bby\b|by group"),
    "histogram_chart": r"istogramm|histogram|distribuzion",
    "boxplot_chart": r"box ?plot|baffi",
    "scatter_chart": (r"scatter|dispersion|legame|(?:muov|vari|cresc|cal|andament)\w* insieme|"
                      r"(?:move|moving|vary|varying|go|going) together|\brelazione tra|\brelationship between"),
    "one_sample_ttest": r"\bh0\b|μ|\bmu0?\b|1[- ]sample|one[- ]sample|un campione",
    "two_sample_ttest": r"2[- ]sample|two[- ]sample|due campioni|welch",
    "one_way_anova": r"\banova\b|one[- ]way",
    "correlation_matrix": r"correlaz|correlation|spearman|pearson",
    "two_proportion_test_counts": r"difettos|pezzi|scart|proporzion",
    "one_proportion_test_counts": r"difettos|pezzi|scart|proporzion",
    # The kind of question, whatever the phenomenon: incidence, contribution, relative frequency, concentration,
    # priority or ranking of the categories of a factor.
    "pareto_analysis": (r"pareto|80[/-]20|vital few|pochi vitali|concentr|incid|contribu|priorit|classific|"
                        r"graduatori|ranking|maggior parte|gran parte|ripartizion|ripartisc|maggiormente|di più|"
                        r"(?:più|meno) (?:frequent|comun|ricorrent|numeros|costos|rilevant|important|pesant)|"
                        r"principali|ricorrent|(?:dove|quali|quale|chi)\b[^?.!]{0,50}\bpiù\b|most (?:of|common|"
                        r"frequent|costly|important|significant)|biggest|largest|accounts? for|accounting for|"
                        r"top (?:causes|contributors|categories|reasons)|where\b[^?.!]{0,50}\bmost\b"),
}
# When to use a tool, beyond the registry purpose; shown to the model in the tool description.
USAGE_NOTES = {
    "correlation_heatmap": (
        "When to use it: three or more numeric variables, to see at a glance which pairs are associated. To "
        "see how only two variables move together use the scatter plot (scatter_chart): with two "
        "variables the heatmap shows a single coefficient and hides the shape of the relationship, groups and anomalous values."),
    "pareto_analysis": (
        "When to use it: it shows how the total of a phenomenon (events, defects, complaints, failures, delays, costs, "
        "lost time…) is distributed among the categories of a factor (cause, type, department, machine, supplier, "
        "customer, shift…): it sorts the categories from the most to the least incident, by number of rows or by the "
        "sum of count_col, with share and cumulative share, to set priorities (the few categories that explain most "
        "of the phenomenon, the 80/20 principle). Suited to questions about which/where/who affects, weighs or "
        "contributes the most, which are the most frequent, common or costly, where the phenomenon is concentrated. "
        "count_col must be an additive quantity (counts, pieces, costs, minutes), not a mean, a percentage or a "
        "ratio; the categories are mutually exclusive. To compare means or variability between groups use group "
        "summary, boxplot or ANOVA. It ranks, it does not explain: it does not identify the root cause."),
    "one_proportion_test_counts": (
        "When to use it: a single group of counts compared with a fixed reference value indicated "
        "by the user (target, specification, objective, historical value declared as standard). If the user compares "
        "two groups or two periods with their own counts (before/after a change, two suppliers, two lines, two "
        "shifts) use the two-proportion test: the proportion observed in one group is an estimate subject to "
        "variability, not a target, and must never be used as target_prop."),
    "two_proportion_test_counts": (
        "When to use it: two independent groups or two periods, each with their own counts (before/after a "
        "change, two suppliers, two lines, two shifts), to know whether the proportion differs or has decreased "
        "or increased. It requires no target: it takes into account the variability of both proportions."),
}
MAX_KEPT = 4

# Keep the original exact-fit limit for signatures with ordinary column roles. The categorical and binary
# signatures need a separate fit check. The reference index always lists the whole registry.
INITIAL_CAPABILITIES = tuple(cap for cap in CAPABILITIES if cap.id not in TYPED_ANALYSES)


def _match_score(text: str, cap, *, request: bool = False) -> int:
    words = set(re.findall(r"\w{3,}", text))
    described = set(re.findall(r"\w{3,}", MATCH_TEXT.get(cap.id) or (
        cap.id + " " + cap.name + " " + cap.purpose + " " + " ".join(cap.supported_request_examples)).casefold()))
    pattern = SYNONYMS.get(cap.id)
    comparisons = len(re.findall(GROUP_COMPARISON, text)) if request and cap.id in GROUP_TESTS else 0
    return len(words & described) + 2 * (len(re.findall(pattern, text)) if pattern else 0) + 2 * comparisons


def select_tools(request: str, previous: list[str] | None = None, *, kept: list[str] | tuple = (),
                 context: str = "", column_types: dict[str, str] | None = None, data: Any = None) -> list[str]:
    """Rank descriptions locally; the full catalog remains discoverable, never an intent classifier.

    Pending proposals and tools of current evidence come first. In chat, registered identifiers named explicitly
    come next. The fit checks for the named columns precede the ranking of the current message, with the recent
    conversation as a weaker signal for follow-ups.
    """
    request, context = request.casefold(), context.casefold()

    eligible = eligible_typed_analyses(data)
    candidates = [cap for cap in CAPABILITIES if cap.id not in TYPED_ANALYSES or cap.id in eligible]

    def rank(cap):
        score = 2 * _match_score(request, cap, request=True) + _match_score(context, cap)
        return -score, cap.id in TYPED_ANALYSES, cap.id

    ids = [item for item in previous or [] if get_capability(item)]
    ids += [item for item in dict.fromkeys(kept) if get_capability(item)][:MAX_KEPT]
    if data is not None:
        ids += [cap.id for cap in candidates if named(request, cap.id)]
    ids += exact_fits(request, column_types or {}, INITIAL_CAPABILITIES)
    ids += [cap.id for cap in sorted((get_capability(name)
                                     for name in typed_fits(request, column_types or {}, data)), key=rank)]
    ids += [cap.id for cap in sorted(candidates, key=rank)]
    return list(dict.fromkeys(ids))[:MAX_VISIBLE]


def calls_to_plan(calls: list[dict], visible: list[str]) -> tuple[ResolvedPlan, dict, bool]:
    """Validate the entire native-call envelope; repeated methods keep independent arguments."""
    if not isinstance(calls, list) or not 1 <= len(calls) <= MAX_STEPS:
        raise ValueError("From one to five calculations per turn are allowed.")
    steps, arguments, modes, seen = [], {}, [], set()
    for index, call in enumerate(calls, 1):
        if not isinstance(call, dict) or set(call) - {"name", "args", "id", "type"}:
            raise ValueError("Invalid call.")
        name, raw, call_id = call.get("name"), call.get("args"), call.get("id")
        if (not isinstance(name, str) or name not in visible or get_capability(name) is None
                or not isinstance(raw, dict) or not isinstance(call_id, str)
                or not 1 <= len(call_id) <= 128 or call_id in seen):
            raise ValueError("Unregistered call or invalid identifier.")
        seen.add(call_id)
        raw = dict(raw)
        mode = raw.pop("_execute", False)
        if type(mode) is not bool:
            raise ValueError("Indicate whether the plan is to be run or only proposed.")
        summary, clicked = raw.pop(summary_table.FIELD, None), raw.pop(summary_table.LABEL_FIELD, None)
        summary = None if summary_table.absent(summary) else summary
        if summary is not None:
            if not get_capability(name).dataset_required:
                raise ValueError("This calculation does not read a dataset or a summary table.")
            summary = summary_table.parse(summary)
            if clicked is not None:
                summary = summary_table.parse(summary_table.clicked(summary, clicked))
        _bounded_arguments(raw)
        json.dumps(raw, allow_nan=False)
        cap = get_capability(name)
        operation = CAPABILITY_OPERATION[name]
        scope = raw.pop("columns", []) if operation in PROJECTION_OPERATIONS else []
        if not isinstance(scope, list) or any(type(item) is not str for item in scope):
            raise ValueError("Invalid column selection.")
        if set(raw) - {spec.name for spec in cap.parameters}:
            raise ValueError("Parameters outside the contract.")
        step_id = f"s{index}"
        steps.append(PlanStep(step_id=step_id, operation=operation, capability_id=name,
                              purpose=cap.name, resolution=StepResolution.SUPPORTED, variables=raw, scope_columns=scope,
                              summary=summary))
        arguments[step_id] = raw
        modes.append(mode)
    if len(set(modes)) != 1:
        raise ValueError("Separate the proposed plan from the calculations to run.")
    return ResolvedPlan(plan_id=uuid4().hex, goal_id="conversation", support=PlanSupport.COMPLETE,
                        steps=steps), arguments, modes[0]


def _merge(state: dict, update: dict) -> None:
    for key in ("validation_warnings", "validation_information", "trace"):
        if key in update:
            update[key] = (merge_issues(state.get(key), update[key]) if key == "validation_warnings" else
                           merge_information(state.get(key), update[key]) if key == "validation_information" else
                           [*state.get(key, []), *update[key]])
    state.update(update)


def _summary_source(state: dict, data, name: str, tables):
    """The summary table of a batch, resolved before every gate (built from the dataset or reused), or None with the
    question or the refusal in `state`. One source per batch; never a capability on it."""
    active = state["plan"].active_steps()
    specs = {json.dumps(step.summary, sort_keys=True, default=str) for step in active}
    refused = next((step.capability_id for step in active if step.capability_id in summary_table.REFUSED), None)
    if refused is not None or len(specs) != 1:
        message = summary_table.REFUSED[refused] if refused is not None else summary_table.ONE_SOURCE
        code = IssueCode.METHOD_NOT_AVAILABLE if refused is not None else IssueCode.INVALID_PARAMETER
        _merge(state, {**failure("summary_table", code, message), "awaiting": None})
        return None
    entry, issues, replaced = summary_table.resolve(active[0].summary, data, name, tables)
    if issues:
        step_id = active[0].step_id
        _merge(state, {"status": issue_status(issues[0].code), "awaiting": "parameters", "awaiting_step_id": step_id,
                       "capability_id": active[0].capability_id,
                       "validation_errors": [issue.model_copy(update={"step_id": step_id}).model_dump(mode="json")
                                             for issue in issues],
                       "trace": trace_step("summary_table", issues[0].code.value, issue_status(issues[0].code))})
        return None
    state["source_table"] = entry.ref
    for step in active:  # a column of the dataset named where the table has exactly one column made from it
        arguments, scope, used = summary_table.renamed(get_capability(step.capability_id),
                                                       state["step_arguments"].get(step.step_id, {}),
                                                       list(step.scope_columns), entry)
        state["step_arguments"][step.step_id], step.scope_columns = arguments, scope
        if used:
            state.setdefault("summary_renamed", {})[step.step_id] = used
    information = [f"The summary table {replaced} was replaced by {entry.ref}: at most {summary_table.MAX_SUMMARIES} "
                   "summary tables are kept."] if replaced else []
    _merge(state, {"validation_information": information,
                   "trace": trace_step("summary_table", "ready", table=entry.ref, rows=len(entry.frame))})
    return entry


def _passed_gates(state: dict, data, name: str, tables) -> bool:
    gates = (lambda: resolve_dataset_node(state, {name: data} if data is not None else {}),
             lambda: validate_dataset_for_plan_node(state, data),
             lambda: assess_suitability_node(state, data),
             lambda: prepare_execution_plan_node(state, data, tables))
    for gate in gates:
        _merge(state, gate())
        if state.get("status") != WorkflowStatus.OK:
            return False
    return True


def _set_aside(state: dict) -> bool:
    """The steps the gates refused, each named by its issues, leave the batch when others remain: True if they did."""
    errors = state.get("validation_errors") or []
    active = {step.step_id for step in state["plan"].active_steps()}
    refused = {item.get("step_id") for item in errors}
    if not errors or not refused <= active or refused == active:
        return False
    for step in state["plan"].steps:
        if step.step_id in refused:
            step.resolution = StepResolution.NOT_APPLICABLE
    state["refused_steps"] = [*state.get("refused_steps", []), *errors]
    state["refused_status"] = state["status"]
    state["status"], state["validation_errors"] = WorkflowStatus.OK, []
    return True


def execute_batch(state: dict, data, name: str, evidence, tables, artifacts, *, independent: bool = False) -> dict:
    """Reuse the full registry gates and signed finite executor; no retry/replanning.

    The complete batch passes dataset, suitability and parameter validation before
    the first calculation. Every step's signature/result is checked again. On an
    exception or invalid result, keep only earlier validated evidence and stop.
    `independent` (the Statistical Assessment, whose calculations are not a proposal shown as one batch): a step the
    gates refuse leaves the batch with its issues and the others run; the batch then ends with the refused status.
    """
    state["source_table"] = None
    source = None
    if any(step.summary is not None for step in state["plan"].active_steps()):
        source = _summary_source(state, data, name, tables)
        if source is None:
            return _on_summary(state, None)
        data, name = source.frame.copy(), source.ref
    while not _passed_gates(state, data, name, tables):
        if not (independent and _set_aside(state)):
            return _on_summary(_with_refused(state), source)
    _run_steps(state, data, name, evidence, tables, artifacts)
    return _on_summary(_with_refused(state), source)


def _on_summary(state: dict, source) -> dict:
    """PIANO_COLLOQUIO_CONFERME §3: a refusal on a summary table names it, so that nobody takes it for a fact of the
    file (a column «not present» in the table can be in the file). `source` is None when the table was not built."""
    if not any(step.summary is not None for step in state["plan"].active_steps()):
        return state
    if source is not None:
        meta = source.meta
        by = " and ".join(meta["columns"][column] for column in meta["group_columns"])
        head = (f"On the summary table {source.ref} ({len(source.frame)} rows, by {by}), not on the rows of the "
                "dataset: ")
    else:
        head = "The summary table asked for was not built, so nothing ran on the rows of the dataset either: "
    if state.get("validation_errors"):
        state["validation_errors"] = [{**item, "message": head + item["message"]}
                                      if isinstance(item, dict) and isinstance(item.get("message"), str)
                                      and not item["message"].startswith(head) else item
                                      for item in state["validation_errors"]]
    return state


def _with_refused(state: dict) -> dict:
    if refused := state.pop("refused_steps", None):
        state["validation_errors"] = [*refused, *(state.get("validation_errors") or [])]
        if state.get("status") == WorkflowStatus.OK:
            state["status"] = state["refused_status"]
    state.pop("refused_status", None)
    return state


def _run_steps(state: dict, data, name: str, evidence, tables, artifacts) -> None:
    for _ in range(len(state["plan"].active_steps())):
        if data is not None:
            state["dataset_fingerprint"] = dataset_fingerprint(data, name)
        _merge(state, execute_next_step_node(state, data, evidence, tables, artifacts))
        if state.get("status") != WorkflowStatus.OK:
            break
        _merge(state, validate_step_result_node(state, evidence, tables, artifacts))
        if state.get("status") != WorkflowStatus.OK:
            break
