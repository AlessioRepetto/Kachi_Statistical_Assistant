"""Statistical Assessment on the conversation (specification 21): the conversational mode that proceeds on its own with
a DMAIC agenda. Each run of the page is one conversation turn; only the phase instruction and the list of the phase's
tools change with the phase. Python keeps the phase, the budget, the questions to the person, the stop and the
assessment memory; the model decides with three action tools (ask the person, advance, deliver)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from src.agent.app_texts import localized
from src.agent.grounding import ENGLISH_NOTES
from src.agent.capability_registry import CAPABILITIES, get_capability
from src.agent.conversation import (
    DECISION_LATER, DECISION_ONE, FINISH_RULES, LANGUAGE_POLICY, SYSTEM_COMMON, AssessmentTurn, ConversationSession,
    _result_for_model, _rounded, run_conversation,
)
from src.agent.investigation import current_entry, first_sentence
from src.agent.validation import dataset_fingerprint


PHASES = ("define", "measure", "analyze")
PHASE_NAMES = {"define": "Define", "measure": "Measure", "analyze": "Analyze"}
BUDGET = 15  # turns of the conversation (user decision, specification 21 §8)
MAX_QUESTIONS = 5  # questions to the person (user decision, specification 21 §8)
REGISTER_LIMIT = 12000  # characters of the results register; past it the results not cited keep only ref, tool, arguments
CONTINUE_LINE = "Continue the assessment."
ASK, ADVANCE, DELIVER = "ask_user", "advance_phase", "deliver"
FINAL = ("delivered", "budget", "stopped", "failed")

# The lists grow with the phases; Measure exposes no test on causes; Analyze exposes all that an assessment on a file
# needs (specification 21 §4.2). Never: the tools that do not read the file (designs of experiments, the C&E matrix and
# the FMEA, which read tables the person writes, and the tests on counts written by hand).
DEFINE_TOOLS = ("data_quality_profile", "numeric_summary", "categorical_summary", "histogram_chart")
MEASURE_TOOLS = DEFINE_TOOLS + (
    "iqr_outliers", "normality_shapiro", "normality_anderson", "boxplot_chart", "line_chart", "imr_chart",
    "xbar_r_chart", "p_chart", "c_chart", "normal_capability", "grouped_numeric_summary")
ANALYZE_TOOLS = MEASURE_TOOLS + (
    "one_sample_ttest", "two_sample_ttest", "mann_whitney_test", "paired_ttest", "wilcoxon_test",
    "one_proportion_test_dataset", "two_proportion_test_dataset", "one_way_anova", "two_way_anova",
    "correlation_matrix", "simple_linear_regression", "multiple_linear_regression", "multiple_regression_selection",
    "pareto_analysis", "scatter_chart", "bar_chart", "correlation_heatmap")
PHASE_TOOLS = {"define": DEFINE_TOOLS, "measure": MEASURE_TOOLS, "analyze": ANALYZE_TOOLS}


def never_exposed() -> tuple[str, ...]:
    """The registered tools that do not read the loaded file: never in an assessment."""
    return tuple(cap.id for cap in CAPABILITIES if cap.category == "doe" or cap.input_kind != "dataset")


# The assessment's rules in place of the chat parts of the conversation's system instruction (step 2b): those say to run
# only on request and to ask in words, the opposite of what the assessment needs.
ASSESSMENT_RULES = """You are running a Statistical Assessment: the conversation proceeds on its own, phase by phase
(Define, Measure, Analyze), to answer the user's question on the loaded file. The user does not confirm each step.
Each turn does one of four things: call calculations among your tools, ask the user a question (ask_user), move to the
next phase (advance_phase) or deliver the answer (deliver). The calculations you call run at once, every one still
checked by the application: call them with the parameters they need, at most five per turn; _execute does not change
this.
The user is reached only through ask_user. Use it when the work needs something only the user knows or must confirm
and the data cannot settle it: what they want to decide, the meaning of a column, the scope, and every value that a
calculation takes as the user's choice (a specification limit, a target, a reference value, the direction of a one-sided
test). Such a value read in the file or in a result (for example a column holding a single value, or a level named like
a target) is only a candidate: ask the user whether to use it, saying where you read it; a value found nowhere, ask for.
Do not calculate with such a value before the user has given or confirmed it; the default values of a method need no
question. Look at the data and the results first, and do not ask for what the user's messages already say. If the
answer does not give what was asked, run what does not need it and state the missing check as a limitation; do not ask
the same thing again.
A calculation the application refuses says what the data or the arguments do not allow: run it another way the data
allow, or keep it as a limit of the data with its consequence (an order with ties: stability not assessable; a column
with too many missing values: that factor not analysed) and continue; ask the user only what they can know.
Take a decision (ask_user, advance_phase, deliver) only by calling its tool, never by writing it in your text; only in a
turn without calculations and only one per turn, after reading the results that justify it.
The assessment memory holds the user's original question, every question asked with the user's literal answer, the
phase decisions and the register of the results with their refs (v1, v2…): cite results by their ref and do not repeat
a calculation already in the register. The guide (consult_reference) can explain any method; in this phase only the
calculations among your tools run.
The message «Continue the assessment.» is written by the application, not by the user: it is neither a request nor a
consent; continue the work of the current phase.
"""
SYSTEM_TEXT = SYSTEM_COMMON + ASSESSMENT_RULES + LANGUAGE_POLICY

# In place of the conversation's FACTS_CONTINUE, which says to answer without tools when the user only declared something.
FACTS_CONTINUE_TEXT = """The application has processed the declared facts and the investigation updates: the outcome
(accepted and discarded) is in the tool messages. Now continue the assessment: call calculations of this phase or take one decision
with its tool. Do not say that what was discarded was noted.
"""

PHASE_TEXTS = {
    "define": """Phase Define. Establish, before moving on: what the user wants to know or decide; the observed effect;
the measure that represents it and its unit; what one row represents; scope and period; the requirements (limits,
target) if the question needs them. What the data show, look at; what only the user knows, ask.""",
    "measure": """Phase Measure. Establish, before moving on: whether the values of the measure and their order can be
read; level and variability; shape; behaviour over time, each parallel process on its own, distinguishing signals of
special-cause variation, no signal detected, and stability that cannot be assessed (for example without a reliable
order); performance against the confirmed requirements. No search for causes in this phase.""",
    "analyze": """Phase Analyze. Establish: where, when and with what the problem is associated; the size and the
uncertainty of each difference; what remains a hypothesis to be confirmed on new data; the answer to the user's
question.""",
}

# In place of the conversation's FINISH head, which answers a user waiting for a proposal: the explanation of the
# turn's results never asks the user (questions go through ask_user) and reports a refusal as a fact of the data.
FINISH_TEXT = """Explain briefly what the results of this turn show, in the user's language as the response language
policy says. Do not request tools and do not ask the user anything: a question goes only through ask_user, in a later
turn. A calculation the application refused is a fact about the data or the arguments: say what it does not allow and
what it means for the assessment, without asking the user to supply it. Keep all limitations and warnings. The blocks
of results and problems will be added by the application: do not copy them in full.
""" + FINISH_RULES

DECISIONS_TEXT = """advance_phase carries what is established, with the refs of the results, and the question for the next
phase. deliver carries the answer to the user's question, with the refs of the results, and what remains open: deliver
in Analyze, or earlier when the question already has its answer or the data allow nothing more, and then say so."""

# The fixed line after a turn with neither calculations nor a decision (specification 21 §4.4, rule 4).
NOTHING_DONE = ("Your last turn had neither calculations nor a decision. Each turn calls calculations of this phase or "
                "takes one decision: {decisions}.")


def instruction(phase: str) -> str:
    """What the phase must establish, with the response language policy at the end as in the other prompts."""
    return "\n\n".join((PHASE_TEXTS[phase], DECISIONS_TEXT, LANGUAGE_POLICY))


def outcomes(phase: str) -> dict[str, str]:
    """What each decision does, as the tool's answer kept in the session's history (written by Python, which applies
    it): the model reads there what it decided and what followed."""
    found = {ASK: "The question was shown to the user; the assessment waits for the answer, which is the next message.",
             DELIVER: "The assessment ended: this answer was delivered to the user."}
    if phase != PHASES[-1]:
        following = PHASE_NAMES[PHASES[PHASES.index(phase) + 1]]
        found[ADVANCE] = f"Phase {PHASE_NAMES[phase]} closed: the assessment is now in phase {following}."
    return found


REFS = {"type": "array", "items": {"type": "string", "maxLength": 12}, "maxItems": 20,
        "description": "Refs of the results of the register (v1, v2…) on which this rests."}
GUIDANCE = {
    ASK: """Asks the user one question and stops the assessment until the user answers.
Use it when the work needs something only the user knows (what they want to decide, the meaning of a column, a limit or
a target, the scope) and the data cannot show it; look at the data first. Ask in the user's language, one question at
a time, and say why it is needed. Never together with calculations or with another decision. The number of questions is
limited: when none is left this tool is not offered. The user's answer is the next message.""",
    ADVANCE: """Moves the assessment to the next phase (Define → Measure → Analyze, forward only).
Use it when what this phase must establish is established, or cannot be established with these data. established says
what is established, in the user's language, with the refs of the results it rests on (refs not in the register are
removed by the application); next_phase_question is the question the next phase must answer. Never together with
calculations or with another decision: decide after reading the results.""",
    DELIVER: """Ends the assessment with the answer to the user's question.
Use it in Analyze, or earlier when the question already has its answer or the data allow nothing more (say so in
answer). answer is the answer in the user's language, with the refs of the results it rests on; still_open lists what
remains open (hypotheses to confirm on new data, checks not done, missing information). No number absent from the
results or from the user's messages. Never together with calculations or with another decision.""",
}
FIELDS = {
    ASK: {"question": {"type": "string", "maxLength": 600, "description": "The question to the user."},
          "reason": {"type": "string", "maxLength": 400, "description": "Why the answer is needed."}},
    ADVANCE: {"established": {"type": "string", "maxLength": 2000, "description": "What this phase established."},
              "result_refs": REFS,
              "next_phase_question": {"type": "string", "maxLength": 600,
                                      "description": "The question for the next phase."}},
    DELIVER: {"answer": {"type": "string", "maxLength": 4000, "description": "The answer to the user's question."},
              "result_refs": REFS,
              "still_open": {"type": "string", "maxLength": 2000, "description": "What remains open."}},
}


def decision_tool(name: str) -> dict[str, Any]:
    """One action tool of the assessment as a native tool.

    The model decides with it; Python recognises it, checks the rules of specification 21 §4.4 (only in a turn
    without calculations, one per turn, refs of existing results only) and changes the state of the assessment. It
    runs no calculation. Returns the native function schema only.
    """
    return {"type": "function", "function": {"name": name, "description": GUIDANCE[name], "parameters": {
        "type": "object", "properties": FIELDS[name], "required": list(FIELDS[name]), "additionalProperties": False}}}


@dataclass
class AssessmentState:
    """The assessment beside the conversation session; written by Python only."""

    question: str = ""  # the person's first message, whole
    phase: str = "define"
    turns: int = 0
    asked: list[dict[str, Any]] = field(default_factory=list)  # {"question", "reason", "answer"}: answer literal
    decisions: list[dict[str, Any]] = field(default_factory=list)  # accepted «advance_phase», as the model wrote them
    results: list[dict[str, Any]] = field(default_factory=list)  # {"ref", "key", "calculation"}: the register
    status: str = "new"  # new, running, waiting, then one of FINAL
    line: str | None = None  # the fixed line of the next turn
    notes: list[str] = field(default_factory=list)  # what Python removed or refused, for the delivery
    delivery: dict[str, Any] | None = None

    def available(self) -> tuple[str, ...]:
        return (*((ASK,) if len(self.asked) < MAX_QUESTIONS else ()),
                *((ADVANCE,) if self.phase != PHASES[-1] else ()), DELIVER)

    def cited(self) -> set[str]:
        return {ref for item in self.decisions for ref in item["result_refs"]}

    def done(self) -> dict:
        return {item["calculation"]: (item["ref"], item["key"]) for item in self.results}


def _register(state: AssessmentState, entries: dict[str, dict], limit: int) -> list[dict]:
    """The results register: ref, tool, arguments and values (whole for the results a phase decision cites, compact
    otherwise); past `limit` characters the oldest results not cited lose their values."""
    cited = state.cited()
    rows = []
    for item in state.results:
        entry = entries.get(item["ref"])
        if entry is None:
            continue
        shown = _result_for_model(entry["payload"])
        values = shown if item["ref"] in cited else {
            "key_metrics": shown["key_metrics"],
            "interpretation": first_sentence(shown["deterministic_interpretation"] or "")}
        rows.append({"ref": item["ref"], "capability_id": entry["capability_id"],
                     "arguments": _rounded(entry["arguments"]), "values": values})
    for row in rows:
        if len(json.dumps(rows, ensure_ascii=False)) <= limit:
            break
        if row["ref"] not in cited:
            row.pop("values")
    return rows


def memory(state: AssessmentState, evidence, revision, tables, *, limit: int = REGISTER_LIMIT) -> str:
    """The assessment memory, written by Python, never by the model (specification 21 §4.6)."""
    entries = {item["ref"]: entry for item in state.results
               if (entry := current_entry(evidence, item["key"], revision, tables)) is not None}
    view = {"assessment_memory": {
        "phase": PHASE_NAMES[state.phase], "turns_left": BUDGET - state.turns,
        "questions_left": MAX_QUESTIONS - len(state.asked),
        "original_question": state.question,
        "questions_and_answers": [{"question": item["question"], "reason": item["reason"],
                                   "user_answer": item["answer"]} for item in state.asked],
        "phase_decisions": [{**item, "source": "the assistant's own text"} for item in state.decisions],
        "results": _register(state, entries, limit)}}
    return json.dumps(view, ensure_ascii=False)


def _verified(state: AssessmentState, name: str, refs: Any) -> list[str]:
    """Rule 3: only refs of existing results; a missing one is removed, never the decision, and noted."""
    known = {item["ref"] for item in state.results}
    refs = [item for item in refs if isinstance(item, str)] if isinstance(refs, list) else []
    for item in refs:
        if item not in known:
            state.notes.append(f"{name} cited {item}, which is not a result of this assessment: removed.")
    return [item for item in dict.fromkeys(refs) if item in known]


def _delivery(state: AssessmentState, evidence, revision, tables, *, answer: str = "", refs=(), still_open: str = "",
              checks=(), reason: str) -> dict[str, Any]:
    """The minimal delivery of this step: the memory, the model's answer and the results it cites."""
    entries = {item["ref"]: current_entry(evidence, item["key"], revision, tables) for item in state.results}
    cited = [{"ref": ref, "capability_id": entries[ref]["capability_id"],
              "interpretation": first_sentence(entries[ref]["payload"].get("deterministic_interpretation") or "")}
             for ref in refs if entries.get(ref) is not None]
    unanswered = [item["question"] for item in state.asked if item["answer"] is None]
    return {"reason": reason, "question": state.question, "phase": PHASE_NAMES[state.phase], "answer": answer,
            "cited_results": cited, "still_open": still_open, "checks": [list(item) for item in checks],
            "unanswered_questions": unanswered,
            "questions_and_answers": list(state.asked), "phase_decisions": list(state.decisions),
            "results": [item["ref"] for item in state.results], "notes": list(state.notes)}


def delivery_text(delivery: dict[str, Any]) -> str:
    """The delivery as text, in English: `run_turn` translates the application's lines (the full delivery, with the
    report, is step 3). Tool names between backticks travel untranslated."""
    lines = [f"Statistical Assessment ended ({delivery['reason']}), phase {delivery['phase']}.",
             f"Question: {delivery['question']}"]
    if delivery["answer"]:
        lines.append(f"Answer: {delivery['answer']}")
    lines += [f"- {item['ref']} (`{item['capability_id']}`): {item['interpretation']}"
              for item in delivery["cited_results"]]
    if delivery["still_open"]:
        lines.append(f"Still open: {delivery['still_open']}")
    lines += [note for _, note in delivery.get("checks", [])]
    lines += [f"Question not answered: {item}" for item in delivery["unanswered_questions"]]
    return "\n".join(lines)


def stop(state: AssessmentState, evidence, revision, tables) -> AssessmentState:
    """The person's stop button: the work ends between two turns, with what is in the memory."""
    if state.status not in FINAL:
        state.status = "stopped"
        state.delivery = _delivery(state, evidence, revision, tables, reason="stopped by the user")
    return state


def run_turn(state: AssessmentState, message: str | None, data, model, *, session: ConversationSession, evidence,
             tables, artifacts, dataset_name: str = "dataset") -> dict[str, Any]:
    """One turn of the assessment: one turn of the conversation with the phase's instruction, memory and tools.

    The first turn takes the person's message; while a question waits, only the person's answer starts the next turn;
    otherwise the application's fixed line takes the place of a message. Returns the state, the text for the chat and
    the conversation's outcome."""
    if state.status in FINAL or (state.status == "waiting" and not message):
        return {"status": state.status, "chat": "", "work": None}
    revision = dataset_fingerprint(data, dataset_name)
    continuation = state.status == "running"
    if state.status == "new":
        state.question, prompt = message or "", message or ""
    elif state.status == "waiting":
        state.asked[-1]["answer"] = prompt = message
    else:
        prompt = CONTINUE_LINE
    state.status = "running"
    available = state.available()
    texts = (instruction(state.phase), memory(state, evidence, revision, tables), *((state.line,) if state.line else ()))
    state.line = None
    turn = AssessmentTurn(system=SYSTEM_TEXT, instructions=texts, tools=PHASE_TOOLS[state.phase],
                          decisions=tuple(decision_tool(name) for name in available), outcomes=outcomes(state.phase),
                          facts_continue=FACTS_CONTINUE_TEXT, finish=FINISH_TEXT, done=state.done(),
                          continuation=continuation, delivery=DELIVER)
    work = run_conversation(prompt, data, model, session=session, evidence=evidence, tables=tables,
                            artifacts=artifacts, dataset_name=dataset_name, assessment=turn)
    state.turns += 1
    outcome = work.get("assessment") or {}
    keys = outcome.get("keys", {})
    refs = session.investigation.refs_by_key()  # one name per result: the investigation's v1, v2…, seen in the context
    known = {item["key"] for item in state.results}
    for step_id, key in (work.get("evidence_keys") or {}).items():
        if step_id in keys and key not in known:
            state.results.append({"ref": refs[key], "key": key, "calculation": keys[step_id]})
    chat = work.get("final_response", "")
    decision, refused = outcome.get("decision"), outcome.get("refused")
    if outcome.get("provider_failed"):
        state.status = "failed"
        state.delivery = _delivery(state, evidence, revision, tables, reason="provider failure")
    elif refused:
        state.line = DECISION_LATER if refused == "with_calculations" else DECISION_ONE
    elif decision is None and not outcome.get("calls"):
        state.line = NOTHING_DONE.format(decisions=", ".join(available))
    elif decision is not None and decision["name"] == ASK:
        args = decision["args"]
        state.asked.append({"question": str(args.get("question") or ""), "reason": str(args.get("reason") or ""),
                            "answer": None})
        state.status = "waiting"
        chat = "\n\n".join(item for item in (chat, state.asked[-1]["question"]) if item)
    elif decision is not None and decision["name"] == ADVANCE:
        args = decision["args"]
        state.decisions.append({"phase": PHASE_NAMES[state.phase], "established": str(args.get("established") or ""),
                                "result_refs": _verified(state, ADVANCE, args.get("result_refs")),
                                "next_phase_question": str(args.get("next_phase_question") or "")})
        state.phase = PHASES[PHASES.index(state.phase) + 1]
    elif decision is not None and decision["name"] == DELIVER:
        args = decision["args"]
        state.status = "delivered"
        state.delivery = _delivery(state, evidence, revision, tables, answer=str(args.get("answer") or ""),
                                   refs=_verified(state, DELIVER, args.get("result_refs")),
                                   still_open=str(args.get("still_open") or ""),
                                   checks=outcome.get("delivery_notes", []), reason="delivered")
    if state.status not in FINAL and state.turns >= BUDGET:
        state.status = "budget"
        state.delivery = _delivery(state, evidence, revision, tables, reason="turn budget used up")
    if state.delivery is not None and state.status in FINAL:
        # The closing in the person's language, as every text of the application: the model's texts stay as written.
        delivery, trace = state.delivery, []
        own = [chat, state.question, delivery["answer"], delivery["still_open"], *delivery["unanswered_questions"],
               *(note for kind, note in delivery["checks"] if kind not in ENGLISH_NOTES)]  # those already translated
        closing = localized(None if outcome.get("provider_failed") else model, session.app_texts, session.language,
                            delivery_text(delivery), own, [str(column) for column in getattr(data, "columns", [])],
                            trace, protect=True)
        work["trace"] = [*work.get("trace", []), *trace]
        chat = "\n\n".join(item for item in (chat, closing) if item)
    return {"status": state.status, "chat": chat, "work": work}
