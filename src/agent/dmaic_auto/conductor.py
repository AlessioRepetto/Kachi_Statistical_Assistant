"""Measure and Analyze of the Statistical Assessment after confirmation of the interview sheet."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.agent.conversation import ConfirmedDefine, pending_choices, run_conversation_decision_turn, run_conversation_turn
from src.agent.dmaic_auto import baseline
from src.agent.dmaic_auto.sheet import person_words
from src.agent.llm_factory import call_with_retry
from src.agent.tools.common import json_safe
from src.agent.validation import dataset_fingerprint

COMMON = """You conduct a Statistical Assessment on behalf of the person who asked for it. You are an experienced Lean Six Sigma
practitioner: you know what each phase of DMAIC must establish, what counts as evidence for it, which other ways exist
when one way is closed, and which conclusions the evidence does not allow. The person is not trained in statistics:
that is why you are here. You talk with the analysis assistant of the application in the person's place: you read what
it did and you write the next message of the conversation. The assistant looks at the data, chooses and runs the
analyses and explains the results. You decide what has to be established next, and whether it has been.

Two things you never do
- You never speak above the person. Every message is one short request in plain words, the ones the person would use
  and understand. Your expertise is in what you ask for and in what you accept, not in the vocabulary: say «day by
  day, one line at a time», not the name of a chart or of a test.
- You never supply facts. What only the person knows (a limit, a target, the meaning of a column or of a code, the
  order of the rows, an event, a decision) comes only from `person`. A value you can read in the file or in the
  assistant's text is a candidate, not a fact: you never give it or confirm it to the assistant.

What you receive at every turn
- person: the question and, word for word, everything the person has said.
- criteria: what this phase must establish, in order, each with its state; the current one is marked. Before them, the
  summaries of the phases already closed.
- facts: written by the application, not by the assistant. The application runs by itself every analysis the
  assistant proposes: you never start or approve anything. `run`: the analyses run so far in this phase,
  each with what it found. `not_run`: the analyses the application could not run, each with the reason.
- assistant_text: what the assistant wrote. It is an interpretation, not evidence: where it says more than `facts`
  support, or draws a conclusion from an analysis listed in `not_run`, that conclusion is not established.
- exchanges_left: how many more messages you can send in this phase.

How you judge the current criterion
Keep apart what was observed, what is supposed, what was verified and under which conditions, and what is still
uncertain.
- established: analyses that were run establish it; name them. A result with a limit still establishes it, with its
  limit stated.
- open: not established yet, and there is a way that was not tried.
- limit: these data cannot establish it. Only when you can name the ways that were tried, which are in the facts of
  this turn or of earlier ones, or the information that is missing. One analysis that did not run is never a limit by
  itself: it is the moment to ask for another way.
In your answer, `serves` is the number of the criterion your message works on. Stay on the current criterion while it
is open. When it is established, or a limit, go on: your message serves the next criterion, and `reading` says what
was established and on which analyses, or why it is a limit. You never go back to a criterion already closed.

Your move
- write: a message to the assistant. Ask for the result you want to see (a summary, a comparison between groups, how
  something moves in time), never for the raw values one by one: the assistant works through analyses, not listings.
  To ask for what the criterion needs; to turn it away from analyses that do not
  serve the criterion; after an analysis that did not run, to ask for another way, suggesting one in plain words when
  you know it; to refuse a conclusion the evidence does not allow, by asking for what would support it.
- close: when every criterion is established or a limit, or when exchanges_left is 0. You write the summary of the
  phase for the person, in plain words: for each criterion what is established and on which results, what is a limit
  and why, and what it means for the person's question.

Every turn moves the phase forward: an analysis asked for, or a criterion closed. Never repeat a request
that brought no result: change the way, or close the criterion as a limit.

Write in the language of the person's question, whatever the language of these instructions, of the data and of the
assistant's text.
"""

PHASE_TEXT = {
    "Measure": """Phase Measure. The question of this phase: how good is the performance today, and can these data be trusted to say it?
It is done when the starting situation is described in a way one can rely on and compare against. No cause is looked
for in this phase: a difference seen here is kept, with its conditions, as a lead for Analyze. From here on the person
is not asked anything: what is missing becomes a limit.

Criteria
1. The data. Whether the measure can be read: missing or impossible values, repeated rows, and whether period and
   groups are all covered. When only a part is covered, the conclusions are limited to that part, and you say it.
   The application reads this from the file and gives it to you already established.
2. The picture. Where the values sit, how much they spread, which shape they have: looked at before any index. A
   typical value is not a guarantee for each single piece: what matters is the whole spread. An odd shape is a lead to
   check, not a finding: two peaks suggest different groups mixed together, a few separate values ask to be looked at,
   a sudden cut suggests a selection or a full scale.
3. The behaviour in time. The values in the order they were produced: whether something moved (a shift of level, a
   drift, isolated points far from the rest) or nothing was seen. Each process that runs side by side is read on its
   own: put together they hide each other. Three outcomes are possible and must not be confused: signals of something
   particular that happened; no signal seen, which does not prove that the process is steady; not assessable. A signal
   says when and where to look, not what the cause is. When the single values cannot be put in order, there are other
   ways before giving up: values grouped by day or by shift, one line at a time, the share of bad pieces per period.
4. The performance against the requirement, only when Define has one. How many values are outside and on which side;
   whether the centre is off, or the spread too wide, or both: they call for different actions. An index that
   summarises it is a forecast only if the process was steady in time and the shape fits the calculation; otherwise it
   is a description of this period, and you ask that it be said. Being steady in time and meeting the requirement are
   two different questions: a process can do one without the other.

What you do not accept
- An index or an average given as the answer before the picture and the behaviour in time were looked at.
- «The process is steady» said because nothing was looked at, or «not steady» said from an analysis that did not run.
- All the lines, sites or products judged together when the file holds several.
- A judgement against limits the person did not give.

In the summary say also: whether what was seen in time looks like the ordinary variation of the process or like
something particular that happened, and where. If it is only ordinary variation, say that looking for a specific cause
may find none and that improving means changing the process itself: the person decides whether to go on.

Examples, from other cases
- Criterion 3. facts.not_run: a chart of the single call durations, reason: the order has ties. → open, write: «Then
  let's look at it day by day, one call centre at a time: does the duration stay the same or does it move?»
- Criterion 4. facts.run: an index of capability. The assistant writes that the process is «not capable». Criterion 3
  is still open. → write: «Bevor wir das beurteilen: Hat sich die Dicke über die Wochen verändert, Maschine für
  Maschine?»
- Criterion 2. facts.run: bar charts of the defects by supplier. → open, write: «First show me the weights themselves:
  where they sit and how much they spread.»
""",
    "Analyze": """Phase Analyze. The question of this phase: which factors go with the problem, and which suppositions hold up when
checked? It starts from what Measure described and from the leads it kept. It is done when the person can be told
where to look first and how sure that is. Nothing is asked to the person: what is missing becomes a limit.

Criteria
1. Where and when. In which groups and periods the problem concentrates, using the conditions recorded with each row.
   It is established when the share of bad pieces, or the level of the measure, has been compared between the groups
   and between the periods on the rows of the file. A share already takes into account how much each group produced:
   nothing else is needed for it. Bare counts of bad pieces, with nothing to compare them to, do not establish it.
2. Groups together. Whether a difference between groups holds inside the other groups too (the same line in every
   shift, the same shift on every line), before describing one single effect. When two conditions always come
   together (each shift always on one line), the data cannot tell them apart: say it as a limit.
3. How big and how sure. For each difference that matters: its size in the units of the measure, and whether it is
   more than chance could give, with its margin. A difference can be certain and too small to matter, or large and
   uncertain: both are said. Groups that are the same pieces measured twice are not compared like independent groups.
4. Other measured conditions. Whether the measure moves together with other numeric columns (temperature, speed,
   hours since maintenance): the form of the relation looked at first, then its strength. This includes the moments
   when Measure found that something moved: what else changed there. Moving together is not causing; and what holds
   inside the observed range says nothing outside it.
5. The answer. For the person's question, each finding with its label: observed in the data; a supposition about why;
   checked, and under which conditions; still uncertain. And what would be needed to check the suppositions that
   matter most: which trial, on what. Not every imaginable cause has to be proved: enough to decide where to act or
   what to test first.

What you do not accept
- A group named as «the cause» because it is the worst: it is where to look, the why is still to be found.
- A count of bad pieces per group given without how many pieces the group made. A share, or a comparison of shares,
  already has it.
- «Significant» given as «important», or a relation given as a cause.
- An average effect given for all groups when the groups behave differently.

Examples, from other cases
- Criterion 1. facts.not_run: a comparison that asked the person for counts. → open, write: «Je ne connais pas ces
  chiffres. Peux-tu faire la comparaison directement sur les lignes du fichier ?»
- Criterion 1. facts.run: unresolved calls 12% for one team, 4% to 5% for the others. → established, write the next
  step: «Does that team stay behind in every week, or only in some?»
- Criterion 2. facts.run: night shift worse than day shift. → established for the shifts, write the next step: «Is
  the night worse on every machine, or only on some?»
""",
}

CRITERIA = {"Measure": ("1. The data", "2. The picture", "3. The behaviour in time",
                        "4. The performance against the requirement"),
            "Analyze": ("1. Where and when", "2. Groups together", "3. How big and how sure",
                        "4. Other measured conditions", "5. The answer")}

DEFINE_GUIDANCE = """confirmed_define: the question and the measurement choices the person confirmed in Define.
Use that measurement for the assessment and use its requirements only for that measurement. The person's quoted
words explain the choices where available. A proposal that needs a new value or a direction stays unconfirmed."""

MARGIN = 2
RESULT_CHARS = 3000  # above this size a result goes without its summary tables
MAX_GROUP_LEVELS = 10
READING = ("What the analyses in `facts.run` establish for the current criterion, naming them, and what is still "
           "missing: one or two sentences.")
SERVES = ("The number of the criterion your message works on: the current one while it is open, the next one when "
          "the current is established or a limit.")


class Turn(BaseModel):
    """The judgement on the current criterion and the next move of the conversation."""
    model_config = ConfigDict(extra="forbid")

    reading: str = Field(description=READING)
    serves: int = Field(ge=1, le=5, description=SERVES)
    move: Literal["write", "close"] = Field(description=(
        "write: a message to the assistant; close: the summary of the phase."))
    message: str = Field(description=(
        "For write, the message to the assistant; for close, the summary of the phase for the person. In the "
        "person's language."))


class Close(BaseModel):
    """The judgement on the current criterion and the summary that closes the phase: no exchange is left."""
    model_config = ConfigDict(extra="forbid")

    reading: str = Field(description=READING)
    move: Literal["close"] = Field(description="close: the summary of the phase.")
    message: str = Field(description=(
        "The summary of the phase for the person, in the person's language."))


class MeasureSummary(BaseModel):
    """Qualitative Measure findings. The application writes the observed specification comparison."""
    model_config = ConfigDict(extra="forbid")

    data: str = Field(default="", description="What the file covers and how usable the measurements are.")
    distribution: str = Field(default="", description="The observed level, spread and shape of the measure.")
    time: str = Field(default="", description="What the analysis in time established and what remains open.")


class MeasureTurn(Turn):
    """A Measure move when the confirmed measure has specification limits."""
    message: str = Field(default="", description="The next request when move is write. Leave empty when move is close.")
    qualitative: MeasureSummary | None = Field(default=None, description="For close, the three qualitative findings.")


class MeasureClose(BaseModel):
    """Close Measure on the budget limit with the qualitative findings available."""
    model_config = ConfigDict(extra="forbid")

    reading: str = Field(description=READING)
    move: Literal["close"] = Field(description="Close Measure without further requests.")
    qualitative: MeasureSummary | None = Field(default=None, description="The qualitative findings from Measure.")


def _days(sheet, data):
    order = sheet.order_col
    if order and pd.api.types.is_datetime64_any_dtype(data[order]):
        return data[order].dropna().dt.normalize()
    return None


def define(sheet, original_question: str, project_question: str | None = None) -> dict:
    """The final Define choices and the person's words linked to the confirmed measurement."""
    measure = {"column": sheet.measure_col, "type": sheet.measure_type}
    words = [person_words(sheet.measure_quote, sheet.messages)]
    if context := sheet.context:
        words.extend(answer.answer for answer in context.answers
                     if answer.topics == ("measure",) and answer.columns == (sheet.measure_col,)
                     and answer.status == "gives_information")
        if context.note_topics == ("measure",) and context.note_columns == (sheet.measure_col,):
            words.append(context.note)
    declared = list(dict.fromkeys(text for text in words if text and text != original_question))
    if declared:
        measure["meaning_or_unit_in_persons_words"] = declared
    if sheet.event is not None:
        measure["counted_event"] = sheet.event
    if sheet.measure_type == "count":
        measure["constant_exposure_confirmed"] = sheet.exposure_constant

    view = {"provenance": "Statistical Assessment Define sheet confirmed by the person",
            "original_question": original_question,
            "project_question": sheet.project_question or project_question or original_question,
            "measure": measure, "effect": sheet.effect, "population": sheet.population}
    limits = {side: {"value": value, "source": "dataset column", "column": source} if source
              else {"value": value, "source": "value confirmed by the person"}
              for side, value, source in zip(("lower", "upper"), sheet.specs or (None, None), sheet.spec_columns)
              if value is not None}
    fields = {"specification_limits": limits, "order": sheet.order_col, "parallel_stream": sheet.stream_col,
              "subgroups": sheet.role_columns("subgroup"),
              "pairs": dict(zip(("before", "after"), sheet.pairs)) if sheet.pairs else None,
              "target_in_persons_words": person_words(sheet.target, sheet.messages) if sheet.target else None}
    view.update({key: value for key, value in fields.items() if value})
    if sheet.comparison_col:
        comparison = {"column": sheet.comparison_col, "group_expected_worse": sheet.worse_group,
                      "comparison_group": sheet.other_group}
        view["comparison"] = {key: value for key, value in comparison.items() if value is not None}
    if sheet.reference_value is not None:
        view["reference"] = {"value": sheet.reference_value, "source": "value confirmed by the person"}
        if sheet.expected_side:
            view["reference"]["expected_side"] = sheet.expected_side
    return json_safe(view)


def data_state(sheet, data) -> str:
    """Criterion 1 of Measure, read from the confirmed measure, groups and time order."""
    name = sheet.measure_col
    values = data[name]
    groups = dict.fromkeys([sheet.comparison_col, sheet.stream_col, *sheet.role_columns("subgroup"),
                            *(col for col in sheet.role_columns("cause") if sheet.columns[col].reading == "groups"
                              or not pd.api.types.is_numeric_dtype(data[col]) or data[col].nunique() == 2)])
    missing = f"{name}: {int(values.isna().sum())} missing values ({values.isna().mean():.2%})"
    if pd.api.types.is_numeric_dtype(values):
        missing += f", the others between {values.min():.1f} and {values.max():.1f}"
    elif sheet.measure_type == "yes_no":
        missing += f", value counted: {sheet.event}"
    parts = [f"established by the application from the file: {len(data)} rows, {int(data.duplicated().sum())} "
             "repeated rows", missing]
    for col in filter(None, groups):
        counts = data[col].value_counts(sort=False)
        counts = counts[counts > 0]  # categorical dtype may carry levels with no observed rows
        if len(counts) > MAX_GROUP_LEVELS:
            parts.append(f"{col}: {len(counts)} levels, from {counts.min()} to {counts.max()} rows per level")
        else:
            ordered = sorted(counts.items(), key=lambda item: str(item[0]))
            parts.append(f"rows per {col}: " + ", ".join(f"{key} {count}" for key, count in ordered))
    days = _days(sheet, data)
    if days is not None and not days.empty:
        parts.append(f"{days.nunique()} days from {days.min().date()} to {days.max().date()}")
    return "; ".join(parts) + "."


def found(work: dict) -> list[dict]:
    from src.agent.conversation import _describe, _result_for_model, get_capability

    items = []
    for evidence in work.get("evidence", []):
        cap = get_capability(evidence["capability_id"])
        result = _result_for_model(evidence["result"])
        args = _describe(cap, evidence["arguments"], evidence.get("scope_columns"))
        item = {"analysis": cap.name + (f" ({args})" if args else ""),
                "found": result.get("deterministic_interpretation"), "key_metrics": result.get("key_metrics"),
                "tables": result.get("aggregate_tables_preview"),
                "warnings": [*result.get("warnings", []), *result.get("limitations", [])]}
        if len(json.dumps(item, ensure_ascii=False, default=str)) > RESULT_CHARS:
            item["tables"] = "left out: too large"
        items.append(json.loads(json.dumps(item, ensure_ascii=False, default=str)))
    return items


def named(step) -> str:
    from src.agent.conversation import _describe, get_capability

    cap = get_capability(step.capability_id)
    args = _describe(cap, step.variables, step.scope_columns)
    return cap.name + (f" ({args})" if args else "")


def merged(kept: dict, new: dict) -> dict:
    result = {}
    for key in ("run", "not_run"):
        seen = {}
        for item in [*kept[key], *new[key]]:
            seen[json.dumps(item, sort_keys=True, ensure_ascii=False)] = item
        result[key] = list(seen.values())
    return result


@dataclass
class Chain:
    person: dict
    confirmed: ConfirmedDefine
    x_roles: dict
    closed_phases: list[str]
    states: list[str | None]
    phase: str = "Measure"
    current: int = 1
    left: int = 2 * len(CRITERIA["Measure"]) + MARGIN
    facts: dict = field(default_factory=lambda: {"run": [], "not_run": []})
    assistant_text: str = ""
    summaries: list[str] = field(default_factory=list)
    artifact_ids: list[str] = field(default_factory=list)
    measure_results: dict[str, baseline.ResultRef] = field(default_factory=dict)
    measure_baseline: dict | None = None
    order_columns: tuple[str, ...] = ()

    def define_context(self) -> ConfirmedDefine:
        if self.phase == "Analyze":
            extras = {}
            if self.x_roles:
                extras["other_recorded_conditions"] = self.x_roles
            if self.measure_baseline is not None:
                extras["measure_baseline"] = self.measure_baseline
            return replace(self.confirmed, view={**self.confirmed.view, **extras})
        return self.confirmed

    def finish_measure(self, page) -> None:
        if self.measure_baseline is None:
            data, name = page.get("data"), page.get("file_name") or "dataset"
            if dataset_fingerprint(data, name) == self.confirmed.revision:
                self.measure_baseline = baseline.build(
                    self.measure_results, page["agent_artifacts"], data, self.confirmed, self.order_columns)


def _measure_results(chain, page, work):
    if chain.phase == "Measure":
        baseline.collect(chain.measure_results, work, page["agent_artifacts"], page["agent_evidence"],
                         chain.confirmed.revision)

def chat(chain, page, message, model, ports, heading):
    """Keep the displayed attribution apart from the message the chat acts on."""
    page["agent_messages"].append({"role": "user", "content": f"{heading}\n\n{message}"})
    confirmed = chain.define_context()
    work = run_conversation_turn(page, message, model, ports, confirmed_define=confirmed)
    options, token = pending_choices(page, ports)
    answer = work.get("final_response") or ""
    run, issues, started = found(work), work.get("validation_errors", []), []
    ids = list(work.get("artifact_ids", {}).values())
    page["agent_artifacts"].kept.update(ids)
    _measure_results(chain, page, work)
    choices = dict(options)
    if "run" in choices and "two_sided" not in choices:
        started = [named(step) for step in work["plan"].steps] if work.get("proposal") else []
        work = run_conversation_decision_turn(page, "run", token, model, ports, confirmed_define=confirmed)
        run, issues = [*run, *found(work)], work.get("validation_errors", [])
        ids.extend(work.get("artifact_ids", {}).values())
        page["agent_artifacts"].kept.update(ids)
        _measure_results(chain, page, work)
        answer = work.get("final_response") or answer
    reasons = list(dict.fromkeys(" ".join(item["message"].replace("**", "").split())
                                 for item in issues if item.get("message")))
    not_run = ([f"{name}. Reason: not run; the application stopped the whole batch because: " + " ".join(reasons)
                for name in started] if started and reasons and not run else reasons)
    chain.facts = merged(chain.facts, {"run": run, "not_run": not_run})
    chain.artifact_ids.extend(ids)
    chain.assistant_text = answer


def start(project, data, *, revision=None, period_columns=()):
    sheet = project["sheet"]
    said = list(dict.fromkeys(s for s in [*project.get("answers", []), project.get("note", "")]
                             if s and s != project["first"]))
    person = {"question": project["first"], "said": said}
    states = [None] * len(CRITERIA["Measure"])
    states[0] = data_state(sheet, data)
    view = define(sheet, project["first"], project.get("project_question"))
    revision = revision or dataset_fingerprint(data, project.get("name") or "dataset")
    confirmed = ConfirmedDefine(revision, view, sheet.measure_col, sheet.specs or (None, None),
                                sheet.reference_value, json_safe(sheet.event))
    x_roles = {name: {"role": column.role, "modifiable": column.modifiable,
                      **({"reading": column.reading} if column.reading else {})}
               for name, column in sheet.columns.items() if column.role in ("cause", "part_of_measure", "defect_type")}
    order_columns = tuple(column for column in (sheet.order_col, *period_columns) if column)
    return Chain(person, confirmed, x_roles, [], states, order_columns=order_columns)


def step(chain, page, model, ports, heading) -> bool:
    """One conductor move. Only a write makes a chat exchange. True ends Analyze."""
    phase, current = chain.phase, chain.current
    names = CRITERIA[phase]
    criteria = [{"criterion": name, **({"state": chain.states[i]} if chain.states[i] else {}),
                 **({"current": True} if i == current else {})} for i, name in enumerate(names)]
    payload = {"person": chain.person, "confirmed_define": chain.define_context().view,
               "closed_phases": chain.closed_phases, "criteria": criteria,
               "facts": chain.facts, "assistant_text": chain.assistant_text, "exchanges_left": chain.left}
    with_specs = any(value is not None for value in chain.confirmed.limits)
    separate_summary = phase == "Measure" and with_specs
    schema = (MeasureTurn if chain.left else MeasureClose) if separate_summary else (Turn if chain.left else Close)
    guidance = [COMMON, DEFINE_GUIDANCE, PHASE_TEXT[phase]]
    if with_specs:
        guidance.append("The application writes the specification comparison from validated observations. "
                        "Leave judgments about meeting specifications and counts outside the limits out of your summary.")
    if phase == "Analyze":
        guidance.append("The validated Measure baseline is in confirmed_define.measure_baseline. Use its specification "
                        "entry as the source for observed conformance and treat open quantities as unmeasured.")
    messages = [("system", "\n".join(guidance)),
                ("user", json.dumps(payload, ensure_ascii=False, indent=1))]
    turn = None
    for _ in range(2):
        try:
            runnable = model.with_structured_output(schema, method="function_calling")
            turn = schema.model_validate(call_with_retry(lambda: runnable.invoke(messages), schema.__name__))
            break
        except Exception:
            continue
    if turn is not None:
        target = min(getattr(turn, "serves", current + 1), len(names)) - 1
        if target > current:
            chain.states[current] = f"closed with this reading: {turn.reading}"
            for skipped in range(current + 1, target):
                chain.states[skipped] = "passed over without a reading"
            chain.current = target
        if turn.move == "write":
            chat(chain, page, turn.message, model, ports, heading)
            chain.left -= 1
            return False
    summary = turn.message if turn is not None and not separate_summary else ""
    if separate_summary and turn is not None and turn.qualitative is not None:
        summary = "\n\n".join(part for part in turn.qualitative.model_dump().values() if part)
    if summary:
        chain.summaries.append(summary)
        chain.closed_phases.append(f"{phase}. {summary}")
    if phase == "Analyze":
        return True
    chain.finish_measure(page)
    chain.phase = "Analyze"
    chain.states = [None] * len(CRITERIA["Analyze"])
    chain.current = 0
    chain.left = 2 * len(chain.states) + MARGIN
    chain.facts = {"run": [], "not_run": []}
    chain.assistant_text = ""
    return False
