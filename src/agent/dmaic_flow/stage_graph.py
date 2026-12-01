"""Deterministic project-session traversal. The model and the analysis executors are outside this graph."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent.dmaic_flow import guide
from src.agent.dmaic_flow.commit import checkpoint_path
from src.agent.dmaic_flow.state import ProjectState, Stage, StageTransition, declared, find

Event = Literal["input", "enter", "leave", "resume", "stop", "status"]
EXITS = tuple(guide.EXIT_STEP)
NEXT = dict(zip(guide.STAGES, guide.STAGES[1:]))
OWNER = {"FMEA": "A2", "DOE": "A3", "REVIEW": "A3"}


@dataclass
class Walk:
    state: ProjectState
    position: guide.Position
    event: Event
    turn: int
    open_context: tuple[str, ...]
    steps: list[StageTransition] = field(default_factory=list)

    @property
    def last(self) -> StageTransition | None:
        return self.steps[-1] if self.steps else self.state.guide.transition

    @property
    def node(self) -> str | None:
        return (self.last.destination or self.last.stage) if self.last else None

    def move(self, node, reason, refs=(), *, stage=None):
        if self.node != node or (stage is not None and self.last.stage != stage):
            owner = stage or OWNER.get(node) or (node if node in guide.STAGES else None)
            if owner is None and self.last and node not in EXITS:
                owner = self.last.stage
            revisions = self.position.revisions
            if not refs:
                refs = (f"project:{self.state.project_id}",)
            self.steps.append(StageTransition(
                origin=self.node, destination=node, previous=self.last.stage if self.last else None, stage=owner,
                reason=reason, references=tuple(dict.fromkeys(refs)), revisions=revisions,
                state_revision=self.state.revision, turn=self.turn))
        return {"next": node}

    def conditions(self, stage: Stage) -> tuple[guide.Condition, ...]:
        return tuple(c for c in self.position.conditions if c.stage == stage)

    def focus(self) -> guide.Condition | None:
        return next((c for c in self.position.conditions if c.id == self.position.focus), None)

    def holding(self):
        focus = self.focus()
        return self.move("PAUSE" if self.position.paused else "ASK", focus.reason, (focus.id, *focus.sources),
                         stage=focus.stage)


class Channels(TypedDict):
    walk: Walk
    next: str


def _entry(data: Channels):
    walk = data["walk"]
    if walk.event == "status" or (walk.event == "input" and not walk.state.guide.stopped and "ask" not in walk.position.actions):
        return {"next": "STATUS"}
    if walk.event == "leave":
        return walk.move("LEAVE", "user_left_project")
    if walk.state.guide.stopped:
        return walk.move("STOP", "explicit_stop")
    if walk.event in ("resume", "enter") and walk.last:
        return walk.move("RESUME", "explicit_resume" if walk.event == "resume" else "reentered_project")
    if walk.node in EXITS and walk.node != walk.position.outcome:
        return walk.move("RESUME", "review_evidence_changed", (walk.node,))
    if walk.node in ("ASK", "PAUSE"):
        if walk.open_context == walk.state.guide.open_context and walk.last.stage == walk.position.stage:
            if walk.node == ("PAUSE" if walk.position.paused else "ASK"):
                return {"next": END}
        return walk.move("RESUME", "requirement_changed", (walk.state.guide.open_requirement or walk.node,))
    return {"next": "route"}


def _route(data: Channels):
    walk = data["walk"]
    pos = walk.position
    target = pos.stage or "A3"
    node = walk.node
    if node in EXITS and node == pos.outcome:
        return {"next": END}
    prior = walk.last.stage if walk.last else None
    if node in ("FMEA", "DOE") and guide.STAGES.index(target) >= guide.STAGES.index(prior):
        return {"next": node}
    if prior is None and walk.last:
        prior = target  # a partial or complete review is being reopened
    stage = min((prior or "D1", target), key=guide.STAGES.index)
    focus = walk.focus()
    if stage == "A3" and focus and focus.id == "A3.verification":
        last_plan = next((e for e in reversed(walk.state.guide.history)
                          if e.origin == "A2" and e.destination == "A3"), None)
        if last_plan and not set(focus.sources[:2]).issubset(last_plan.references):
            return walk.move("A2", "verification_plan_changed", focus.sources[:2])
    if (node == "RESUME" and prior == "A3" and walk.state.guide.transition.destination == "PAUSE"
            and walk.position.branches[1].status == "data_linked"):
        if stage == "A3" and _chosen(walk, guide.DOE):
            return walk.move("DOE", "revalidate_experiment", walk.position.branches[1].refs)
    reason = "start_project" if not walk.last else "revalidate_path"
    refs = []
    if stage == target and focus and walk.last:
        reason = focus.reason
        refs = [focus.id, *focus.sources]
    return walk.move(stage, reason, refs)


def _chosen(walk, branch):
    choice = declared(walk.state, "decision", branch)
    return choice if choice and choice.value == guide.CHOSEN and choice.provenance.origin == "user_statement" else None


def _exit_refs(walk):
    question = guide.primary_question(walk.state)
    refs = [question.id] if question else []
    for item in guide.relevant_hypotheses(walk.state):
        refs.append(item.id)
        for ref in (*item.on_prediction.claim_refs, *item.on_mechanism.claim_refs):
            claim = find(walk.state.claims, ref)
            if claim and claim.status == "active":
                refs.extend([ref, *claim.run_refs, *claim.external_refs])
                if claim.design_ref:
                    refs.append(claim.design_ref)
    if walk.position.outcome == "complete":
        refs.append(guide.lever(walk.state))
    if walk.position.outcome == "hypotheses_exhausted":
        refs.extend(item.key for item in walk.state.asked if item.requirement == guide.NEW_LEADS)
    return tuple(refs)


def _stage(stage: Stage, data: Channels):
    walk = data["walk"]
    pos = walk.position
    conditions = walk.conditions(stage)
    if stage in ("A2", "A3"):
        branch = "FMEA" if stage == "A2" else "DOE"
        choice = _chosen(walk, branch.lower())
        # A completed branch returns to its owner. It reopens only when its proof changes.
        branch_info = pos.branches[0 if stage == "A2" else 1]
        proof = (choice.id, *branch_info.refs) if choice else ()
        returned = any(e.origin == branch and e.destination == stage and
                       e.references == tuple(dict.fromkeys(proof))
                       for e in (*walk.state.guide.history, walk.state.guide.transition, *walk.steps) if e)
        applicable = (stage == "A2" or (pos.stage == "A3" and
                      (branch_info.status not in guide.DOE_WAITING or walk.focus().reason == "doe_data_awaited")))
        if choice and not returned and not pos.outcome and applicable:
            return walk.move(branch, "explicit_choice", proof)
    if pos.outcome and stage in ("A2", "A3"):
        if pos.outcome == "hypotheses_exhausted" or stage == "A3":
            return walk.move("REVIEW" if pos.outcome == "complete" else pos.outcome, pos.outcome, _exit_refs(walk))
        return walk.move("A3", "verification_assessed", _exit_refs(walk))
    if pos.stage == stage and pos.focus:
        return walk.holding()
    if stage not in NEXT or not conditions or any(c.status not in guide.PASSING for c in conditions):
        raise ValueError(f"Missing gate for {stage}")
    proofs = (*conditions, *pos.question_conditions) if stage == "M3" else conditions
    refs = tuple(ref for c in proofs for ref in (c.id, *c.sources))
    return walk.move(NEXT[stage], ", ".join(c.reason for c in proofs), refs)


def _branch(name, data: Channels):
    walk = data["walk"]
    info = walk.position.branches[0 if name == "FMEA" else 1]
    choice = declared(walk.state, "decision", info.name)
    refs = ((choice.id,) if choice else ()) + info.refs
    if name == "DOE" and walk.focus() and walk.focus().reason == "doe_data_awaited":
        return walk.move("PAUSE", "doe_data_awaited", (*refs, *walk.focus().sources))
    if not _chosen(walk, info.name) or info.status in ("ranked", "data_linked", "data_declared_absent"):
        return walk.move(OWNER[name], info.status, refs)
    if name == "DOE":
        return walk.move("PAUSE", info.status, refs)
    return {"next": END}  # waiting for the user's table, priority or withdrawal


def _build():
    graph = StateGraph(Channels)
    graph.add_node("entry", _entry)
    graph.add_node("route", _route)
    graph.add_edge(START, "entry")

    def edges(name, destinations):
        graph.add_conditional_edges(name, lambda data: data["next"], {n: n for n in destinations})

    edges("entry", ("route", "LEAVE", "STOP", "RESUME", "STATUS", END))
    edges("route", (*guide.STAGES, "FMEA", "DOE", END))
    for stage in guide.STAGES:
        graph.add_node(stage, partial(_stage, stage))
        destinations = ["ASK", "PAUSE"]
        if stage in NEXT:
            destinations.append(NEXT[stage])
        if stage == "A2":
            destinations.extend(["FMEA", "hypotheses_exhausted"])
        if stage == "A3":
            destinations.extend(["DOE", "REVIEW", "causal_question_open", "hypotheses_exhausted"])
        edges(stage, destinations)
    for branch in ("FMEA", "DOE"):
        owner = OWNER[branch]
        graph.add_node(branch, partial(_branch, branch))
        edges(branch, (owner, "PAUSE", END))
    graph.add_node("REVIEW", lambda d: d["walk"].move("complete", "review_supported_lever", _exit_refs(d["walk"])))
    graph.add_edge("REVIEW", "complete")
    graph.add_node("RESUME", lambda _: {})
    graph.add_edge("RESUME", "route")
    for name in ("ASK", "PAUSE", "STOP", "LEAVE", "STATUS", *EXITS):
        graph.add_node(name, lambda _: {})
        graph.add_edge(name, END)
    return graph.compile()


GRAPH = _build()


def _open_context(state, position):
    """Scope a wait to its evidence. Unrelated writes leave the delivered question intact."""
    focus = next((c for c in position.conditions if c.id == position.focus), None)
    if focus is None:
        return ()
    refs = [focus.id, focus.status, focus.reason, *focus.sources]
    if focus.stage != "D1":
        population = declared(state, "problem", guide.SCOPE)
        measure = guide.primary_ctq(state)
        if population:
            refs.append(population.id)
        if measure:
            refs.append(f"{measure.id}@{measure.definition_revision}")
    if focus.stage in ("M2", "M3", "A1", "A2", "A3"):
        refs.append(f"dataset:{state.dataset_revision}")
        question = guide.primary_question(state)
        if question:
            refs.append(f"{question.id}@{question.version}")
    if focus.stage in ("A2", "A3"):
        branch = position.branches[0 if focus.stage == "A2" else 1]
        choice = declared(state, "decision", branch.name)
        if choice:
            refs.extend((choice.id, branch.status, *branch.refs))
    return tuple(refs)


def advance(state: ProjectState, position: guide.Position, *, turn: int, event: Event = "input"):
    """Evaluate one immutable revision, then publish its complete path as one program write."""
    if position.revisions[0] != f"state:{state.revision}":
        raise ValueError("The position belongs to another project revision.")
    held = state.guide.stopped or event == "leave"
    context = state.guide.open_context if held else _open_context(state, position)
    walk = Walk(state, position, event, turn, context)
    result = GRAPH.invoke({"walk": walk, "next": "entry"}, {"recursion_limit": 24})
    if result["next"] == "STATUS":
        return state
    focus = state.guide.open_requirement if held else position.focus
    return checkpoint_path(state, tuple(walk.steps), focus, context, turn=turn)


def recorded_position(state, position):
    """A consultation or a suspended turn describes the checkpoint actually reached."""
    last = state.guide.transition
    if not last:
        return position
    stage, focus = last.stage, state.guide.open_requirement
    if stage == position.stage and focus == position.focus and stage is not None:
        return position
    outcome = None
    if stage is None:
        outcome = next((e.destination for e in (last, *reversed(state.guide.history)) if e.destination in EXITS), None)
    paused = last.destination == "PAUSE"
    next_step = ("resume" if position.stopped else guide.EXIT_STEP[outcome] if outcome else
                 "pause_review" if paused else guide.NEXT_STEP.get(focus, "verify"))
    return position.model_copy(update={"stage": stage, "stage_name": guide.STAGE_NAMES.get(stage),
                                       "phase": guide.STAGE_PHASE.get(stage, "analyze"), "focus": focus,
                                       "outcome": outcome, "next_step": next_step, "paused": paused,
                                       "analysis_roles": ()})
