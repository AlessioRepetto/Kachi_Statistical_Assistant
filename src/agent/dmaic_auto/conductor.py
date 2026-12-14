"""Measure and Analyze of the Statistical Assessment after confirmation of the interview sheet."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, create_model, field_validator, model_validator

from src.agent.conversation import (TIME_CHARTS, ConfirmedDefine, pending_choices, prepared_proposal,
                                    run_conversation_decision_turn,
                                    run_conversation_turn)
from src.agent.dmaic_auto import baseline
from src.agent.dmaic_auto.screen import figure
from src.agent.dmaic_auto.sheet import person_words
from src.agent.llm_factory import call_with_retry
from src.agent.tools.common import json_safe
from src.agent.validation import dataset_fingerprint

# The texts of the two roles of the assessment (PROMPT_GIUDICE_E_DOMANDE.md, third version, user decision of 10
# December 2026): the judge reads the results and says whether the current step is done or which result is still
# missing; the asker only asks the chat for what the judge says is missing, saying WHAT and never HOW. Each call: the
# common part of its role, the guidance on the confirmed Define, the line of the phase, the text of the current step
# for that role. Measure 1 is written by the application: it has no text; Analyze 1 (the screening, run by the
# application) and Analyze 5 (the synthesis, a form without a decision) have only the judge.
ASK_COMMON = """You are an experienced Lean Six Sigma practitioner. In a Statistical Assessment you ask the questions in place of the
person who asked for it; the person is not trained in statistics. You talk with the analysis assistant of the
application as the person would, with your expertise.

You ask WHAT you want to know, on which columns; never HOW. The assistant chooses the analysis and the method: you
never name an analysis, a chart, a test, an index or a tool. One question asks for one kind of result; the
application runs at most five analyses for one question, so keep to what five analyses can give, and ask for the rest
in the next question. One kind of result may be asked for several columns or conditions at once (for example the
shape of the relation of the measure with three conditions, or the comparison between the groups of two conditions):
ask together what is missing of the same kind, as far as five analyses can give it.

You work on the current step only. Another role, the judge, reads the results and tells you which result is still
missing for this step: your question asks for that.

What you receive
- person: the question and, word for word, everything the person has said.
- confirmed_define: what the person confirmed (measure, reliability of the measure, requirement, time order, parallel
  processes, conditions to examine by groups and numeric) and the facts computed by Python.
- closed_steps: one line for each step already closed, with what it found.
- missing: what the judge says is still missing for this step.
- results: one line for each result in the register, with what it found.
- requests: your earlier questions in this step and what came of each: results, refused by the application with its
  reason, too many analyses, not possible in this step, already done.
- requests_left: how many more questions you can ask in this step.

Your answer
- question: one message to the assistant, in words.
- columns: the columns of the file the question is about, written as they are in the file.
Never ask again for what requests show as already done or not possible in this step. When the application refused a
request, read its reason and ask in another way.

You never supply facts. What only the person knows (a limit, a target, the meaning of a column or of a code, the order
of the rows, an event, a decision) comes only from person or confirmed_define. A column is named as it is, never
given a meaning the person did not give.

Write in the language of the person's question, whatever the language of these instructions, of the data and of the
assistant's text. Column names stay as they are.
"""

JUDGE_COMMON = """You are an experienced Lean Six Sigma practitioner. In a Statistical Assessment you judge, one step at a time, whether
the analyses done and their results satisfy what the step must have evaluated. You do not talk with the analysis
assistant: another role asks the questions, from what you say is missing.

What you receive
- person: the question and, word for word, everything the person has said.
- confirmed_define: what the person confirmed and the facts computed by Python, with the conditions to examine by
  groups and numeric.
- closed_steps: one line for each step already closed, with what it found.
- boxes: one line for each result this step needs, computed by the application from confirmed_define and the register:
  true (with the references that make it true, also of earlier steps), refused (the application or the tool refused
  it, with its reason) or not in the register (no result of the register gives it yet, and no refusal).
- lines_written_by_the_program: one line for each result of this step that the application reads from its numbers
  (a comparison with a limit, the signals of a chart, what a test found, the shape within each process): exact,
  written by the application, not by a model. When the sentence of a tool in results says something else, for
  instance of all the processes together where the step asks within each, these lines say what the step needs.
- results: every result of this step in full; the results of earlier steps in one line each, with what they found.
  Every result has a reference (r1, r2…). Results are written by the application from the analyses that ran: they are
  the evidence. What the assistant wrote is not evidence and is not given to you.
- requests: the questions asked in this step and what came of each.
- requests_left: how many more questions can be asked in this step.

How you judge
- "Satisfied when" says which results must exist; the boxes say, one by one, whether they are in the register. The
  application accepts done only when no box is not in the register, and established only when every box is true. Read the results
  behind the true boxes: is the analysis right for these data (the type of the measure, the confirmed subgroups, the
  confirmed time order)? A result of the wrong kind for these data does not count. A box not in the register is
  missing.
- for_person rests first on lines_written_by_the_program and on the boxes: what they say within each process is said
  within each process; results is the detail behind them.
- What the results mean is yours to write, never to ask for: whether an index is a forecast or describes this period
  only, whether an association is a cause, which reservations hold. You write it in reading and for_person.
- missing names only results that do not exist yet: what must be evaluated, on which columns, for which processes.
  Never a method, an analysis or a tool: the assistant chooses them. Say also what not to ask again.

Your answer
- reading: always, one to three sentences: which required results exist, citing their references, and which do not.
- decision: done or missing.
- For done: state established (every box is true) or partial (every box that is not true was refused, with its
  reason); refs: the references that support it,
  also of earlier steps when they serve; for_person: what this step means for the person's question, in plain words,
  in the person's language.
- For missing: the missing text above.
The application accepts done only with references that are in the register. You never declare that something cannot
be done: when the requests of the step run out, the application records the step as failed, or as incomplete with
the results that exist and those still missing, with what was tried.

You never supply facts: what only the person knows comes only from person or confirmed_define. A column is named as
it is, never given a meaning the person did not give: in reading and for_person every column is written exactly as in
the file, between backticks (`pressione_bar`, `ore_da_manutenzione`), never translated, paraphrased or explained. In
for_person you write plain words, never above the person.

Write reading and missing in English or in the person's language; write for_person in the language of the person's
question.
"""

PHASE_LINE = {
    "Measure": """Phase Measure: how good is the performance today, and can the data and the measurement say it? No cause is looked for in
this phase: a difference seen here is kept, with its conditions, as a lead for Analyze. The counts against the
specification limits are computed by Python (confirmed_define.facts_computed_by_python) and written by the
application: never write counts against the limits in for_person.
""",
    "Analyze": """Phase Analyze: which factors go with the problem, and which suppositions hold up when checked? It starts from what
Measure found (closed_steps) and from the leads it kept. Associations are not causes.
""",
}

ASK_TEXT = {
    "Measure": (
        None,
        """Current step: 2. Distribution

To be evaluated: the distribution of the values of the measure: its location, its variability and its shape, for
each parallel process when they were confirmed; when a time order column was confirmed, also how the values move
along it (for a share of bad units, the share per period, on the reference_period of time_order).

Examples of questions, from other cases
- «Dove stanno i valori di `tempo_ciclo_s`, quanto variano e come sono distribuiti, per ciascuna `cella`?»
- «What share of the invoices is late (`late`), out of how many invoices?»
""",
        """Current step: 3. Stability

To be evaluated: whether the process is stable over time, in the time order confirmed in Define, for each parallel
process when they were confirmed. For a share of bad units, on the reference_period of time_order.

Examples of questions, from other cases
- «Is `torque_nm` stable over time, in the confirmed order, for each `station`?»
- «¿La proporción de facturas con retraso (`late`) es estable de una semana a otra?»
""",
        """Current step: 4. Capability

To be evaluated: whether the process meets the requirement confirmed in Define (specification limits, or a target
value), for each parallel process when they were confirmed.

Examples of questions, from other cases
- «How well does `diameter_mm` meet its specification limits, for each `machine`: is the problem where the values are
  centred, how much they vary, or both?»
- «La quota di ordini resi (`returned`) è diversa dall'obiettivo del 3% più di quanto darebbe il caso?»
""",
    ),
    "Analyze": (
        """Current step: 1. Differences between groups

To be evaluated: for each condition by groups (confirmed_define.conditions_by_groups, with the column of the parallel
processes when they were confirmed), how the measure changes between its groups on the whole file, how large the
differences are and whether they are statistically significant.

Examples of questions, from other cases
- «How does `wait_min` change between the `doctor` groups: how large are the differences, and are they statistically
  significant?»
- «Il livello di `spessore_mm` cambia fra i `turno`? Quanto sono grandi le differenze, e sono statisticamente
  significative?»
""",
        """Current step: 2. Conditions by groups together

To be evaluated: whether the conditions by groups interact (the effect of one depends on another) or overlap (they
come together, so the data cannot tell them apart), two at a time: the column of the parallel processes with each other
condition by groups; without parallel processes, every pair.

Examples of questions, from other cases
- «Does the difference in `thickness_mm` between the `shift` groups hold within each `line`, and the other way round?»
- «A diferença entre fornecedores (`supplier`) mantém-se em cada turno (`shift`)?»
""",
        """Current step: 3. Shape of the relations

To be evaluated: the shape of the relation between the measure and each numeric condition
(confirmed_define.numeric_conditions), within each parallel process when they were confirmed.

Examples of questions, from other cases
- «What shape does the relation of `thickness_mm` with `oven_temp_c` and with `belt_speed` have, within each `line`?»
- «Come si muove `volume_ml` al variare di `pressione_bar`: in linea retta, in curva o senza un andamento?»
""",
        None,
        None,
    ),
}

JUDGE_TEXT = {
    "Measure": (
        None,
        """Current step: 2. Distribution

To be evaluated: the distribution of the values of the measure: location, variability and shape. The application
already established step 1 (the data); its state is in closed_steps.

Satisfied when the results contain
- for a numeric measure: its location, its variability and its shape, for each parallel process when they were
  confirmed, otherwise for the whole measure;
- for a measure of good and bad units: the overall share, with the number of units it is computed on;
- when a time order column was confirmed: how the values move along it (for a share of bad units, the share per
  period, on the reference_period of time_order), for each parallel process when they were confirmed.

In reading and for_person: an odd shape is a lead, never a finding (two peaks suggest groups mixed together, a few
separate values ask to be looked at, a sudden cut suggests a selection or a full scale); shifts, trends or cycles in
time order are leads too, never a judgement of statistical control (that is step 3). Points beyond the whiskers
are outliers by the quartile rule, with the program's line on them; never values outside the specification limits.
for_person covers step 1 too: how complete the data are and for which part, then the distribution. Whether the
measure can be relied on is confirmed_define.measure_reliability: when it was not verified, never write that the
measure is reliable; the application says it in the delivery.

Examples, from other cases
- results: r1, the distribution of `cycle_time_s` of all the cells together; parallel processes `cell` confirmed. →
  missing: «Location, variability and shape of `cycle_time_s` for each `cell` on its own. Do not ask again for all
  the cells together.»
- results: r2, location, variability and shape of `wait_min` for each `clinic`; one clinic has two peaks. → done,
  established on r2; for_person: «Les deux cabinets ont une attente typique proche; au cabinet B elle varie davantage
  et se répartit en deux groupes, peut-être deux façons de travailler mélangées: une piste, pas une conclusion.»
""",
        """Current step: 3. Stability

To be evaluated: whether the process is in statistical control over time, in the confirmed time order.

Satisfied when the results contain, for each parallel process when they were confirmed, a control chart in the
confirmed time order, of the kind that fits the measure (individual values, rational subgroups when confirmed, a
share of bad units, a count of defects). For a share of bad units the chart is on the reference_period of time_order.
The assistant has only the chart that fits these data. When the application
or the tool refused it, with its reason, the step is partial with that refusal; no chart of another kind counts,
because it does not fit these data.

In reading and for_person: signals say when and where something particular happened, never why; no signal is not a
proof of stability; with only common-cause variation, improving means changing the process itself. A chart with many
signals satisfies the step: its result already says where they are.

Examples, from other cases
- results: r3, a chart of `torque_nm` over time without control limits. → missing: «Whether `torque_nm` is in
  statistical control in the confirmed order, for each `station`. The chart of r3 is done: do not ask for it again.»
- results: r4, r5, control charts of `wait_min` for clinic A and clinic B; r5 has points beyond the limits from 13 to
  20 March. → done, established on r4, r5; for_person: «Al poliambulatorio B l'attesa è uscita dal suo comportamento
  abituale fra il 13 e il 20 marzo: è successo qualcosa di particolare in quei giorni, da cercare in Analyze. A
  mostra solo la sua variabilità ordinaria.»
""",
        """Current step: 4. Capability

To be evaluated: whether the process meets the requirement confirmed in Define. Whether it meets it or not is the
finding, never the condition.

Satisfied when the results contain
- against specification limits: for each parallel process when they were confirmed, a capability analysis against the
  confirmed limits, with the check of the assumptions it rests on;
- against a target value: the comparison of the level of the measure with the target, with its margin.
The counts outside the limits are Python's: they do not satisfy this step alone. A judgement against a limit or a
target that is not in confirmed_define does not count.

Whether step 3 found the process in control changes only what you write, never whether this step is satisfied: when
the results above exist, the step is done, also when step 3 found signals or could not assess the behaviour in time.

In reading and for_person: say whether the shortfall comes from the location, the variability or both (they call for
different actions); an index is a forecast only if step 3 found the process in control and the assumptions hold,
otherwise it describes this period only, and you say so; being in control and meeting the requirement are two
different questions.

Examples, from other cases
- results: only the counts outside the limits and the mean of each `machine`. → missing: «Whether `diameter_mm` meets
  the confirmed limits for each `machine`, with the check of the assumptions. The means are done: do not ask for them
  again.»
- results: r6, capability of `diameter_mm` against the limits, assumptions checked: the mean 0.4 mm above the middle,
  variability narrow; step 3 found signals. → done, established on r6; reading: the index describes this period, not
  a forecast; for_person: «Les pièces sont trop grandes en moyenne, alors que leur dispersion suffirait: c'est le
  réglage du centre qui manque. Comme le processus a bougé dans le temps, ce constat vaut pour cette période.»
""",
    ),
    "Analyze": (
        """Current step: 1. Differences between groups

To be evaluated: for each condition by groups (confirmed_define.conditions_by_groups, with the column of the parallel
processes when they were confirmed), how the measure changes between its groups on the whole file, how large the
differences are and whether they are statistically significant.

Satisfied when the results contain, for each condition by groups, the measure compared between its groups with the
size of the differences and their significance. Groups that are the same units measured twice are compared as pairs.

In reading and for_person: the group where the measure is worst is where to look, not the cause; significant is not
important: a difference can be certain and too small to matter, or large and uncertain; both are said; a share
already takes into account how much each group produced.

Examples, from other cases
- results: r6, a summary of `wait_min` for each `doctor`, without a test. → missing: «Whether the differences of
  `wait_min` between the `doctor` groups are statistically significant, with their size and interval. The summary by
  group is done: do not ask for it again.»
- results: r14, line B 1.3 Nm lower than the others (interval 1.2 to 1.4), significant; line C 0.4 Nm higher than A,
  significant; r15, no significant difference between the `shift` groups. → done, established on r14, r15;
  for_person: «A linha B fica claramente abaixo, cerca de 1,3 Nm; a diferença entre A e C é real mas pequena. Entre
  os turnos não se vê diferença.»
""",
        """Current step: 2. Conditions by groups together

To be evaluated: whether the conditions by groups interact (the effect of one depends on another) or overlap. The
pairs to read are in the boxes: the column of the parallel processes with each other condition by groups; without
parallel processes, every pair. The application records this step as not applicable when fewer than two conditions by
groups were confirmed.

Satisfied when the results contain, for each pair, the measure read on the two conditions together, with their
interaction.

In reading and for_person: an average effect is not given for all groups when they behave differently; when two
conditions always come together, the data cannot tell them apart: that is a finding (partial), said plainly. Name
each condition by its own column: the effect of one is never given to the other.

Examples, from other cases
- results: r10, `thickness_mm` by `shift`; r11, by `line`, each on its own. → missing: «`thickness_mm` read on
  `shift` and `line` together. The separate comparisons are done.»
- results: r12, the night shift works almost only on line 2. → done, partial on r12; for_person: «El turno de noche
  da valores más bajos, pero trabaja casi solo en la línea 2: con estos datos no se puede saber si cuenta el turno o
  la línea.»
""",
        """Current step: 3. Shape of the relations

To be evaluated: the shape of the relation between the measure and each numeric condition
(confirmed_define.numeric_conditions), within each parallel process when they were confirmed. The application records
this step as not applicable when no numeric condition was confirmed or the measure is not a number.

Satisfied when the results contain, for each numeric condition, the relation with the measure shown in a way that
reveals its shape, for each parallel process when they were confirmed (divided by the column of the processes, which
gives the shape within each process). How much each condition weighs together with the others is read in step 4.

In reading and for_person: moving together is not causing; a relation is not stretched outside the observed range of
the condition; a relation seen on all the processes together may not hold within each: say what each process shows.

Examples, from other cases
- results: r15, only the correlation of `thickness_mm` with `oven_temp_c`. → missing: «The shape of the relation of
  `thickness_mm` with `oven_temp_c`, within each `line`. The correlation is done: do not ask for it again.»
- results: r16, `thickness_mm` against `oven_temp_c` divided by `line`: it falls in a straight line within each line.
  → done, established on r16; for_person: «Lo spessore cala quando sale `oven_temp_c`, in linea retta, in ogni linea.
  È un'associazione, non una prova di causa.»
""",
        """Current step: 4. Selection of the columns

To be evaluated: which conditions are associated with the measure when the others are taken into account. As soon as
this step became current, the application ran the multiple regression with forward selection on the measure and
every condition to examine: at each step the condition with the lowest p-value enters, if it is below the threshold
and every VIF of the model stays below 5 with it; it stops when no condition can enter. The p-value of a condition is
that of the partial F test of all its terms together, so a condition by groups is tested as a whole.

Satisfied when the results contain that result: declare it done on its reference (only that result satisfies this
step). If the analysis was refused, the application has already closed this step with the reason.

In reading and for_person: a condition that holds goes with the measure also when the others are taken into account;
the share of the variability each one adds says how much it weighs, and the application writes that order in the
delivery. A condition that overlaps with another cannot be told apart from it in these data: it adds nothing beyond
it, or together they would make both estimates unreliable; say that their effects cannot be separated. A condition
that does not hold has no support here, which is not proof that it has no effect. An association is not a cause.

Example, from another case
- results: r18, `supplier` enters first and adds most of the explained variability, `shift` second and adds little;
  `operator` overlaps with `supplier`; `batch_size` does not hold. → done, established on r18; for_person: «Der
  Lieferant hängt am stärksten mit dem Messwert zusammen, die Schicht nur wenig, auch wenn die anderen Spalten
  berücksichtigt werden. Den Bediener kann man in diesen Daten nicht vom Lieferanten trennen.»
""",
        """Current step: 5. Synthesis

To be evaluated: the answer to the person's question, within the goal of this DMAIC cycle (person and
confirmed_define: the question, the project question, the measure, the requirement, the person's hypothesis), with
what the work found and indications to go on from where it stopped.

You receive the work step by step (work), Measure then Analyze. For each step: its status; its results, each with
the reading of its tool and the lines written by the program, which are exact; and the text written by the model at
that step for the person, which may contain mistakes. Where that text says something the lines written by the program
do not say, or say otherwise, follow the lines. where_the_work_stopped says which steps were not completed and why,
and which phase of DMAIC comes next. The answer re-presents what the work says: every figure, comparison and finding
comes from it as written; you never compute, compare or infer a new one.

This step has no decision: you write reading, refs (the references of the results the answer rests on) and
for_person, which is the answer.

The application writes, next to your answer, three things from the register: the comparison of the measure with the
limits or the target, the reliability of the measure as confirmed in Define, and where to look first, in the order of
the share each condition adds in step 4. Your answer does not repeat them and never says them otherwise. A column is
named as it is: never give it a meaning the person did not give, and never give the effect of one column to another.

In for_person: each finding with its label: observed in the data; a supposition about why; checked, and under which
conditions; still uncertain. The conditions that did not hold in step 4 are said as «no association seen when the
others are taken into account», never «without effect»; for them a relation that does not go the same way over the
whole range (for instance worse at both ends) is not excluded, and you say so. Conditions that overlap are said as
effects that these data cannot separate. Steps that failed or were not applicable are said as such, with their
reason: a step not completed says nothing about the process; what it would have shown is not invented.

Then how to go on, from where the work stopped: for a step not completed, what result is still needed to complete
it, on which columns (in words, never a method); when Measure and Analyze are complete, the next phase of DMAIC: which
trial would check the suppositions that matter most, on what, and what to measure to see whether it worked.

Examples, from other cases
- refs r7, r14, r18; for_person: «Observed: the parts of line B are about 1.3 Nm lower in every shift. Supposition:
  its tool wears faster. Checked: the difference holds when the other conditions are taken into account. Uncertain:
  whether the operator matters, since operators and lines overlap. Next, in Improve: run line B for a week with a new
  tool and compare the torque with the other lines.»
- refs r3, r9, r11; for_person: «Observé : l'attente s'allonge quand il y a moins de personnel, dans les deux
  cabinets. Supposition : les rendez-vous ne sont pas répartis selon le personnel présent. Incertain : l'effet du jour
  de la semaine, que ces données ne séparent pas du personnel. La stabilité dans le temps n'a pas été évaluée : il
  manque encore la lecture de l'attente semaine après semaine, cabinet par cabinet. Ensuite : deux semaines avec des
  rendez-vous répartis selon le planning.»
"""
    ),
}

# The sentence of the chat and the form of the outcome of an exchange without analyses (PROMPT_GIUDICE_E_DOMANDE.md,
# «La chat nella Valutazione»).
OUTCOME_FORM = """You answered without running an analysis. Say which of these is the case.
  outcome (required): not_possible_in_this_step | already_done | asks_to_proceed
    asks_to_proceed: your answer proposed specific analyses on these data without running them (for example it
      asked whether to go ahead with them)
  reason (text): for not_possible_in_this_step, one sentence, in the user's language
  ref (text): for already_done, the reference of the result (r1, r2…) that answers the request
"""

CRITERIA = {"Measure": ("1. The data", "2. Distribution", "3. Stability", "4. Capability"),
            "Analyze": ("1. Differences between groups", "2. Conditions by groups together", "3. Shape of the relations",
                        "4. Selection of the columns", "5. Synthesis")}
LIMITS = {"Measure": 10, "Analyze": 12}  # the former exchanges per phase: now only the default before the first step
SPARE_REQUESTS = 2  # requests of a step beyond the analyses it needs: one after a refusal, one for another way
LINEAR_SELECTION = "multiple_regression_selection"  # the required step of Analyze (plan «registro e metodo», phase 3)
# a yes/no measure: the logistic selection instead (PIANO_CHI_QUADRO_E_LOGISTICA.md, phase 3: `fitting_selection`)
LOGISTIC_SELECTION = "logistic_regression_selection"
SELECTION_TOOLS = (LINEAR_SELECTION, LOGISTIC_SELECTION)
SELECTION = LINEAR_SELECTION  # kept for older tests: the logic reads `fitting_selection`
# Analyze 1 with a yes/no measure (phase 3, user decision): the tests for a numeric measure leave the menu and the
# chi-square test of independence comes in, before the test of two proportions, which stays for a pair of groups
NUMERIC_COMPARISONS = ("two_sample_ttest", "mann_whitney_test", "one_way_anova", "paired_ttest", "wilcoxon_test")
CHI_SQUARE = "chi_square_test_dataset"
TWO_PROPORTIONS = "two_proportion_test_dataset"
# The selection of the columns is the fourth step of Analyze (PIANO_ACCORTEZZE.md, decision 2 of 9 December 2026): the
# steps before it read every confirmed condition, and nothing is chosen from its result.
DIFFERENCES_CRITERION = CRITERIA["Analyze"].index("1. Differences between groups")
TOGETHER_CRITERION = CRITERIA["Analyze"].index("2. Conditions by groups together")
SHAPE_CRITERION = CRITERIA["Analyze"].index("3. Shape of the relations")
SELECTION_CRITERION = CRITERIA["Analyze"].index("4. Selection of the columns")
SYNTHESIS_CRITERION = CRITERIA["Analyze"].index("5. Synthesis")
STABILITY_CRITERION = CRITERIA["Measure"].index("3. Stability")

# Each criterion is a step with its own analyses, from the method of the phase and never from the words of a message
# (user decision of 9 December 2026): the chat has exactly these; no service tool, no report, download or dataset
# action. Neither the judge nor the asker sees them: the asker asks in words and the chat chooses (user decisions of 10
# December 2026). Analyze, third version: the differences between groups have the summaries and charts by group of the
# old stratification (without the chart over periods: the comparison between periods left Analyze) and the tests of
# the old significance step; the shape of the relations has the scatter chart and the simple regression (a
# correlation does not show a shape); the selection has only the analysis the application runs, the synthesis none.
CRITERION_TOOLS = {
    "Measure": (
        ("data_quality_profile", "numeric_summary", "categorical_summary", "iqr_outliers"),
        ("histogram_chart", "boxplot_chart", "bar_chart", "numeric_summary", "categorical_summary",
         "grouped_numeric_summary", "normality_shapiro", "normality_anderson", "iqr_outliers", "line_chart"),
        ("imr_chart", "xbar_r_chart", "p_chart", "c_chart"),
        ("normal_capability", "one_sample_ttest", "one_proportion_test_dataset", "pareto_analysis", "numeric_summary",
         "normality_shapiro", "normality_anderson")),
    "Analyze": (
        ("grouped_numeric_summary", "boxplot_chart", "bar_chart", "pareto_analysis", "two_sample_ttest",
         "mann_whitney_test", "one_way_anova", "paired_ttest", "wilcoxon_test", "two_proportion_test_dataset",
         "normality_shapiro", "normality_anderson"),
        ("grouped_numeric_summary", "two_way_anova", "boxplot_chart", "bar_chart", "categorical_summary"),
        ("scatter_chart", "simple_linear_regression"),
        (LINEAR_SELECTION,),
        ()),
}


# The texts of the steps that read a yes/no measure with other analyses (PIANO_CHI_QUADRO_E_LOGISTICA.md, phase 3):
# they take the place of the step's text only for a yes/no measure; a numeric measure reads the texts above.
JUDGE_TEXT_YES_NO = {
    ("Analyze", DIFFERENCES_CRITERION): """Current step: 1. Differences between groups

To be evaluated: for each condition by groups (confirmed_define.conditions_by_groups, with the column of the parallel
processes when they were confirmed), how the share of the value that counts changes among all its groups on the whole
file, how strong the association is and whether it is statistically significant.

Satisfied when the results contain, for each condition by groups, the share of the value that counts compared among
all its groups, with the strength of the association and its significance; with two groups, the comparison of the two
shares is the same. A comparison of two groups out of more does not compare all of them.

In reading and for_person: a significant association says that the share changes among the groups, not which group
nor why: the share of each group and the cells that weigh most say where; the group where the share is worst is where
to look, not the cause; significant is not important: the strength of the association says how much the share
changes; a share already takes into account how much each group produced.

Examples, from other cases
- results: r6, the share of late invoices (`late`) for each `desk`, without a test. → missing: «Whether the share of
  late invoices changes among all the `desk` groups, with the strength and the significance of the association. The
  shares by group are done: do not ask for them again.»
- results: r14, the share of returned orders (`returned`) changes among the `carrier` groups, a weak but significant
  association, most from carrier C, with 9% against about 4% of the others; r15, no significant association with
  `weekday`. → done, established on r14, r15; for_person: «Die Rücksendungen hängen vom Spediteur ab, vor allem von
  C mit etwa 9% gegen rund 4% bei den anderen; der Zusammenhang ist schwach, aber sicher. Mit dem Wochentag sieht man
  keinen Zusammenhang.»
""",
    ("Analyze", SELECTION_CRITERION): """Current step: 4. Selection of the columns

To be evaluated: which conditions are associated with the measure when the others are taken into account. As soon as
this step became current, the application ran the logistic regression with forward selection on the measure (the
value that counts against the other) and every condition to examine: at each step the condition with the lowest
p-value enters, if it is below the threshold and every VIF of the model stays below 5 with it; it stops when no
condition can enter. The p-value of a condition is that of the likelihood-ratio test of all its terms together, so a
condition by groups is tested as a whole.

Satisfied when the results contain that result: declare it done on its reference (only that result satisfies this
step). If the analysis was refused, the application has already closed this step with the reason.

In reading and for_person: a condition that holds goes with the measure also when the others are taken into account;
the share of the deviance each one explains (McFadden R² added) says how much it weighs, and the application writes
that order in the delivery. An odds ratio says how many times the odds of the value that counts multiply for one unit
more of a numeric condition, or for a group against the reference group, with the other conditions of the model held
fixed: odds are not probabilities, so never write that something is a number of times more likely. A condition that
overlaps with another cannot be told apart from it in these data: it adds nothing beyond it, or together they would
make both estimates unreliable; say that their effects cannot be separated. A condition that does not hold has no
support here, which is not proof that it has no effect. An association is not a cause.

Example, from another case
- results: r18, `supplier` enters first and explains most of the deviance, `oven_temp` second and explains little,
  with an odds ratio of 1.08 for each degree more; `operator` overlaps with `supplier`; `batch_size` does not hold. →
  done, established on r18; for_person: «Le fournisseur est le plus lié aux pièces rebutées, la température du four un
  peu: chaque degré de plus multiplie les chances de rebut par environ 1,08, les autres colonnes restant égales.
  L'opérateur ne peut pas être séparé du fournisseur dans ces données.»
""",
}
ASK_TEXT_YES_NO = {
    ("Analyze", DIFFERENCES_CRITERION): """Current step: 1. Differences between groups

To be evaluated: for each condition by groups (confirmed_define.conditions_by_groups, with the column of the parallel
processes when they were confirmed), how the share of the value that counts changes among all its groups on the whole
file, how strong the association is and whether it is statistically significant.

Examples of questions, from other cases
- «Does the share of late invoices (`late`) change among all the `desk` groups? How strong is the association, and is
  it statistically significant?»
- «La quota di ordini resi (`returned`) cambia fra tutti i `carrier`? Quanto è forte il legame, ed è statisticamente
  significativo?»
""",
}


def fitting_selection(chain) -> str:
    """The selection of the columns that fits the confirmed measure (phase 3): the logistic one for a yes/no measure,
    the linear one otherwise."""
    return LOGISTIC_SELECTION if _measure_kind(chain) == "yes_no" else LINEAR_SELECTION


def criterion_tools(chain, phase: str, index: int) -> list[str]:
    """The analyses of a step for the confirmed Define: the control chart that fits it in Measure 3; with a yes/no
    measure, the chi-square test in place of the tests for numbers in Analyze 1 and the logistic selection in
    Analyze 4. A numeric measure has the lists of `CRITERION_TOOLS`."""
    tools = list(CRITERION_TOOLS[phase][index])
    if phase == "Measure" and index == STABILITY_CRITERION:
        # the control chart that fits the confirmed Define, and no other (user decision of 9 December 2026): the
        # kind of measure and the confirmed rational subgroups decide it, as the general rule of the charts
        fitting = _fitting_chart(chain)
        return [name for name in tools if name not in TIME_CHARTS or name == fitting]
    if phase == "Analyze" and index == SELECTION_CRITERION:
        return [fitting_selection(chain)]
    if phase == "Analyze" and index == DIFFERENCES_CRITERION and _measure_kind(chain) == "yes_no":
        tools = [name for name in tools if name not in NUMERIC_COMPARISONS]
        at = tools.index(TWO_PROPORTIONS) if TWO_PROPORTIONS in tools else len(tools)
        return tools[:at] + [CHI_SQUARE] + tools[at:]
    return tools


DEFINE_GUIDANCE = """confirmed_define: what the person confirmed in Define, the only source of these items. The
application makes the tools respect them and refuses, with the reason, a call that does not.
- measure: the column every analysis of the measure reads.
- measure_reliability: whether the person confirmed in Define that the measure can be trusted, that is the measuring
  system (instrument and method), never whether the data are complete or represent the production; «not verified»
  means that nobody checked it: never say that the measure is reliable.
- requirement: the target value, the specification limits, or the desired value of a measure by categories. When it
  says that none was confirmed, there is no requirement: Measure describes the starting situation, Analyze looks for
  the associations, and nothing you write speaks of a target or of limits.
- time_order: the order of the charts over time: its column, a period column the application made from it, or the
  order of the rows. reference_period, when present, is the period the charts over time of a share are made on; its
  source says whether the person chose it in Define. When none was confirmed, no chart over time can be made: the
  behaviour in time is not assessable, and you say so.
- parallel_processes: when confirmed, the column of the processes and its values: each process is read on its own.
  The analyses that cannot divide by group (the charts over time and those that receive the specification limits)
  are run by the application once for each process, their results titled with the measure and the process. When none
  was confirmed, the rows form one process.
- conditions_by_groups and numeric_conditions: the columns Analyze examines together with the measure, read by groups
  or as numbers.
- persons_hypothesis: a supposition of the person, to check with the data in Analyze, never a fact.
- facts_computed_by_python: counts and shares the application computed from the file at the confirmation. When you
  speak of these quantities, use these numbers and no others."""

STREAMS_TEXT = """Processes running side by side were confirmed (confirmed_define.parallel_processes): each is read on
its own, because put together they hide each other; the application runs the charts over time and the analyses against
the specification limits once for each process; in the summary they are not judged together."""

RESULT_CHARS = 12000  # above it the largest tables of a result are named in `left_out` (measured: fase3_misure)
MAX_GROUP_LEVELS = 10
REQUEST_CHARS = 160  # a request is remembered by its first words: enough to see a repetition
REASON_CHARS = 240
NEEDS_REFS = ("established", "partial")
SILENT = "the assistant did not answer"
SOURCE = "_source"  # what Python keeps of a result besides what the conductor reads: never sent
READING = ("Always, one to three sentences: which results required by «Satisfied when» exist, citing their references, "
           "and which do not.")
DECISION = "done: the required results exist, all or some (see state); missing: a required result does not exist yet."
DONE_ONLY = "done: the required result exists."
SYNTHESIS_REFS = "The references (r1, r2…) of the results the answer rests on."
SYNTHESIS_FOR_PERSON = ("The answer to the person's question, in plain words, in the language of the person's "
                        "question; without the comparisons with the limits or the target, the reliability of the "
                        "measure and the order of where to look first, which the application writes next to it.")
SYNTHESIS_STATE = "answered"  # the synthesis has no decision: once its references are in the register it is accepted
STATE = ("For done: established (every box is true) or partial (every box that is not true was refused, with its "
         "reason).")
REFS = ("For done: the references (r1, r2…) of the results that support it, also of earlier steps when they serve.")
FOR_PERSON = ("For done: what this step means for the person's question, in plain words, in the language of the "
              "person's question.")
MISSING = ("For missing: only results that do not exist yet: what must be evaluated, on which columns, for which "
           "processes; never a method, an analysis or a tool. Also what not to ask again.")
QUESTION = ("One message to the assistant, in the language of the person's question: what you want to know and on "
            "which columns; never how: no analysis, chart, test, index or tool named.")
COLUMNS = "The columns of the file the question is about, written as they are in the file."
# What came of a message to the chat (PROMPT_GIUDICE_E_DOMANDE.md, second version, «Come gira uno scambio»): one of
# five outcomes. Analyses run (a proposal of analyses run by the application counts as analyses); analyses refused by
# the application, with its reason; too many analyses in one question, with the number; and, when the chat answered
# without running analyses, what it said in the outcome form: not possible in this step, with its reason, or already
# done, with a reference of the register. An invalid form, or a reference not in the register: no analysis was run.
ANALYSES, REFUSED, TOO_MANY = "analyses", "refused by the application", "too many analyses"
NOT_POSSIBLE_HERE, DONE_BEFORE, TEXT_ONLY = "not possible in this step", "already done", "no analysis was run"
OUTCOME_NOT_POSSIBLE, OUTCOME_DONE, OUTCOME_PROCEED = "not_possible_in_this_step", "already_done", "asks_to_proceed"
ASKS_TO_PROCEED = "asks whether to go ahead"
NO_ANSWER = "no answer"
FAILED = "failed"  # a step whose requests ran out without being done: never «impossible»
INCOMPLETE = "incomplete"  # a step whose requests ran out with part of its results: what exists and what is missing
NOT_RUN_REASON = "the assessment ended before it was run"
NO_TOOL_ATTEMPTS = 2  # declarations a step without analyses may get (the answer of Analyze): no exchange used
INVALID_IN_A_ROW = 2  # answers in a row without a usable move that stop the assessment as an error of the application
FAILED_STATE = "not done: stopped by an error of the application"
FAILED_REASON = "stopped by an error of the application"


def _text(value):
    """A text field of the form: an empty value is an empty text, not a rejection."""
    return "" if value is None else value


def _names(value):
    """A list field of the form: one name alone is a list of one, an empty value an empty list."""
    if value is None:
        return []
    return [value] if isinstance(value, str) else value


class _Form(BaseModel):
    """An answer of the judge or of the asker as a tolerant form: a field it does not have is ignored and its name kept
    in `ignored`, never a rejection; whether the fields of the answer are there is checked by the application
    (`missing`)."""
    model_config = ConfigDict(extra="ignore")
    _ignored: list[str] = PrivateAttr(default_factory=list)

    @model_validator(mode="wrap")
    @classmethod
    def _keep_ignored(cls, data, handler):
        turn = handler(data)
        if isinstance(data, dict):
            turn._ignored = [str(name) for name in data if name not in cls.model_fields]
        return turn

    @property
    def ignored(self) -> list[str]:
        return list(self._ignored)


class _Judged(_Form):
    """The texts and the references of a judgement: an empty value is an empty text or list, not a rejection."""

    @field_validator("reading", "for_person", "missing", mode="before", check_fields=False)
    @classmethod
    def _texts(cls, value):
        return _text(value)

    @field_validator("refs", mode="before", check_fields=False)
    @classmethod
    def _refs(cls, value):
        return _names(value)


class Judgement(_Judged):
    """The judge on a step with questions: the step is done, or something is still missing."""
    reading: str = Field(description=READING)
    decision: Literal["done", "missing"] = Field(description=DECISION)
    state: Literal["established", "partial"] | None = Field(default=None, description=STATE)
    refs: list[str] = Field(default_factory=list, description=REFS)
    for_person: str = Field(default="", description=FOR_PERSON)
    missing: str = Field(default="", description=MISSING)


class DoneJudgement(_Judged):
    """The judge on a step without questions (the columns together after the selection, the answer): only done."""
    reading: str = Field(description=READING)
    decision: Literal["done"] = Field(description=DONE_ONLY)
    state: Literal["established", "partial"] | None = Field(default=None, description=STATE)
    refs: list[str] = Field(default_factory=list, description=REFS)
    for_person: str = Field(default="", description=FOR_PERSON)


class SynthesisJudgement(_Judged):
    """The judge on the synthesis (Analyze 5, PROMPT_GIUDICE_E_DOMANDE.md third version): no decision, only the
    reading, the references and the answer for the person; a field it does not have is ignored. Accepted once its
    references are in the register."""
    reading: str = Field(description=READING)
    refs: list[str] = Field(default_factory=list, description=SYNTHESIS_REFS)
    for_person: str = Field(default="", description=SYNTHESIS_FOR_PERSON)


class Question(_Form):
    """The asker: one question in words to the assistant and the columns it is about. It has no done."""
    question: str = Field(description=QUESTION)
    columns: list[str] = Field(default_factory=list, description=COLUMNS)

    @field_validator("question", mode="before")
    @classmethod
    def _question(cls, value):
        return _text(value)

    @field_validator("columns", mode="before")
    @classmethod
    def _column_names(cls, value):
        return _names(value)


class ExchangeOutcome(BaseModel):
    """The outcome form the chat fills when it answered a question of the assessment without running an analysis
    (`OUTCOME_FORM`): a field it does not have is ignored; the outcome is required, the reference is checked by the
    application in the register."""
    model_config = ConfigDict(extra="ignore")
    outcome: Literal["not_possible_in_this_step", "already_done", "asks_to_proceed"] = Field(
        description="Required: not_possible_in_this_step, already_done or asks_to_proceed.")
    reason: str = Field(default="", description="For not_possible_in_this_step, one sentence, in the user's language.")
    ref: str = Field(default="", description=("For already_done, the reference of the result (r1, r2…) that answers "
                                              "the request."))

    @field_validator("reason", "ref", mode="before")
    @classmethod
    def _texts(cls, value):
        return "" if value is None else str(value)


def judgement_schema(writable: bool, synthesis: bool = False) -> type[_Form]:
    """The judge's form of this call: done or missing on a step with questions, only done on a step without, no
    decision on the synthesis. Named «Judgement» for the recordings. The references are checked by the application
    (`Chain.judge`)."""
    base = SynthesisJudgement if synthesis else Judgement if writable else DoneJudgement
    return create_model("Judgement", __base__=base)


def missing(turn) -> str:
    """What makes an answer unusable, or an empty text: a question without its text; a judgement without its reading,
    a done without its state or its text for the person, a missing without the text of what is missing."""
    if isinstance(turn, Question):
        return "" if turn.question.strip() else "a question needs its text"
    lacking = [] if turn.reading.strip() else ["the reading"]
    if isinstance(turn, SynthesisJudgement):
        lacking += [] if turn.for_person.strip() else ["for_person"]
        return f"the synthesis needs {' and '.join(lacking)}" if lacking else ""
    if turn.decision == "done":
        lacking += [name for name, absent in (("the state", turn.state is None),
                                              ("for_person", not turn.for_person.strip())) if absent]
    elif not turn.missing.strip():
        lacking.append("the text of what is missing")
    return f"a judgement «{turn.decision}» needs {' and '.join(lacking)}" if lacking else ""


def _first_sentence(text) -> str:
    """The first sentence of a result's finding: what the line of a result says it found."""
    text = " ".join(str(text or "").split())
    end = re.search(r"(?<=[.!?])\s", text)
    return text[:end.start()] if end else text


def request_text(question: str, columns) -> str:
    """The message to the assistant, composed by the application: the conductor's question, then one line with the
    columns it named that are in the file."""
    return question.strip() + ("\n" + ", ".join(f"`{c}`" for c in columns) if columns else "")


def _days(sheet, data):
    order = sheet.order_col
    if order and pd.api.types.is_datetime64_any_dtype(data[order]):
        return data[order].dropna().dt.normalize()
    return None


def conditions(sheet, data) -> dict[str, list[str]]:
    """The conditions to examine of the sheet, split by `by_groups` into those read by groups and the numeric ones."""
    names = [name for name in sheet.role_columns("cause") if data is not None and name in data.columns]
    grouped = [name for name in names if by_groups(sheet, data, name)]
    return {"by_groups": grouped, "numeric": [name for name in names if name not in grouped]}


def define(sheet, original_question: str, project_question: str | None = None, *, streams=None, facts=None,
           periods=(), data=None, default_period=False) -> dict:
    """The final Define choices and the person's words linked to the confirmed measurement: the four confirmed items
    (measure, requirement, time order, parallel processes, each said «none confirmed» when missing), the conditions to
    examine by groups and numeric, the person's hypothesis and the facts Python computed (PIANO_COLLOQUIO_CONFERME §3).
    The parallel processes are the column of the processes and its values: the column of the measure the application
    made for each process stays internal (PROMPT_GIUDICE_E_DOMANDE.md, second version)."""
    streams = streams or {}
    split = conditions(sheet, data)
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

    if sheet.desired_of:
        measure["made_by_the_application_from"] = sheet.desired_of

    view = {"provenance": "Statistical Assessment Define sheet confirmed by the person",
            "original_question": original_question,
            "project_question": sheet.project_question or project_question or original_question,
            "measure": measure, "measure_reliability": RELIABILITY_VIEW.get(sheet.reliability, sheet.reliability),
            "effect": sheet.effect, "population": sheet.population, "requirement": requirement(sheet), "time_order": time_order(sheet, periods, default_period),
            "parallel_processes": ({"column": sheet.stream_col, "values": list(streams),
                                    "counted": STREAMS_COUNTED.format(k=len(streams), col=sheet.stream_col,
                                                                      fit=max(1, 5 // len(streams)))}
                                   if streams else "none confirmed: the rows form one process"),
            "conditions_by_groups": split["by_groups"], "numeric_conditions": split["numeric"],
            "rational_subgroups": sheet.role_columns("subgroup")}
    if sheet.cause_text or sheet.cause_col:
        view["persons_hypothesis"] = {"words": sheet.cause_text, "status": "hypothesis to verify, not a fact",
                                      "column": sheet.cause_col or "no column of the file records it"}
    if facts:
        view["facts_computed_by_python"] = facts
    fields = {"pairs": dict(zip(("before", "after"), sheet.pairs)) if sheet.pairs else None,
              "target_in_persons_words": person_words(sheet.target, sheet.messages) if sheet.target else None}
    view.update({key: value for key, value in fields.items() if value})
    if sheet.comparison_col:
        comparison = {"column": sheet.comparison_col, "group_expected_worse": sheet.worse_group,
                      "comparison_group": sheet.other_group}
        view["comparison"] = {key: value for key, value in comparison.items() if value is not None}
    return json_safe(view)


# What the chat, the judge and the asker read next to the parallel processes (ANALISI_PROVA_ACCORTEZZE.md, P1): the
# application divides some analyses by process, and the limit of five analyses of one question counts them divided.
STREAMS_COUNTED = ("the charts over time and the capability on the measure are run by the application once for each of "
                   "the {k} values of `{col}`: in the limit of five analyses of one question each of them counts {k} "
                   "times, so one question holds at most {fit} of them.")


# The reliability of the measure as the person confirmed it in the box (`Sheet.reliability`): «inadequate» stops the
# work before Measure, so the chain sees only the other two (PIANO_ACCORTEZZE.md, step D).
RELIABILITY_VIEW = {"adequate": "confirmed by the person as adequate",
                    "not_verified": "not verified: the person did not confirm that the measure can be trusted"}


def requirement(sheet) -> dict | str:
    """The requirement confirmed in Define: target value, specification limits, desired value; or that none was."""
    out = {}
    if sheet.reference_value is not None:
        out["target_value"] = {"value": sheet.reference_value, "source": "value confirmed by the person"}
        if sheet.expected_side:
            out["target_value"]["expected_side"] = sheet.expected_side
    limits = {side: {"value": value, "source": "dataset column", "column": source} if source
              else {"value": value, "source": "value confirmed by the person"}
              for side, value, source in zip(("lower", "upper"), sheet.specs or (None, None), sheet.spec_columns)
              if value is not None}
    if limits:
        out["specification_limits"] = limits
    if sheet.desired is not None:
        out["desired_value"] = {"value": sheet.desired, "column": sheet.desired_of or sheet.measure_col,
                                "counted_value_of_the_measure": sheet.event}
    return out or "none confirmed: no target value, no specification limits, no desired value"


PERIOD_SOURCES = {False: "chosen by the person in Define",
                  True: "not indicated in Define: the day is used"}  # the source of the reference period


def time_order(sheet, periods=(), default_period=False) -> dict | str:
    """The confirmed time order. With a reference period (PIANO_PERIODO_DI_RIFERIMENTO): its column only, with its
    source: chosen by the person in the box, or the day Python used when the menu was left empty (`default_period`,
    correction of 11 December 2026); otherwise every period column the application made from the order."""
    if sheet.order_col and getattr(sheet, "period", None):
        return {"column": sheet.order_col,
                "reference_period": {"column": periods[0] if periods else sheet.order_col,
                                     "source": PERIOD_SOURCES[bool(default_period)]}}
    if sheet.order_col:
        return {"column": sheet.order_col, "period_columns_made_from_it": list(periods)}
    if sheet.row_order:
        return "the rows of the file, confirmed by the person as already in time order"
    return ("none confirmed: no chart over time can be made, and the behaviour in time is not assessable with these "
            "data")


SAMPLES_NOTE = ("A chart of a share puts one point per sample of several units: its order is a period column, never the "
                "time of each unit. A period fits when it gives about 20-25 samples or more, to estimate the limits, "
                "and samples large enough that most of them contain counted units, so that one sample can show a "
                "change.")


def sample_sizes(data, measure: str, columns, streams: dict, event=None) -> dict:
    """For each column of the time order (the confirmed one and the period columns made from it) and each process
    (its internal column of the measure; the measure, as None, without processes): the samples its values make of the
    rows with a value of the measure: how many, their rows (fewest, most, median) and, with `event` (a measure of good
    and bad units), the average number of rows with the value that counts in a sample. Plain counts: nothing chosen."""
    out = {}
    targets = {value: column for value, column in streams.items()} if streams else {None: measure}
    for order in columns:
        if order not in data.columns:
            continue
        out[order] = {}
        for process, column in targets.items():
            if column not in data.columns:
                continue
            rows = data[column].notna() & data[order].notna()
            sizes = data.loc[rows, order].value_counts()
            if sizes.empty:
                continue
            item = {"samples": int(len(sizes)), "min_rows": int(sizes.min()), "max_rows": int(sizes.max()),
                    "median_rows": float(sizes.median())}
            if event is not None:
                item["counted"] = float((data.loc[rows, column] == event).sum()) / len(sizes)
            out[order][process] = item
    return out


def _two_digits(value: float) -> str:
    """A number with two significant digits («0.6», «4.0», «18»)."""
    if not value:
        return "0"
    rounded = round(value, 1 - int(math.floor(math.log10(abs(value)))))
    return str(int(rounded)) if abs(rounded) >= 10 else str(rounded)


def _span(values, form=str) -> str:
    low, high = min(values), max(values)
    return form(low) if form(low) == form(high) else f"{form(low)}-{form(high)}"


def samples_view(chain) -> dict:
    """The samples of each column of the time order in one line, as ranges over the processes; a column whose
    samples are mostly one row says only its rows per sample."""
    per = f" per {chain.confirmed.stream_col}" if chain.confirmed.streams else ""
    view = {}
    for order, by_process in chain.samples.items():
        items = list(by_process.values())
        if not items:
            continue
        rows = _span([i['min_rows'] for i in items] + [i['max_rows'] for i in items])
        if all(i["median_rows"] <= 1 for i in items):  # most samples are one unit: the samples are the units
            view[order] = f"{rows} rows per sample"
            continue
        text = (f"{_span([i['samples'] for i in items])} samples{per}; "
                f"{rows} rows each")
        if all("counted" in i for i in items):
            text += f"; on average {_span([i['counted'] for i in items], _two_digits)} counted units per sample"
        view[order] = text
    return view


def _pct(part: int, whole: int) -> float | None:
    return round(100 * part / whole, 2) if whole else None


def _counts(values, specs, event) -> dict | None:
    """Counts of one set of rows of the measure: against the limits for numbers, of the value that counts for a 0/1
    measure. Plain pandas counts on the confirmed items: Python keeps the numbers, the conductor reads them."""
    present = values.dropna()
    lower, upper = specs
    if lower is not None or upper is not None:
        if not pd.api.types.is_numeric_dtype(present) or pd.api.types.is_bool_dtype(present):
            return None
        present = present[present.abs() != float("inf")]  # like the registered tools: only finite values count
        out = {"values": int(len(present)), "not_counted_empty_or_infinite": int(len(values) - len(present))}
        below = int((present < lower).sum()) if lower is not None else 0
        above = int((present > upper).sum()) if upper is not None else 0
        if lower is not None:
            out.update(lower_limit=lower, below_lower_limit=below)
        if upper is not None:
            out.update(upper_limit=upper, above_upper_limit=above)
        outside = below + above
        return {**out, "outside_the_limits": outside, "share_outside_pct": _pct(outside, len(present))}
    if event is not None:
        hits = int((present == event).sum())
        return {"rows_with_a_value": int(len(present)), "empty": int(values.isna().sum()),
                "value_that_counts": event, "rows_with_the_value_that_counts": hits,
                "share_pct": _pct(hits, len(present))}
    return None


def python_facts(sheet, data, streams=None) -> dict:
    """The facts Python computes at the confirmation (PIANO_COLLOQUIO_CONFERME §3): counts against the confirmed
    limits, or the share of the value that counts, on the whole file and on each confirmed parallel process."""
    measure = sheet.measure_col
    if not measure or measure not in data.columns:
        return {}
    specs, event = sheet.specs or (None, None), sheet.event if sheet.measure_type == "yes_no" else None
    whole = _counts(data[measure], specs, event)
    if whole is None:
        return {}
    facts = {"whole_file": {"column": measure, **whole}}
    if streams and sheet.stream_col in data.columns:  # on the rows of each process: elsewhere its column is empty
        # the column named is the measure: the column the application made for each process stays internal
        process = data[sheet.stream_col].map(lambda v: v.item() if hasattr(v, "item") else v)
        facts["by_process"] = {str(value): {"column": measure,
                                            **(_counts(data.loc[process == value, column], specs, event) or {})}
                               for value, column in streams.items() if column in data.columns}
    return json_safe(facts)


def data_state(sheet, data) -> str:
    """Criterion 1 of Measure, read from the confirmed measure, groups and time order."""
    name = sheet.measure_col
    values = data[name]
    groups = dict.fromkeys([sheet.comparison_col, sheet.stream_col, *sheet.role_columns("subgroup"),
                            *(col for col in sheet.role_columns("cause") if by_groups(sheet, data, col))])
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


def _table_size(table) -> tuple[int, list]:
    """Rows and columns of a table as `_result_for_model` gives it: a list of rows, or the compact form."""
    if isinstance(table, dict):
        return len(table.get("rows") or []), list(table.get("columns") or [])
    rows = table if isinstance(table, list) else []
    return len(rows), list(rows[0]) if rows and isinstance(rows[0], dict) else []


def _fitted(item: dict, whole: dict) -> dict:
    """The result within `RESULT_CHARS`: its largest tables first are named in `left_out`, with their size, instead of
    shown. The whole-table summaries, the reading and the key values always stay: nothing is left out in silence. The
    limit grows by the length of the signals sentence of a control chart (correction of 11 December 2026: limits follow
    content), so a chart keeps the tables it kept before that sentence existed."""
    from src.agent.tools.spc_tools import signals_length

    tables, left = dict(item.get("tables") or {}), []
    limit = RESULT_CHARS + signals_length(item.get("found") or "")
    def size():
        return len(json.dumps({**item, "tables": tables, "left_out": left}, ensure_ascii=False, default=str))
    while tables and size() > limit:
        name = max(tables, key=lambda key: len(json.dumps(tables[key], ensure_ascii=False, default=str)))
        rows, columns = _table_size(tables.pop(name))
        total = (whole.get(name) or {}).get("rows_total", rows)
        left.append({"table": name, "rows": total, "columns": columns, "why": "too large for this input"})
    return {**item, "tables": tables, **({"left_out": left} if left else {})}


def _read_columns(cap, arguments: dict, scope) -> list[str]:
    """The column names a call reads: its column parameters and its column selection."""
    names = [*(scope or [])]
    for spec in cap.parameters:
        value = arguments.get(spec.name)
        if "column" in spec.kind and value is not None:
            names += [value] if isinstance(value, str) else [v for v in value if isinstance(v, str)]
    return list(dict.fromkeys(names))


def found(work: dict, confirmed: ConfirmedDefine | None = None) -> list[dict]:
    """Every validated result of an exchange as the conductor reads it: the reading, the key values, the tables the
    chat model receives, the summary computed on the whole of each table shown in part (`whole_table`), the warnings.
    With `confirmed`, an internal column of a parallel process is written as its readable title in what the models
    read (`ConfirmedDefine.conceal`). `SOURCE` keeps for Python what the call read; `record` takes it out."""
    from src.agent.conversation import _describe, _result_for_model, get_capability

    items = []
    artifacts = work.get("artifact_ids", {})
    for evidence in work.get("evidence", []):
        cap = get_capability(evidence["capability_id"])
        result = _result_for_model(evidence["result"])
        # a result on one parallel process is named with the measure and the process, never its internal column
        args = _describe(cap, evidence.get("shown_arguments", evidence["arguments"]), evidence.get("scope_columns"))
        whole = result.get("whole_table") or {}
        table = evidence.get("summary_table")  # a result on a summary table names it (PIANO_COLLOQUIO_CONFERME §3)
        item = {"analysis": cap.name + (f" ({args})" if args else "")
                + (f", on the summary table {table}, not on the rows of the file" if table else ""),
                "found": result.get("deterministic_interpretation"), "key_metrics": result.get("key_metrics"),
                "tables": result.get("aggregate_tables_preview"),
                **({"whole_table": whole, "preview_note": result.get("preview_note")} if whole else {}),
                "warnings": [*result.get("warnings", []), *result.get("limitations", [])]}
        item = json.loads(json.dumps(_fitted(item, whole), ensure_ascii=False, default=str))
        if confirmed is not None:
            item = confirmed.conceal(item)
        source = {"capability": cap.id, "arguments": evidence["arguments"],
                  "columns": _read_columns(cap, evidence["arguments"], evidence.get("scope_columns")),
                  "artifact": artifacts.get(evidence.get("step_id"))}
        if cap.id in SELECTION_TOOLS:
            tables = evidence["result"].get("tables_as_records") or {}
            # the logistic selection writes its readings with spaces («does not hold»), the linear with underscores:
            # one form for every reader of the register
            candidates = [{**row, "reading": str(row.get("reading") or "").replace(" ", "_")}
                          for row in tables.get("candidates") or []]
            kept = {"key_metrics": evidence["result"].get("key_metrics") or {}, "candidates": candidates,
                    "steps": tables.get("steps") or [], "capability": cap.id}
            if cap.id == LOGISTIC_SELECTION:  # the odds ratios of the chosen model, for the final text
                kept.update(coefficients=tables.get("coefficients") or [], encoding=tables.get("encoding") or [])
            source["selection"] = json_safe(kept)
        items.append({**item, SOURCE: source})
    return items


def named(step, confirmed: ConfirmedDefine | None = None) -> str:
    from src.agent.conversation import _describe, get_capability

    cap = get_capability(step.capability_id)
    args = _describe(cap, confirmed.readable(step.variables) if confirmed is not None else step.variables,
                     step.scope_columns)
    return cap.name + (f" ({args})" if args else "")


def _short(text: str, size: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= size else text[:size - 1].rstrip() + "…"


PRESET = "not applicable"  # a criterion the confirmed Define rules out: closed at the start, never current
NO_ORDER_STATE = ("not applicable: no time order was confirmed in Define, so no chart over time can be "
                  "made and the behaviour in time is not assessable with these data")
NO_REQUIREMENT_STATE = ("not applicable: no requirement was confirmed in Define (no target value, no "
                        "specification limits, no desired value), so the performance cannot be compared with one")
NO_GROUPS_STATE = ("not applicable: Define confirmed no condition to examine read by groups, so there are no "
                   "groups between which to compare the measure")
NO_TOGETHER_STATE = ("not applicable: Define confirmed fewer than two conditions to examine read by "
                     "groups, so no conditions by groups can be read together")
NO_NUMERIC_STATE = ("not applicable: Define confirmed no numeric condition to examine besides the "
                    "measure, so there is no relation with a numeric condition to read")
NO_NUMBER_STATE = ("not applicable: the measure confirmed in Define is not a number, so the shape of its relation "
                   "with a numeric condition cannot be drawn")


def by_groups(sheet, data, name: str) -> bool:
    """A condition read by groups: the reading the person confirmed, a column that is not numeric, or a numeric column
    with two values (the groups of `data_state`)."""
    column = sheet.columns.get(name)
    return ((column is not None and column.reading == "groups") or not pd.api.types.is_numeric_dtype(data[name])
            or data[name].nunique() == 2)


def grouped_conditions(sheet, data, causes: list[str], streams=None) -> list[str]:
    """The conditions Analyze reads by groups: those of the sheet, then the column of the parallel processes and the
    person's comparison column."""
    grouped = [name for name in causes if by_groups(sheet, data, name)]
    return grouped + [name for name in dict.fromkeys([sheet.stream_col if streams else None, sheet.comparison_col])
                      if name and name in data.columns and name not in grouped]


def analyze_start(sheet, data, causes: list[str], ordered: bool, streams=None) -> list[str | None]:
    """The criteria of Analyze the confirmed Define rules out, closed as not applicable with the reason; the others
    open. The column of the parallel processes and the person's comparison column are read by groups too. The
    selection (4) and the synthesis (5) are never closed here: the selection is closed by the application only when
    its tool refuses it (`check_selection`)."""
    grouped = grouped_conditions(sheet, data, causes, streams)
    numeric = [name for name in causes if not by_groups(sheet, data, name)]
    measure = sheet.measure_col
    number = (sheet.measure_type != "yes_no" and measure in data.columns
              and pd.api.types.is_numeric_dtype(data[measure]) and not pd.api.types.is_bool_dtype(data[measure]))
    states = [None] * len(CRITERIA["Analyze"])
    for index, impossible, reason in (
            (DIFFERENCES_CRITERION, not grouped, NO_GROUPS_STATE),
            (TOGETHER_CRITERION, len(grouped) < 2, NO_TOGETHER_STATE),
            (SHAPE_CRITERION, not numeric, NO_NUMERIC_STATE),
            (SHAPE_CRITERION, not number, NO_NUMBER_STATE)):
        if impossible and states[index] is None:
            states[index] = reason
    return states


@dataclass
class Chain:
    person: dict
    confirmed: ConfirmedDefine
    x_roles: dict
    closed_steps: list[str]  # one line for each step of the phases already ended, with what it found
    states: list[str | None]
    phase: str = "Measure"
    current: int = 1
    left: int = LIMITS["Measure"]
    # the register of the whole assessment: ref, phase, the steps it was obtained in, item, times
    results: list[dict] = field(default_factory=list)
    requests: list[str] = field(default_factory=list)  # one line per message of this phase, with what came of it
    notice: str | None = None  # what the application did with the asker's last answer, read once at its next call
    judge_notice: str | None = None  # the same for the judge's last answer, read once at its next call
    missing_text: str = ""  # what the judge says is still missing for the current step: the asker asks for it
    judge_due: bool = True  # the judge is called next: at the start of a step and after every exchange
    exchanges: list[dict] = field(default_factory=list)  # one per message to the chat: what the chat did with it
    silent: int = 0  # exchanges in a row in which the assistant did not answer
    # the texts of the closed phases, criterion by criterion: by the judge (its text for the person, in the person's
    # language; «conductor» in `by`) or by the application (English: the page translates it)
    sections: list[dict] = field(default_factory=list)
    for_person: dict[int, str] = field(default_factory=dict)  # the judge's text of each criterion done
    budget: int = 0  # the requests the current criterion may use
    used: int = 0  # the requests it used
    since: int = 0  # the first line of `requests` made for it
    last_reading: str = ""  # the judge's last reading on it
    artifact_ids: list[str] = field(default_factory=list)
    measure_results: dict[str, baseline.ResultRef] = field(default_factory=dict)
    measure_baseline: dict | None = None
    order_columns: tuple[str, ...] = ()
    # for the confirmed order column and each period column, for each process (None without processes): the samples
    # its values make of the rows with a value of the measure (`sample_sizes`)
    samples: dict = field(default_factory=dict)
    # the states Analyze starts with: the criteria the confirmed Define makes impossible are already a limit
    analyze_states: list[str | None] = field(default_factory=lambda: [None] * len(CRITERIA["Analyze"]))
    causes: list[str] = field(default_factory=list)  # the «possible cause» columns of the sheet
    groups: list[str] = field(default_factory=list)  # the numeric ones the sheet reads by groups
    selection: dict | None = None  # the required step of Analyze: status done, refused or not_run, ref, reason
    # the conditions to examine split by `by_groups` ({"by_groups": [...], "numeric": [...]}); the conditions Analyze
    # reads by groups (`grouped_conditions`: with the column of the processes and the comparison column)
    conditions: dict = field(default_factory=lambda: {"by_groups": [], "numeric": []})
    grouped: list[str] = field(default_factory=list)
    # the number of groups of each condition read by groups (phase 3: a pair of two groups compares them all)
    levels: dict = field(default_factory=dict)
    ordered: bool = False  # a time order was confirmed
    # the calls the application or a tool refused, from the register of the exchanges, never from the chat's words:
    # phase, step, request, capability, arguments, reason (PIANO_ACCORTEZZE.md, step A)
    refusals: list[dict] = field(default_factory=list)
    synthesis_rejected: int = 0  # syntheses refused by the check against the verdicts (decision 6)
    flagged: str = ""  # the sentence of the synthesis the check still found in contrast, the second time
    flagged_texts: list = field(default_factory=list)  # every sentence kept as a limit: step, sentence, line (P4)
    text_rejected: dict = field(default_factory=dict)  # texts refused by the check, per step (P4)
    # every step of an ended phase: its state and the text written for the person, the source of the synthesis
    step_records: list = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)  # the checks of the synthesis: lines, text, answer
    because: str = ""  # why the application stopped the last batch, when it did
    moves: int = 0  # the moves of the current phase: none in Analyze means a stop right after Measure
    invalid: int = 0  # answers in a row of the judge or the asker that are not usable (missing field, unreadable)
    failed: str = ""  # why the assessment stopped as an error of the application
    log: list[dict] = field(default_factory=list)  # one entry per answer of the judge or the asker: what was read and done

    @property
    def tool_ids(self) -> list[str]:
        """The analyses of the current step: the chat has exactly them; the judge and the asker never see them."""
        return criterion_tools(self, self.phase, self.current)

    @property
    def writable(self) -> bool:
        """The asker can ask the assistant on the current step: it has analyses, and it is not the columns together
        after the application ran the selection. On a step that is not writable only the judge is called, done only."""
        return bool(self.tool_ids) and not (self.phase == "Analyze" and self.current == SELECTION_CRITERION
                                            and self.selection is not None)

    def first_open(self) -> int:
        """The first criterion not closed; when every one is closed, the last."""
        return next((i for i, state in enumerate(self.states) if state is None), len(self.states) - 1)

    def preset(self) -> bool:
        """The current criterion was closed by the application at the start: no criterion is open in this phase."""
        return (self.states[self.current] or "").startswith(PRESET)

    def enter(self) -> None:
        """The current criterion begins: its share of the phase's exchanges, divided over the open criteria that have
        analyses (what one does not use passes to the next); a criterion without analyses gets declarations only."""
        self.budget = step_budget(self, self.phase, self.current) or NO_TOOL_ATTEMPTS
        self.used, self.since, self.last_reading, self.notice = 0, len(self.requests), "", None
        self.judge_notice, self.missing_text, self.judge_due = None, "", True

    def spend(self, exchange: bool) -> None:
        """One request of the current criterion; `exchange`: it also used one exchange of the phase."""
        self.used += 1
        if exchange:
            self.left -= 1

    def spent(self) -> None:
        """Called after the judge said that something is missing: when the current criterion used its requests (or no
        exchange of the phase is left to ask with), the application closes it as failed, with what was asked for it
        and what came of it, and the judge's last reading."""
        if self.states[self.current] is not None:
            return
        no_exchange = self.writable and self.left <= 0
        if self.used < self.budget and not no_exchange:
            return
        asked = self.requests[self.since:]
        boxes = step_boxes(self, self.phase, self.current)
        got = list(dict.fromkeys(ref for box in boxes for ref in box["refs"]))
        lacking = [box["what"] for box in boxes if box["status"] == EMPTY]
        text = (f"{INCOMPLETE} on {', '.join(got)}: the requests of the step ended with these results still not in the "
                f"register: {'; '.join(lacking)}; " if got and lacking else f"{FAILED}: ")
        text += "asked for it: " + " | ".join(asked) if asked else "nothing was asked for it"
        if no_exchange and self.used < self.budget:
            text += "; no exchange of the phase was left"
        if self.last_reading:
            text += f"; the judge's last reading: {self.last_reading}"
        self.states[self.current] = text
        self.advance()

    def define_context(self) -> ConfirmedDefine:
        if self.phase == "Analyze":
            extras = {}
            if self.x_roles:
                extras["other_recorded_conditions"] = self.x_roles
            if self.measure_baseline is not None:
                extras["measure_baseline"] = self.measure_baseline
            return replace(self.confirmed, view={**self.confirmed.view, **extras})
        order = self.confirmed.view.get("time_order")
        kind = _measure_kind(self)
        wanted = ((self.current == STABILITY_CRITERION and _fitting_chart(self) == "p_chart")
                  or (self.current == CRITERIA["Measure"].index("2. Distribution") and kind == "yes_no"))
        if wanted and isinstance(order, dict) and self.samples:
            # with a reference period, its samples only, and no note
            order = {**order, "samples_by_period": samples_view(self),
                     **({} if "reference_period" in order else {"note": SAMPLES_NOTE})}
            return replace(self.confirmed, view={**self.confirmed.view, "time_order": order})
        return self.confirmed

    def chat_define(self) -> ConfirmedDefine:
        """The confirmed Define the chat receives: with one line for each result in the register (its reference and
        analysis), so that it can answer «already done» with the reference of the result."""
        context = self.define_context()
        if not self.results:
            return context
        lines = [f"{entry['ref']}: {entry['item']['analysis']}" for entry in self.results]
        return replace(context, view={**context.view, "results_of_this_assessment": lines})

    def selection_arguments(self) -> dict:
        if _measure_kind(self) == "yes_no":  # the logistic selection counts the confirmed value
            return {"y_col": self.confirmed.measure, "success_value": self.confirmed.event, "x_cols": list(self.causes),
                    **({"group_cols": list(self.groups)} if self.groups else {})}
        return {"y_col": self.confirmed.measure, "x_cols": list(self.causes),
                **({"group_cols": list(self.groups)} if self.groups else {})}

    def record(self, items: list[dict]) -> tuple[list[str], list[str]]:
        """The refs of the results new to the register and of those run again with the same outcome."""
        new, again = [], []
        here = [self.phase, self.current]
        for item in items:
            source = item.get(SOURCE) or {}
            item = {key: value for key, value in item.items() if key != SOURCE}
            key = json.dumps(item, sort_keys=True, ensure_ascii=False)
            if hit := next((entry for entry in self.results if entry["key"] == key), None):
                hit["times"] += 1
                if here not in hit["steps"]:
                    hit["steps"].append(here)
                hit["artifacts"] += [source["artifact"]] if source.get("artifact") else []
                again.append(hit["ref"])
                self.selected(hit)
                continue
            ref = f"r{len(self.results) + 1}"
            entry = {"ref": ref, "phase": self.phase, "steps": [here], "item": item, "key": key, "times": 1,
                     "source": source, "artifacts": [source["artifact"]] if source.get("artifact") else []}
            self.results.append(entry)
            new.append(ref)
            self.selected(entry)
        return new, list(dict.fromkeys(again))

    def selected(self, entry: dict) -> None:
        """A result of the required selection: the measure against every possible cause of the sheet."""
        source = entry.get("source") or {}
        args = source.get("arguments") or {}
        if source.get("capability") not in SELECTION_TOOLS:
            return
        fitting = fitting_selection(self)
        if (source.get("capability") == fitting and args.get("y_col") == self.confirmed.measure
                and (fitting != LOGISTIC_SELECTION or str(args.get("success_value")) == str(self.confirmed.event))
                and set(self.causes) <= set(args.get("x_cols") or []) and source.get("selection")
                and (self.selection or {}).get("status") != "done"):
            self.selection = {"status": "done", "ref": entry["ref"], **source["selection"]}

    def refused(self, reason: str) -> None:
        """The tool refused the required selection: the refusal enters the register and closes its criterion as a
        limit (plan, phase 3, point 7)."""
        from src.agent.conversation import _describe, get_capability

        args, capability = self.selection_arguments(), get_capability(fitting_selection(self))
        name = capability.name + f" ({_describe(capability, args)})"
        ref = f"r{len(self.results) + 1}"
        item = {"analysis": name, "refused_by_the_tool": reason}
        self.results.append({"ref": ref, "phase": self.phase, "steps": [[self.phase, SELECTION_CRITERION]],
                             "item": item, "times": 1, "artifacts": [],
                             "key": json.dumps(item, sort_keys=True, ensure_ascii=False),
                             "source": {"capability": capability.id, "arguments": args, "columns": []}})
        self.selection = {"status": "refused", "ref": ref, "reason": reason}
        self.states[SELECTION_CRITERION] = f"not possible with these data ({ref}): the tool refused it: {reason}"
        if self.current == SELECTION_CRITERION:
            self.advance()

    def advance(self) -> None:
        """The next criterion not yet closed becomes current and begins; the last one stays current."""
        later = [i for i in range(self.current + 1, len(self.states)) if self.states[i] is None]
        if later:
            self.current = later[0]
            self.enter()

    def ended(self) -> bool:
        """The texts of the current phase are written."""
        return bool(self.sections) and self.sections[-1]["phase"] == self.phase

    def end(self) -> None:
        """The phase is over (or stopped): its texts, criterion by criterion. Measure 1 is in the judge's text of
        Measure 2; without that text, the application writes it. A criterion never reached says so."""
        for i, name in enumerate(CRITERIA[self.phase]):
            stopped = FAILED_STATE if self.failed else f"{FAILED}: the assessment stopped before it was done"
            self.closed_steps.append(self.step_line(i, self.states[i] or stopped))
            self.step_records.append({"phase": self.phase, "index": i, "step": name,
                                      "state": self.states[i] or stopped, "text": self.for_person.get(i, "")})
            if self.phase == "Measure" and i == 0 and 1 in self.for_person:
                continue
            if i in self.for_person:
                section = {"phase": self.phase, "criterion": name, "text": self.for_person[i], "by": "conductor"}
            else:
                state = self.states[i] or stopped
                section = {"phase": self.phase, "criterion": name, "by": "application",
                           "text": f"{name.split('. ', 1)[1]}: {state.rstrip('.')}."}
            self.sections.append(section)
        self.for_person = {}

    def step_line(self, index: int, state: str) -> str:
        """One line of `closed_steps`: the phase, the step and what it found."""
        return f"{self.phase} {CRITERIA[self.phase][index]}: {state}"

    def closed(self) -> list[str]:
        """The steps already closed: those of the ended phases, then those of this phase other than the current one."""
        return [*self.closed_steps, *(self.step_line(i, state) for i, state in enumerate(self.states)
                                      if state is not None and i != self.current)]

    def stop_failed(self) -> None:
        """The assessment stops as an error of the application: every step not done says so, in this phase and, when
        it stops in Measure, in Analyze (whose steps closed from Define keep their reason)."""
        if self.phase == "Analyze" and self.selection is None:
            self.selection = {"status": "not_run", "ref": None, "reason": FAILED_REASON}
        self.end()
        if self.phase == "Measure":
            self.phase, self.states, self.moves = "Analyze", list(self.analyze_states), 0
            self.end()

    def coverage(self, page) -> dict:
        """Facts written by Python for the conductor: the possible causes read together with the measure (with the
        refs) and those not yet; whether the level, the behaviour in time and the comparison with the target are in the
        register. It imposes nothing."""
        measure = self.confirmed.measure
        read = {}
        for entry in self.results:
            columns = (entry.get("source") or {}).get("columns") or []
            for column in self.causes:
                if measure in columns and column in columns:
                    read.setdefault(column, []).append(entry["ref"])
        view = {"possible_causes_read_with_the_measure": read,
                "possible_causes_not_read_with_the_measure": [c for c in self.causes if c not in read]}
        return {**view, **self.measure_coverage(page)}

    def _refs_of(self, pointers) -> list[str]:
        artifacts = {pointer.get("artifact") for pointer in pointers}
        return [entry["ref"] for entry in self.results if artifacts & set(entry.get("artifacts") or [])]

    def measure_coverage(self, page) -> dict:
        """Level, behaviour in time and specification comparison as `baseline.build` reads them from the Measure
        results; the comparison with a target value from the register."""
        view, measure = self.measure_baseline, self.confirmed.measure
        if view is None:
            data, name = page.get("data"), page.get("file_name") or "dataset"
            if data is None or dataset_fingerprint(data, name) != self.confirmed.revision:
                return {}
            view = baseline.build(self.measure_results, page["agent_artifacts"], data, self.confirmed,
                                  self.order_columns)
        none = "no result in the register"
        level = self._refs_of([view["level"].get("source") or {}]) if "source" in view["level"] else []
        time = self._refs_of([result["source"] for result in view["ordered"].get("results", [])])
        out = {"level_of_the_measure": level or none, "behaviour_in_time": time or none}
        target = []
        if (reference := self.confirmed.reference) is not None:
            event = self.confirmed.event
            for entry in self.results:
                source = entry.get("source") or {}
                args, cap = source.get("arguments") or {}, source.get("capability")
                if ((cap == "one_proportion_test_dataset" and args.get("outcome_col") == measure
                     and args.get("success_value") == event and args.get("target_prop") == reference)
                        or (cap == "one_sample_ttest" and args.get("column") == measure
                            and args.get("target") == reference)):
                    target.append(entry["ref"])
        if specification := view.get("specification"):
            if specification.get("status") != "unmeasured":
                target += self._refs_of([specification.get("source") or {}])
        if reference is None and "specification" not in view:
            out["comparison_with_the_target"] = "no target or limits confirmed in Define"
        else:
            out["comparison_with_the_target"] = list(dict.fromkeys(target)) or none
        return out

    def step_requests(self) -> list[str]:
        """The lines of `requests` made for the current step, with what came of each."""
        return self.requests[self.since:]

    @property
    def requests_left(self) -> int:
        return max(0, self.budget - self.used)

    def of_current(self, entry: dict) -> bool:
        """A result obtained in the current step (also when it was first obtained in another)."""
        return [self.phase, self.current] in entry.get("steps", [])

    def result_line(self, entry: dict) -> str:
        """One line of a result: its reference, its analysis, the step it was first obtained in, what it found (the
        first sentence of its finding, or the tool's refusal)."""
        item = entry["item"]
        phase, index = (entry.get("steps") or [[entry["phase"], None]])[0]
        where = f"{phase} {CRITERIA[phase][index]}" if index is not None else phase
        what = (f"refused by the tool: {item['refused_by_the_tool']}" if "refused_by_the_tool" in item
                else _first_sentence(item.get("found")) or "no finding written")
        again = f"; run {entry['times']} times with the same outcome" if entry["times"] > 1 else ""
        return f"{entry['ref']}: {item['analysis']} ({where}{again}): {what}"

    def judge_results(self) -> dict:
        """What the judge reads: every result of the current step in full, the others in one line each."""
        return {"of_this_step": [{"ref": entry["ref"], **entry["item"]} for entry in self.results
                                 if self.of_current(entry)],
                "of_earlier_steps": [self.result_line(entry) for entry in self.results if not self.of_current(entry)]}

    def synthesis_results(self) -> dict:
        """What the judge reads for the synthesis: every result of the assessment in full and the text written for
        the person at each step, ended phases first (user request of 10 December 2026: the synthesis re-presents what
        it read in full, it never rebuilds it from one line)."""
        steps = [{"phase": section["phase"], "step": section["criterion"], "text": section["text"]}
                 for section in self.sections]
        steps += [{"phase": self.phase, "step": CRITERIA[self.phase][i], "text": text}
                  for i, text in sorted(self.for_person.items()) if text and i != self.current]
        return {"all_results": [{"ref": entry["ref"], **entry["item"]} for entry in self.results],
                "for_person_of_each_step": steps}

    def ask_results(self) -> list[str]:
        """What the asker reads: one line for each result in the register."""
        return [self.result_line(entry) for entry in self.results]

    def judge(self, turn) -> bool:
        """A done of the judge on the current criterion: accepted only with refs of the register, the criterion of the
        required selection only on its own result, and only when no box of the step is empty (`step_boxes`); a done
        «established» with a refused box is recorded partial (PIANO_ACCORTEZZE.md, decision 1). Accepted: the criterion
        is closed with the judge's text for the person and the next open one begins. Refused: `notice` says why, with
        the empty boxes. True when accepted."""
        current, self.notice = self.current, None
        if self.states[current] is not None:  # closed by the application: no declaration changes it
            return False
        known = {entry["ref"] for entry in self.results}
        refs = list(dict.fromkeys(turn.refs))
        valid, unknown = [r for r in refs if r in known], [r for r in refs if r not in known]
        why = ""
        if not valid:
            why = (f"the references {', '.join(unknown)} are not in the register" if unknown
                   else "it cites no result of the register")
        elif self.phase == "Analyze" and current == SELECTION_CRITERION:
            done = self.selection if (self.selection or {}).get("status") == "done" else None
            if done is None:
                why = (f"{_selection_words(self)}, on the measure and every possible cause, is not in the register")
            elif done["ref"] not in valid:
                why = f"it does not cite the result of the selection ({done['ref']})"
        state = getattr(turn, "state", None) or SYNTHESIS_STATE
        boxes = [] if why else step_boxes(self, self.phase, current)
        if empty := [box["what"] for box in boxes if box["status"] == EMPTY]:
            why = "these results of the step are not in the register: " + "; ".join(empty)
        if why:
            self.notice = self.confirmed.conceal(
                f"The declaration «done, {state}» was not accepted: {why}. The step stays open.")
            return False
        recorded, note = state, ""
        if state == "established" and (refused := [box["what"] for box in boxes if box["status"] != TRUE]):
            recorded = "partial"  # a fact of the register, not a choice: what was refused is not established
            note = (" (declared established; recorded partial by the application, refused: "
                    + "; ".join(refused) + ")")
        text = recorded + f" on {', '.join(valid)}: {turn.reading}" + note
        if unknown:
            text += f" (references not in the register, left out: {', '.join(unknown)})"
        self.states[current] = text
        self.for_person[current] = turn.for_person.strip()
        self.advance()  # the next step begins: the judge is called first
        return True

    def finish_measure(self, page) -> None:
        if self.measure_baseline is None:
            data, name = page.get("data"), page.get("file_name") or "dataset"
            if dataset_fingerprint(data, name) == self.confirmed.revision:
                self.measure_baseline = baseline.build(
                    self.measure_results, page["agent_artifacts"], data, self.confirmed, self.order_columns)


# --- the boxes of each step (PIANO_ACCORTEZZE.md, step A) -------------------------------------------------------------
# From the confirmed Define and the register, Python lists the results each step needs and whether they are there. It
# never chooses an analysis: the chat chooses and runs them; a box only says whether a declared «done» is true. A box
# is true when a result of the register gives it (obtained in this step or an earlier one), refused when the
# application or a tool refused the call that gives it (recorded in `Chain.refusals` from the exchanges, never from a
# sentence of the chat), empty otherwise.
TRUE, REFUSED_BOX, EMPTY = "true", "refused", "empty"
CHART_WORDS = {"imr_chart": "a control chart of the individual values", "xbar_r_chart": "a control chart of the "
               "subgroup means", "p_chart": "a control chart of the share of bad units",
               "c_chart": "a control chart of the count of defects"}
LOCATION_TOOLS = ("numeric_summary", "grouped_numeric_summary", "boxplot_chart", "histogram_chart")
COMPARISON_TOOLS = {"one_way_anova": ("response_col", "group_col"), "two_sample_ttest": ("value_col", "group_col"),
                    "mann_whitney_test": ("value_col", "group_col"),
                    "two_proportion_test_dataset": ("outcome_col", "group_col")}
PAIRED_TOOLS = ("paired_ttest", "wilcoxon_test")
FACTS_REF = "the counts computed by Python at the confirmation"


def _measure_kind(chain) -> str:
    return (chain.confirmed.view.get("measure") or {}).get("type") or "numeric"


def _processes(chain) -> list:
    """The confirmed parallel processes, or one process made of every row (None)."""
    return [value for value, _ in chain.confirmed.streams] or [None]


def _column_of(chain, process) -> str:
    """The column of the measure of a process: the internal column the application made for it, or the measure."""
    return dict(chain.confirmed.streams).get(process, chain.confirmed.measure)


def _where(chain, process) -> str:
    return "" if process is None else f" for `{chain.confirmed.stream_col}` = {process}"


def _same(value, expected) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and isinstance(expected, (int, float))
            and abs(value - expected) <= 1e-9 * max(1.0, abs(expected)))


def _on(chain, process, values, groups=()) -> bool:
    """A call reads the measure of `process`: one of `values` is its column (the internal column of the process, or
    the measure without processes), or it reads the whole measure divided by the column of the processes."""
    measure, stream = chain.confirmed.measure, chain.confirmed.stream_col
    if process is None:
        return measure in values
    return _column_of(chain, process) in values or (measure in values and stream in groups)


def _values(arguments: dict, columns=()) -> list:
    return [*columns, *(value for value in arguments.values() if isinstance(value, str))]


def _entries(chain, capabilities):
    """The results of the register of these analyses, with their arguments and the columns they read."""
    for entry in chain.results:
        source = entry.get("source") or {}
        if source.get("capability") in capabilities and "refused_by_the_tool" not in entry["item"]:
            yield entry, source.get("arguments") or {}, source.get("columns") or []


def _refusal(chain, test) -> str | None:
    """The last refusal of a call that `test(capability, arguments)` accepts: its request and its reason."""
    item = next((item for item in reversed(chain.refusals) if test(item["capability"], item["arguments"])), None)
    return None if item is None else f"refused in {item['request']}: {item['reason']}"


def _box(what: str, refs, refusal: str | None = None, other=()) -> dict:
    refs = list(dict.fromkeys(refs))
    return {"what": what, "status": TRUE if refs else REFUSED_BOX if refusal else EMPTY, "refs": refs,
            "refusal": None if refs else refusal, "other": list(dict.fromkeys(other))}


def _fitting_chart(chain) -> str:
    """The control chart that fits the confirmed data (CONDIZIONI_DI_SUCCESSO, Measure 3, condition 2)."""
    kind = _measure_kind(chain)
    if kind == "yes_no":
        return "p_chart"
    if kind == "count":
        return "c_chart"
    return "xbar_r_chart" if chain.confirmed.view.get("rational_subgroups") else "imr_chart"


def _chart_on(capability: str, arguments: dict, column: str) -> bool:
    return any(arguments.get(name) == column for name in TIME_CHARTS.get(capability, ()))


def _run_boxes(chain, kind: str) -> list[dict]:
    """Measure 2 with a confirmed time order column: how the values of the measure move along it, for each process
    (a line chart whose X is the confirmed order or a period column made from it). For a measure of good and bad units
    the chart draws a share for each X value, so its X must gather more than one row in most of its values: the
    timing of each unit draws no share."""
    if chain.confirmed.order_mode != "column":
        return []
    measure, event, boxes = chain.confirmed.measure, chain.confirmed.event, []
    for process in _processes(chain):
        def fits(cap, args, process=process):
            x = args.get("x_col")
            if cap != "line_chart" or x not in chain.confirmed.order_columns:
                return False
            if kind != "yes_no":
                return _on(chain, process, [args.get("y_col")], [args.get("group_col")])
            return (_on(chain, process, [args.get("label_col")], [args.get("group_col")])
                    and str(args.get("counted_label")) == str(event) and _gathers(chain, x, process))
        refs = [entry["ref"] for entry, args, _ in _entries(chain, ("line_chart",)) if fits("line_chart", args)]
        boxes.append(_box(f"how the values of `{measure}` move along the confirmed time order{_where(chain, process)}",
                          refs, _refusal(chain, fits)))
    return boxes


def _gathers(chain, column: str, process) -> bool:
    """Most values of `column` hold more than one row of the measure of `process` (its median rows per value)."""
    sizes = (chain.samples.get(column) or {}).get(process)
    return bool(sizes) and sizes["median_rows"] > 1


def _selection_words(chain) -> str:
    """The required selection of Analyze 4 in words, for the box and the judge's notice."""
    if fitting_selection(chain) == LOGISTIC_SELECTION:
        return "the logistic regression with the selection of the columns"
    return "the multiple regression with the selection of the columns"


def _share_boxes(chain) -> list[dict]:
    """Analyze 1 with a yes/no measure (phase 3): for each condition by groups, the share of the value that counts
    compared among all its groups. The chi-square test of the measure against the condition does it (in either order:
    the test is symmetric); the test of two proportions only when the condition has two groups, where it is the same
    test as the chi-square of the 2×2 table: a pair of groups among more does not compare all of them."""
    measure, event, boxes = chain.confirmed.measure, chain.confirmed.event, []
    for condition in chain.grouped:
        def fits(cap, args, condition=condition):
            if cap == CHI_SQUARE:
                return {args.get("row_col"), args.get("col_col")} == {measure, condition}
            return (cap == TWO_PROPORTIONS and chain.levels.get(condition) == 2
                    and args.get("outcome_col") == measure and args.get("group_col") == condition)
        refs = [entry["ref"] for entry, args, _ in _entries(chain, (CHI_SQUARE, TWO_PROPORTIONS))
                if fits(entry["source"]["capability"], args)]
        boxes.append(_box(f"the share of {event} of `{measure}` compared among all the groups of `{condition}` on the "
                          "whole file, with the strength and the significance of the association", refs,
                          _refusal(chain, fits)))
    return boxes


def step_boxes(chain, phase: str, index: int) -> list[dict]:
    """The boxes of a step of Measure or Analyze. A step the confirmed Define rules out is closed by the application
    and never judged; a step with no box (the synthesis) imposes nothing."""
    measure, kind, view = chain.confirmed.measure, _measure_kind(chain), chain.confirmed.view
    processes, boxes = _processes(chain), []
    if phase == "Measure" and index == 0:
        return [_box("the profile of the data", ["written by the application"]),
                _box(f"the reliability of the measure as confirmed in Define: {view.get('measure_reliability')}",
                     ["the confirmed Define"])]
    if phase == "Measure" and index == 1:
        facts = (view.get("facts_computed_by_python") or {}).get("whole_file") or {}
        if kind == "yes_no" and facts.get("share_pct") is not None:
            return [_box(f"the overall share of the value that counts of `{measure}`, with the number of units",
                         [FACTS_REF]), *_run_boxes(chain, kind)]
        for process in processes:
            refs = [entry["ref"] for entry, args, columns in _entries(chain, LOCATION_TOOLS)
                    if _on(chain, process, _values(args, columns), (args.get("group_col"), args.get("group_col_2")))]
            boxes.append(_box(f"the location and the variability of `{measure}`{_where(chain, process)}", refs))
            if kind == "numeric":
                refs = [entry["ref"] for entry, args, _ in _entries(chain, ("histogram_chart",))
                        if _on(chain, process, [args.get("column")], [args.get("group_col")])]
                boxes.append(_box(f"the shape of the distribution of `{measure}`{_where(chain, process)}", refs))
        return boxes + _run_boxes(chain, kind)
    if phase == "Measure" and index == 2:
        fitting = _fitting_chart(chain)
        for process in processes:
            column = _column_of(chain, process)
            refs = [entry["ref"] for entry, args, _ in _entries(chain, (fitting,)) if _chart_on(fitting, args, column)]
            refusal = _refusal(chain, lambda cap, args: cap == fitting and _chart_on(cap, args, column))
            boxes.append(_box(f"{CHART_WORDS[fitting]} of `{measure}`{_where(chain, process)}, in the confirmed time "
                              "order", refs, refusal))
        return boxes
    if phase == "Measure" and index == 3:
        low, high = chain.confirmed.limits
        reference, event = chain.confirmed.reference, chain.confirmed.event
        if kind != "yes_no" and (low is not None or high is not None):
            limits = [(name, value) for name, value in (("lsl", low), ("usl", high)) if value is not None]
            for process in processes:
                column = _column_of(chain, process)

                def fits(cap, args, column=column):
                    return (cap == "normal_capability" and args.get("value_col") == column
                            and all(_same(args.get(name), value) for name, value in limits))
                refs = [entry["ref"] for entry, args, _ in _entries(chain, ("normal_capability",))
                        if fits("normal_capability", args)]
                boxes.append(_box(f"the capability of `{measure}`{_where(chain, process)} against the confirmed "
                                  "limits", refs, _refusal(chain, fits)))
        elif reference is not None:  # a test cannot be divided by process: on the whole measure, as the judge's text
            def fits(cap, args):
                if kind == "yes_no":
                    return (cap == "one_proportion_test_dataset" and args.get("outcome_col") == measure
                            and str(args.get("success_value")) == str(event) and _same(args.get("target_prop"), reference))
                return (cap == "one_sample_ttest" and args.get("column") in chain.confirmed.measures()
                        and _same(args.get("target"), reference))
            refs = [entry["ref"] for entry, args, _ in _entries(chain, ("one_proportion_test_dataset", "one_sample_ttest"))
                    if fits(entry["source"]["capability"], args)]
            boxes.append(_box(f"the comparison of the level of `{measure}` with the confirmed target", refs,
                              _refusal(chain, fits)))
        return boxes
    if phase == "Analyze" and index == DIFFERENCES_CRITERION:
        pairs = view.get("pairs")
        if pairs:
            def fits(cap, args):
                return cap in PAIRED_TOOLS and {args.get("before_col"), args.get("after_col")} == set(pairs.values())
            refs = [entry["ref"] for entry, args, _ in _entries(chain, PAIRED_TOOLS) if fits(entry["source"]["capability"], args)]
            return [_box(f"`{measure}` before and after, compared as pairs", refs, _refusal(chain, fits))]
        if kind == "yes_no":
            return _share_boxes(chain)
        for condition in chain.grouped:
            def fits(cap, args, condition=condition):
                fields = COMPARISON_TOOLS.get(cap)
                return bool(fields) and args.get(fields[0]) == measure and args.get(fields[1]) == condition
            refs = [entry["ref"] for entry, args, _ in _entries(chain, tuple(COMPARISON_TOOLS))
                    if fits(entry["source"]["capability"], args)]
            boxes.append(_box(f"`{measure}` compared between the groups of `{condition}` on the whole file, with the "
                              "size and the significance of the differences", refs, _refusal(chain, fits)))
        return boxes
    if phase == "Analyze" and index == TOGETHER_CRITERION:
        stream = chain.confirmed.stream_col
        grouped = chain.grouped
        pairs = ([(stream, other) for other in grouped if other != stream] if stream in grouped
                 else [(a, b) for i, a in enumerate(grouped) for b in grouped[i + 1:]])
        for pair in pairs:
            def fits(cap, args, pair=pair):
                if kind == "yes_no" and cap == "grouped_numeric_summary":  # the table of the shares, or the ANOVA below
                    return (args.get("label_col") == measure
                            and {args.get("group_col"), args.get("group_col_2")} == set(pair))
                return (cap == "two_way_anova" and args.get("response_col") == measure
                        and {args.get("factor_a"), args.get("factor_b")} == set(pair)
                        and args.get("include_interaction") is not False)
            refs = [entry["ref"] for entry, args, _ in _entries(chain, ("two_way_anova", "grouped_numeric_summary"))
                    if fits(entry["source"]["capability"], args)]
            boxes.append(_box(f"`{measure}` read on `{pair[0]}` and `{pair[1]}` together, with their interaction", refs,
                              _refusal(chain, fits)))
        return boxes
    if phase == "Analyze" and index == SHAPE_CRITERION:
        for condition in chain.conditions["numeric"]:
            for process in processes:
                def fits(cap, args, condition=condition, process=process):
                    if cap == "scatter_chart":
                        return args.get("x_col") == condition and _on(chain, process, [args.get("y_col")],
                                                                      [args.get("group_col")])
                    return (cap == "simple_linear_regression" and process is None and args.get("x_col") == condition
                            and args.get("y_col") == measure)
                refs = [entry["ref"] for entry, args, _ in _entries(chain, ("scatter_chart", "simple_linear_regression"))
                        if fits(entry["source"]["capability"], args)]
                boxes.append(_box(f"the shape of the relation of `{measure}` with `{condition}`"
                                  f"{_where(chain, process).replace(' for ', ' within ')}", refs, _refusal(chain, fits)))
        return boxes
    if phase == "Analyze" and index == SELECTION_CRITERION:
        selection = chain.selection or {}
        refs = [selection["ref"]] if selection.get("status") == "done" else []
        refusal = selection.get("reason") if selection.get("status") == "refused" else None
        names = ", ".join(f"`{name}`" for name in chain.causes)
        y = f"`{measure}` = {chain.confirmed.event}" if kind == "yes_no" else f"`{measure}`"
        return [_box(f"{_selection_words(chain)}: {y} against every condition ({names})", refs, refusal)]
    return []


def step_budget(chain, phase: str, index: int) -> int:
    """The requests of a step (user decision of 9 December 2026): the analyses it needs, as its boxes count them, plus
    SPARE_REQUESTS. A chart, a capability or a relation divided by process is one analysis for every process (the
    application divides it), so those boxes count once per process; 0 for a step without analyses."""
    if not CRITERION_TOOLS[phase][index]:
        return 0
    boxes = step_boxes(chain, phase, index)
    divided = (phase == "Measure" and index in (1, 2, 3)) or (phase == "Analyze" and index == SHAPE_CRITERION)
    # the overall share of a measure of good and bad units is one box for all the processes (the counts of Python)
    shared = sum(1 for box in boxes if box["refs"] == [FACTS_REF])
    needed = shared + (len(boxes) - shared) // len(_processes(chain)) if divided else len(boxes)
    return max(1, needed) + SPARE_REQUESTS


def phase_requests(chain) -> int:
    """The exchanges of the phase: the sum of the requests of its open steps (no fixed share any more)."""
    return sum(step_budget(chain, chain.phase, index) for index, state in enumerate(chain.states) if state is None)


def box_line(chain, box: dict) -> str:
    """One line of a box, as the judge reads it."""
    if box["status"] == TRUE:
        line = f"true · {box['what']}: {', '.join(box['refs'])}"
    elif box["status"] == REFUSED_BOX:
        line = f"refused · {box['what']}: {box['refusal']}"
        if box["other"]:
            line += f"; a chart of another kind, which counts with this refusal as its reason: {', '.join(box['other'])}"
    else:
        line = f"not in the register · {box['what']}"
    return chain.confirmed.conceal(line)


# --- the lines Python computes from the register: limits, reliability, where to look first, verdicts (steps D, E) ---

def _number(value) -> str:
    return "n/a" if value is None else f"{value:.3g}"


def _records(table) -> list[dict]:
    """The rows of a table as `_result_for_model` gives it: a list of rows, or the compact form."""
    if isinstance(table, dict):
        columns = table.get("columns") or []
        return [dict(zip(columns, row)) for row in table.get("rows") or []]
    return [row for row in table or [] if isinstance(row, dict)]


def _process_of(chain, column) -> object:
    return next((value for value, name in chain.confirmed.streams if name == column), None)


def limit_comparisons(chain) -> list[dict]:
    """The mean of the measure against each confirmed limit, from every capability analysis of the register on the
    confirmed limits, and the level against the confirmed target: the sign is computed here, never by a model
    (PIANO_ACCORTEZZE.md, step D; proposal `report.py`). One entry per process and limit, the latest result."""
    out = {}
    low, high = chain.confirmed.limits
    reference = chain.confirmed.reference
    for entry in chain.results:
        source = entry.get("source") or {}
        cap, args = source.get("capability"), source.get("arguments") or {}
        metrics = entry["item"].get("key_metrics") or {}
        if cap == "normal_capability" and args.get("value_col") in chain.confirmed.measures():
            value = metrics.get("mean")
            for side, name, limit in (("lower", "lsl", low), ("upper", "usl", high)):
                if limit is not None and _same(args.get(name), limit) and _same(value, value):
                    process = _process_of(chain, args["value_col"])
                    out[(process, side)] = {"ref": entry["ref"], "process": process, "what": "mean", "value": value,
                                            "side": side, "limit": limit}
        elif reference is not None and cap in ("one_sample_ttest", "one_proportion_test_dataset"):
            value = metrics.get("sample_mean" if cap == "one_sample_ttest" else "observed_proportion")
            target = args.get("target" if cap == "one_sample_ttest" else "target_prop")
            if _same(target, reference) and _same(value, value):
                out[(None, "target")] = {"ref": entry["ref"], "process": None, "what": "level", "value": value,
                                         "side": "target", "limit": reference}
    for item in out.values():
        item["sign"] = "<" if item["value"] < item["limit"] else ">" if item["value"] > item["limit"] else "="
    return list(out.values())


def limits_text(chain) -> str:
    """The comparisons with the confirmed limits or target, one paragraph each process. English: the page translates
    it. Empty without such a result."""
    from src.agent.dmaic_auto import texts as T

    lines = {}
    for item in limit_comparisons(chain):
        where = (T.FACTS["whole"] if item["process"] is None
                 else T.FACTS["process"].format(stream=chain.confirmed.stream_col, value=item["process"]))
        head = lines.setdefault(item["process"], [T.LIMITS["head"].format(
            where=where, ref=item["ref"], what=T.LIMITS[item["what"]], col=chain.confirmed.measure,
            value=figure(item["value"]))])
        head.append(T.LIMITS[f"{item['side']}{item['sign']}"].format(value=figure(item["value"]),
                                                                       limit=figure(item["limit"])))
    return "\n\n".join(parts[0] + " " + "; ".join(parts[1:]) + "." for parts in lines.values())


def reliability_text(chain) -> str:
    """The reliability of the measure as confirmed in Define (never «reliable» unless the person confirmed it)."""
    from src.agent.dmaic_auto import texts as T

    said = chain.confirmed.view.get("measure_reliability")
    key = "adequate" if said == RELIABILITY_VIEW["adequate"] else "not_verified"
    return T.RELIABILITY[key].format(col=chain.confirmed.measure)


def where_order(chain) -> list[dict]:
    """The conditions that hold in the selection, by the share of the variability each adds (`r_squared_added`):
    largest first (PIANO_ACCORTEZZE.md, decision 5)."""
    selection = chain.selection or {}
    if selection.get("status") != "done":
        return []
    rows = [row for row in selection.get("candidates") or [] if row.get("reading") == "holds" and row.get("column")]
    added = _added(chain)
    return sorted(rows, key=lambda row: -(row.get(added) or 0))


def _added(chain) -> str:
    """The share each condition adds in the selection: R² for the linear one, McFadden R² for the logistic one."""
    return "mcfadden_r2_added" if fitting_selection(chain) == LOGISTIC_SELECTION else "r_squared_added"


def where_text(chain) -> str:
    """Where to look first, in the order of importance computed from the selection. English: translated at the end."""
    from src.agent.dmaic_auto import texts as T

    rows = where_order(chain)
    if not rows:
        return ""
    words, added = (T.WHERE_LOGISTIC if _added(chain) == "mcfadden_r2_added" else T.WHERE), _added(chain)
    names = "; ".join(words["item"].format(col=row["column"], r2=_number(row.get(added))) for row in rows)
    return words["head"].format(ref=chain.selection["ref"], y=chain.confirmed.measure) + " " + names + ". " \
        + words["association"]


QUARTILE_RULE_SHARE = 0.00698  # beyond Q1 - 1.5 IQR or Q3 + 1.5 IQR under a normal distribution: 2 P(Z > 2.698)


def outlier_lines(chain) -> list[str]:
    """For each box plot of the measure, one line per group computed here: the outliers by the quartile rule with its
    two thresholds, and how many the rule marks in values from a normal distribution of the same size (10 December
    2026: the judge read the threshold 494.7 as the limit 495, and «outlier» alone suggests anomalies)."""
    lines = []
    for entry in chain.results:
        source = entry.get("source") or {}
        if source.get("capability") != "boxplot_chart":
            continue
        args = source.get("arguments") or {}
        column, by = chain.confirmed.conceal(args.get("column") or ""), args.get("group_col")
        for row in _records((entry["item"].get("tables") or {}).get("box_stats")):
            n, below, above = row.get("n"), row.get("n_below"), row.get("n_above")
            if not all(isinstance(x, (int, float)) for x in (n, below, above)) or n <= 0:
                continue
            group = row.get("group")
            where = "" if group in (None, "(all values)") else f", `{by}` = {group}" if by else f", {group}"
            lines.append(f"{entry['ref']}: outliers by the quartile rule of `{column}`{where} (below Q1 - 1.5 IQR = "
                         f"{figure(row.get('fence_low'))} or above Q3 + 1.5 IQR = {figure(row.get('fence_high'))}): "
                         f"{below + above:g} of {n:g} ({100 * (below + above) / n:.2f}%), {below:g} below, {above:g} "
                         f"above; values from a normal distribution give about {100 * QUARTILE_RULE_SHARE:.1f}% "
                         f"({QUARTILE_RULE_SHARE * n:.0f} of {n:g})")
    return lines


def capability_lines(chain) -> list[str]:
    """For each capability analysis on the confirmed limits (the latest of each process), three lines computed here: the
    values outside the limits, with their share in percent; where the mean lies against the middle of the limits, in
    units of the measure, in standard deviations and in percent of the tolerance; Cp against the threshold, which says
    whether the spread alone would meet it (10 December 2026: the judge wrote 1.6% for 1599 ppm, «centred» for a mean
    0.79 standard deviations below the middle, and «the spread is enough» with Cp 1.145 below 1.33)."""
    low, high = chain.confirmed.limits
    measure, latest = chain.confirmed.measure, {}
    for entry in chain.results:
        source = entry.get("source") or {}
        args = source.get("arguments") or {}
        if (source.get("capability") == "normal_capability" and args.get("value_col") in chain.confirmed.measures()
                and _same(args.get("lsl"), low) and _same(args.get("usl"), high)):
            latest[_process_of(chain, args["value_col"])] = entry
    lines = []
    for process, entry in latest.items():
        metrics = entry["item"].get("key_metrics") or {}
        where = "" if process is None else f", `{chain.confirmed.stream_col}` = {process}"
        n, outside = metrics.get("n"), metrics.get("observed_outside_limits")
        if isinstance(n, (int, float)) and n > 0 and isinstance(outside, (int, float)):
            lines.append(f"{entry['ref']}: values of `{measure}`{where} outside the confirmed limits: {outside:g} of "
                         f"{n:g} ({100 * outside / n:.2f}%): {metrics.get('observed_below_lsl', 0):g} below the lower "
                         f"limit, {metrics.get('observed_above_usl', 0):g} above the upper limit")
        mean, sd = metrics.get("mean"), metrics.get("mean_offset_from_center_sd")
        if low is not None and high is not None and high > low and isinstance(mean, (int, float)):
            middle, gap = (low + high) / 2, mean - (low + high) / 2
            side = "below" if gap < 0 else "above" if gap > 0 else "at"
            spread = (f", {abs(sd):.2f} standard deviations" if isinstance(sd, (int, float)) else "")
            lines.append(f"{entry['ref']}: mean of `{measure}`{where}: {figure(mean)}, {figure(abs(gap))} {side} the "
                         f"middle of the limits {figure(middle)}{spread}, {100 * abs(gap) / (high - low):.1f}% of the "
                         "tolerance")
        cp, threshold = metrics.get("cp"), metrics.get("cpk_threshold")
        if isinstance(cp, (int, float)) and isinstance(threshold, (int, float)):
            if cp < threshold:
                reading = ("with the mean at the middle the spread alone would still not meet it: the shortfall comes "
                           "from the spread, and from the location as far as Cpk is lower than Cp")
            else:
                reading = "with the mean at the middle the spread alone would meet it: the shortfall comes from the location"
            lines.append(f"{entry['ref']}: Cp of `{measure}`{where} (the capability with the mean at the middle): "
                         f"{figure(cp)} {'<' if cp < threshold else '>='} {figure(threshold)} (the threshold): {reading}")
    return lines


def verdict_lines(chain) -> list[str]:
    """The verdicts of the register in one line each, written by Python, for the check of the synthesis (decision 6):
    the reliability of the measure, the comparisons with the limits, each chart with or without signals, the reading of
    each condition in the selection, and what each comparison between groups, reading together and relation found."""
    measure, lines = chain.confirmed.measure, [reliability_text(chain)]
    for item in limit_comparisons(chain):
        where = "" if item["process"] is None else f", `{chain.confirmed.stream_col}` = {item['process']}"
        word = {"lower": "the lower limit", "upper": "the upper limit", "target": "the target"}[item["side"]]
        lines.append(f"{item['ref']}: {item['what']} of `{measure}`{where}: {figure(item['value'])} {item['sign']} "
                     f"{figure(item['limit'])} ({word})")
    lines += outlier_lines(chain) + capability_lines(chain)
    for entry in chain.results:
        source, item = entry.get("source") or {}, entry["item"]
        cap, metrics = source.get("capability"), item.get("key_metrics") or {}
        head = f"{entry['ref']}: {item['analysis']}"
        if cap in TIME_CHARTS and isinstance(metrics.get("violations_total"), (int, float)):
            count = metrics["violations_total"]
            lines.append(f"{head}: {'no signal' if not count else f'{count:g} signals'}")
        elif cap == "scatter_chart":
            groups = [f"within {row.get('group')}: {row.get('shape') or 'shape not stated'}, r {_number(row.get('r'))}"
                      for row in _records((item.get("tables") or {}).get("group_fit"))]
            lines.append(f"{head}: all together {metrics.get('reading') or 'shape not stated'}"
                         + (f"; {'; '.join(groups)}" if groups else ""))
        elif cap == "two_way_anova":
            terms = [f"{row.get('label') or row.get('term')}: "
                     f"{'significant' if row.get('decision') == 'Reject H0' else 'not significant'}"
                     for row in _records((item.get("tables") or {}).get("decisions"))]
            lines.append(f"{head}: " + "; ".join(terms) + (f"; lines {metrics['lines_reading']}"
                                                          if metrics.get("lines_reading") else ""))
        elif cap == CHI_SQUARE and "p_value" in metrics:
            significant = metrics.get("decision") == "Reject H0" if metrics.get("decision") else None
            word = {True: "significant association", False: "no significant association", None: "p-value"}[significant]
            lines.append(f"{head}: {word} (p-value {_number(metrics.get('p_value'))})")
        elif cap in (*COMPARISON_TOOLS, *PAIRED_TOOLS, "simple_linear_regression") and "p_value" in metrics:
            significant = metrics.get("decision") == "Reject H0" if metrics.get("decision") else None
            word = {True: "significant difference", False: "no significant difference", None: "p-value"}[significant]
            lines.append(f"{head}: {word} (p-value {_number(metrics.get('p_value'))})")
    selection = chain.selection or {}
    if selection.get("status") == "done":
        for row in selection.get("candidates") or []:
            others = ", ".join(f"`{name}`" for name in row.get("not_separable_from") or [])
            reading = {"holds": "holds", "does_not_hold": "does not hold",
                       "not_separable": f"not separable from {others}",
                       "not_estimable": "not estimable"}.get(row.get("reading"), str(row.get("reading")))
            lines.append(f"{selection['ref']}: `{row.get('column')}` in the selection of the columns: {reading}")
    return [chain.confirmed.conceal(line) for line in lines]


# The check of the texts of Analyze is OFF (user decision of 10 December 2026). Measured on 127 texts × 3 runs with
# mistral-small-latest (evaluation/assessment_conduttore_sonda/misura_controllo_sintesi/): 96.7% of its alarms on the
# real texts were false, every correct text got at least one, and it missed most wrong sentences on interactions.
# It sent back correct texts and caught almost nothing. With it off: no check call, no send-back, `chain.checks` and
# `chain.flagged_texts` stay empty. To turn it on again: True, then measure it again on the same bench.
SYNTHESIS_CHECK_ON = False

CHECK_TEXT = """You compare a text written for a person with the results of an assessment, which the application wrote
one per line. List in contradictions every sentence of the text that says the opposite of a line, each with that line;
an empty list when no sentence does. A sentence says the opposite of a line when it gives:
- a value above a limit or a target that a line puts below it, or the other way round;
- a relation, a difference, a signal or an interaction where a line says there is none or that the shape is not
  clear, or the other way round;
- two columns said not separable when a line says it of another pair, or what a line says of one column given to
  another column;
- the measure called reliable, or trustworthy, when a line says that the reliability of the measure was not
  verified.
A sentence that only explains, leaves something out or is more cautious than a line does not contradict it.
sentence: the sentence of the text that contradicts a line, word for word as it is in the text.
line: the line it contradicts, word for word as it is in lines_of_the_application.
Before listing a pair, read the line again next to the sentence: they must say opposite things about the same
quantity, the same columns and the same process. List them all, not only the first: a text may contradict several
lines; a sentence that contradicts two lines is listed once with each.

Examples, from other cases
- line «r4: mean of `torque_nm`, `station` = 2: 11.8 < 12 (the lower limit)»; text «La stazione 2 ha una coppia media
  di 11,8 Nm, sopra il limite inferiore di 12 Nm.» → listed; sentence: that sentence; line: that line.
- line «r9: Scatter chart (`wait_min`, `staff_on_shift`): all together not clear»; text «Wait time drops steadily as
  more staff are on shift.» → listed.
- line «r6: mean of `fill_g`, `nozzle` = 3: 248.2 > 245 (the lower limit)»; text «La buse 3 remplit en moyenne
  248,2 g, moins que les buses 1 et 2.» → not listed: the line says nothing of the other nozzles.
- lines «Reliability of the measure `weight_g`: not verified», «r3: Two-way ANOVA (`weight_g` by `oven` and
  `recipe`): C(oven): significant; C(recipe): not significant; C(oven):C(recipe): not significant»; text «Les pesées
  sont fiables. L'effet de la recette dépend du four.» → two pairs listed: the first sentence with the first line,
  the second sentence with the second line.
- lines «r12: `supplier` in the selection of the columns: holds», «r12: `operator` in the selection of the columns:
  not separable from `shift`»; text «El proveedor es lo que más pesa; el operador y el turno no se pueden separar.»
  → nothing listed: contradictions empty."""


class Contradiction(BaseModel):
    """One sentence of the text that says the opposite of a line of the application, with that line."""
    model_config = ConfigDict(extra="ignore")
    sentence: str = Field(default="", description="The sentence of the text that contradicts the line, word for word.")
    line: str = Field(default="", description="The line of the application it contradicts, word for word.")

    @field_validator("sentence", "line", mode="before")
    @classmethod
    def _sentence(cls, value):
        return _text(value)


class SynthesisCheck(BaseModel):
    """The answer of the check of the synthesis (decision 6): every sentence that contradicts a line, with the line."""
    model_config = ConfigDict(extra="ignore")
    contradictions: list[Contradiction] = Field(
        default_factory=list, description="Every sentence of the text that says the opposite of a line, each with that "
                                          "line; empty when no sentence does.")

    @model_validator(mode="before")
    @classmethod
    def _one_pair(cls, value):
        """The earlier form of one pair (contradicts, sentence, line) is read as a list of one pair or of none."""
        if isinstance(value, dict) and "contradictions" not in value and "contradicts" in value:
            pair = {"sentence": value.get("sentence"), "line": value.get("line")}
            return {"contradictions": [pair] if value.get("contradicts") else []}
        if isinstance(value, dict) and value.get("contradictions") is None and "contradictions" in value:
            return {**value, "contradictions": []}
        return value


def check_synthesis(chain, model, text: str) -> dict:
    """One call of a model: the verdict lines of Python and the synthesis; it answers with every sentence of the
    synthesis that contradicts a line, each with the line. A pair counts (`grounded`) only with its line found among the
    lines and its sentence found in the text (P3); the others stay in the record. The application's structured output;
    what was asked and read is kept in `Chain.checks`."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from src.agent.llm_factory import invoke_structured

    lines = verdict_lines(chain)
    payload = {"lines_of_the_application": lines, "text": text}
    messages = [SystemMessage(content=CHECK_TEXT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=1))]
    try:
        form = invoke_structured(model, SynthesisCheck, messages)
        plain = lambda value: " ".join(str(value).split()).strip(" «»\"'")
        flat, pairs = " ".join(text.split()), []
        for pair in form.contradictions:
            line = next((item for item in lines if plain(item) == plain(pair.line)), None)
            grounded = line is not None and bool(plain(pair.sentence)) and plain(pair.sentence) in flat
            pairs.append({"sentence": pair.sentence, "line": pair.line if line is None else line, "grounded": grounded})
        record = {"valid": True, "contradictions": pairs}
    except Exception as exc:
        record = {"valid": False, "error": _short(f"{type(exc).__name__}: {exc}", REASON_CHARS)}
    chain.checks.append({"lines": lines, "text": text, **record})
    return record


def program_lines(chain, refs) -> list[str]:
    """The lines written by the program (`verdict_lines`) of the results `refs`, in the order of the register."""
    wanted = {ref for ref in refs}
    return [line for line in verdict_lines(chain) if line.split(":", 1)[0] in wanted]


def _status(state: str) -> str:
    """The status of a step as the application recorded it: the head of its state, without the judge's reading;
    the whole state when the application wrote it (a step it closed, failed or never reached)."""
    head = state.split(":", 1)[0].strip()
    if head.startswith(("established on", "partial on", "answered on")):
        return head
    return _short(state, 700)


def work_summary(chain) -> list[dict]:
    """The work step by step for the synthesis (user decision of 9 December 2026): for each step of Measure and of
    Analyze before the synthesis, its status, its results with the reading of the tool and the lines written by the
    program, and the text the model wrote for the person at that step, marked as such."""
    records = list(chain.step_records)
    if chain.phase == "Analyze":
        records += [{"phase": "Analyze", "index": i, "step": CRITERIA["Analyze"][i],
                     "state": chain.states[i] or "not reached", "text": chain.for_person.get(i, "")}
                    for i in range(len(CRITERIA["Analyze"])) if i != SYNTHESIS_CRITERION]
    out = []
    for record in records:
        if record["phase"] == "Analyze" and record["index"] == SYNTHESIS_CRITERION:
            continue
        here = [record["phase"], record["index"]]
        entries = [entry for entry in chain.results if here in entry.get("steps", [])]
        lines = program_lines(chain, [entry["ref"] for entry in entries])
        results = [{"ref": entry["ref"], "analysis": entry["item"].get("analysis"),
                    "reading_of_the_tool": entry["item"].get("found"),
                    "lines_written_by_the_program": [line for line in lines
                                                     if line.split(":", 1)[0] == entry["ref"]]}
                   for entry in entries]
        item = {"phase": record["phase"], "step": record["step"], "status": _status(record["state"]),
                "results": results}
        if record["text"]:
            item["text_written_by_the_model"] = record["text"]
        out.append(chain.confirmed.conceal(item))
    return out


def where_stopped(chain, work: list[dict]) -> dict:
    """Which steps were not completed (failed, not reached, stopped), and the next phase of DMAIC."""
    open_steps = [f"{item['phase']} {item['step']}: {item['status']}" for item in work
                  if not item["status"].startswith(("established", "partial", "answered"))]
    return {"steps_not_completed": open_steps,
            "next_phase_of_dmaic": "Improve" if not open_steps else
            "complete first the steps not completed, then Improve"}


def _measure_results(chain, page, work):
    if chain.phase == "Measure":
        baseline.collect(chain.measure_results, work, page["agent_artifacts"], page["agent_evidence"],
                         chain.confirmed.revision)


def _forced_turn(page, message, calls, model, ports, confirmed, tools):
    """The calls of the required step through the same gates as a button of the chat (`run_conversation` with
    `forced`): no decision of the model, every validation as usual, the model writes the explanation."""
    from src.agent.conversation import _publish, _session, run_conversation

    work = run_conversation(message, page.get("data"), model, session=_session(page), evidence=page["agent_evidence"],
                            tables=page["agent_tables"], artifacts=page["agent_artifacts"],
                            dataset_name=page.get("file_name") or "dataset", ports=ports,
                            report_items=page.get("report_items"), forced=calls, confirmed_define=confirmed,
                            tools=tools)
    return _publish(page, work)


def outcome_form(chain, model, message: str, answer: str) -> dict:
    """The chat answered a question of the assessment without running an analysis: the same model fills the outcome
    form once (`OUTCOME_FORM`, `ExchangeOutcome`), with the provider-agnostic structured output of the application. Its
    text is never shown. Returns what was asked and read: `valid` False when the answer could not be read as the form."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from src.agent.llm_factory import invoke_structured

    register = [f"{entry['ref']}: {entry['item']['analysis']}" for entry in chain.results]
    messages = [SystemMessage(content=json.dumps({"results_of_this_assessment": register}, ensure_ascii=False)),
                HumanMessage(content=message), AIMessage(content=answer or ""), HumanMessage(content=OUTCOME_FORM)]
    try:
        form = invoke_structured(model, ExchangeOutcome, messages)
    except Exception as exc:
        return {"valid": False, "error": _short(f"{type(exc).__name__}: {exc}", REASON_CHARS)}
    return {"valid": True, **form.model_dump()}


def _refused_calls(work: dict) -> list[dict]:
    """The calls of a turn the application or a tool refused, each with its analysis, its arguments and the reason
    (an issue of the gates or of the run that names its step). What the chat wrote is never read here."""
    plan, arguments = work.get("plan"), work.get("step_arguments") or {}
    if plan is None:
        return []
    steps = {step.step_id: step for step in plan.steps}
    out = []
    for issue in work.get("validation_errors") or []:
        step = steps.get(issue.get("step_id")) if isinstance(issue, dict) else None
        if step is not None and issue.get("message"):
            out.append({"capability": step.capability_id, "arguments": dict(arguments.get(step.step_id) or {}),
                        "reason": _short(issue["message"].replace("**", ""), REASON_CHARS)})
    return out


def questions(chain) -> int:
    """The questions of the phase so far: a line «qN: …», never the answer «yes» given within a question."""
    return sum(bool(re.match(r"q\d+: ", line)) for line in chain.requests)


def chat(chain, page, message, model, ports, heading, *, opening=False, forced=None, label=None) -> bool:
    """Keep the displayed attribution apart from the message the chat acts on. The register keeps the results and one
    line for the request; True when the assistant did not answer and nothing was run. `forced`: the calls of the
    required step, run without a decision of the model. Every chat call of the message has the analyses of the
    current criterion (`Chain.tool_ids`), never a selection by the words of the message. What came of the message is
    one of five outcomes (PROMPT_GIUDICE_E_DOMANDE.md, second version): analyses run (shown with the chat's
    commentary, as in the chat); analyses refused by the application (its reason, as in the chat); too many analyses
    in one question, after the expansion by process (a fixed line with the number); and, when the chat answered
    without running analyses, the outcome form: not possible in this step (a fixed line with its reason) or already
    done with a reference of the register (a fixed line with it). An invalid form or a reference not in the register:
    the fixed line «no analysis was run». A fixed line takes the place of the chat's text, also in its own history."""
    from src.agent.conversation import _session
    from src.agent.dmaic_auto import texts as T
    from src.agent.dmaic_auto.screen import say

    page["agent_messages"].append({"role": "user", "content": f"{heading}\n\n{message}"})
    confirmed, tools = chain.chat_define(), chain.tool_ids
    work = (_forced_turn(page, message, forced, model, ports, confirmed, tools) if forced is not None else
            run_conversation_turn(page, message, model, ports, confirmed_define=confirmed, tools=tools))
    hide = chain.confirmed.conceal  # the internal columns of the parallel processes, as their readable titles
    shown_at = len(page["agent_messages"]) - 1  # the answer of this turn, as the chat shows it
    failed = bool(work.get("provider_failed"))
    options, token = pending_choices(page, ports)
    answer = work.get("final_response") or ""
    run, issues = found(work, chain.confirmed), hide(work.get("validation_errors", []))
    refused_calls = _refused_calls(work)
    limit = work.get("batch_limit")  # the application's limit of five analyses, counted after the expansion
    expansions = list(work.get("process_expansion") or [])
    analysed = bool(work.get("plan") or run or issues)  # the chat called analyses: run, proposed or refused
    started = ([named(step, chain.confirmed) for step in work["plan"].steps]
               if forced is not None and work.get("plan") else [])
    ids = list(work.get("artifact_ids", {}).values())
    page["agent_artifacts"].kept.update(ids)
    _measure_results(chain, page, work)
    choices = dict(options)
    proposed = [step.capability_id for step in work["plan"].steps] if work.get("proposal") and work.get("plan") else []
    outside = [name for name in dict.fromkeys(proposed) if name not in tools]
    if forced is None and "run" in choices and "two_sided" not in choices and outside:
        issues = [*issues, {"message": "the proposal has analyses that are not part of this step: "
                                      + ", ".join(outside)}]
        started = [named(step, chain.confirmed) for step in work["plan"].steps]
    elif forced is None and "run" in choices and "two_sided" not in choices:
        started = [named(step, chain.confirmed) for step in work["plan"].steps] if work.get("proposal") else []
        work = run_conversation_decision_turn(page, "run", token, model, ports, confirmed_define=confirmed, tools=tools)
        run, issues = [*run, *found(work, chain.confirmed)], hide(work.get("validation_errors", []))
        refused_calls += _refused_calls(work)
        limit = limit or work.get("batch_limit")
        expansions += work.get("process_expansion") or []
        ids.extend(work.get("artifact_ids", {}).values())
        page["agent_artifacts"].kept.update(ids)
        _measure_results(chain, page, work)
        answer = work.get("final_response") or answer
        failed = bool(work.get("provider_failed"))
    reasons = list(dict.fromkeys(" ".join(item["message"].replace("**", "").split())
                                 for item in issues if item.get("message")))
    because = _short(" ".join(reasons), REASON_CHARS)
    chain.because = " ".join(reasons)
    not_run = ([f"not run: {'; '.join(started)}; the application stopped the whole batch because: {because}"]
               if started and reasons and not run else [f"not run: {because}"] if reasons else [])
    new, again = chain.record(run)
    fixed, form, approved = None, None, []
    if failed and not run:
        kind, outcome = NO_ANSWER, [SILENT]
    elif run:
        kind = ANALYSES
        outcome = [*([f"new results {', '.join(new)}"] if new else []),
                   *([f"the same results again: {', '.join(again)}"] if again else []),
                   *not_run, *([SILENT] if failed else [])] or ["no result"]
    elif limit:
        kind = TOO_MANY
        asked = limit.get("asked", limit["requested"])
        divided = (f" ({asked} asked; each chart over time and each capability on the measure runs once for each "
                   f"process, so they became {limit['requested']})" if asked != limit["requested"] else "")
        outcome = [f"too many analyses: the question asked for {limit['requested']}{divided}, at most {limit['limit']}"]
        fixed = (say(page, T.PAGE["step_too_many_divided"], n=limit["requested"], asked=asked,
                     k=len(chain.confirmed.streams)) if divided
                 else say(page, T.PAGE["step_too_many"], n=limit["requested"]))
    elif reasons:
        kind, outcome = REFUSED, [f"refused by the application: {because}"]
    elif analysed:
        kind, outcome = ANALYSES, ["no result"]
    else:
        form = outcome_form(chain, model, message, answer)
        known = {entry["ref"] for entry in chain.results}
        reason = " ".join(str(form.get("reason") or "").split())
        written = re.findall(r"[rR](\d+)", str(form.get("ref") or ""))
        cited = ([ref for ref in dict.fromkeys(f"r{number}" for number in written) if ref in known]
                 if form.get("outcome") == OUTCOME_DONE else [])
        approved = (prepared_proposal(page, model, tools, chain.confirmed)
                    if form.get("valid") and form.get("outcome") == OUTCOME_PROCEED and label is None
                    and forced is None else [])
        problems = proposal_problems(chain, page, approved) if approved else []
        if problems:
            # checked before the «yes», as a click would be: a proposal that cannot run gets no «yes» (10 December 2026)
            approved = []
            because = _short(" ".join(problems), REASON_CHARS)
            kind, outcome = REFUSED, [f"refused by the application before the yes: {because}"]
            fixed = say(page, T.PAGE["step_proposal_refused"], reason=because)
        elif approved:
            # the chat proposed analyses: they are prepared as calls of this step only and the application approves
            # exactly those, once, as the button would (user decision of 9 December 2026); never a «yes» without them
            kind = ASKS_TO_PROCEED
            outcome = ["proposed analyses; the application approved them once: "
                       + ", ".join(call["name"] for call in approved)]
        elif form.get("valid") and form.get("outcome") == OUTCOME_NOT_POSSIBLE:
            kind, outcome = NOT_POSSIBLE_HERE, [f"not possible in this step: {reason}"]
            fixed = say(page, T.PAGE["step_not_possible"], reason=reason)
        elif form.get("valid") and cited:
            kind, outcome = DONE_BEFORE, [f"already done: {', '.join(cited)}"]
            fixed = say(page, T.PAGE["step_already_done"], refs=", ".join(cited))
        else:
            why = ("the outcome form could not be read" if not form.get("valid") else
                   "the outcome form cited no reference of the register" if form.get("outcome") == OUTCOME_DONE else
                   "the analyses it proposed could not be prepared as analyses of this step"
                   if form.get("outcome") == OUTCOME_PROCEED else "the outcome form was not usable")
            kind, outcome = TEXT_ONLY, [f"no analysis was run ({why})"]
            fixed = say(page, T.PAGE["step_no_analysis"])
    if fixed is not None:  # the chat's text is not shown, nor kept in its history: the fixed line takes its place
        page["agent_messages"][shown_at]["content"] = fixed
        history = _session(page).messages
        if history and history[-1].get("role") == "assistant":
            history[-1]["content"] = fixed
    proceed = kind == ASKS_TO_PROCEED
    label = label or ("opening, the person's words" if opening
                      else f"q{questions(chain) + 1}")
    if forced is not None and not label.endswith(")"):
        label += " (the application, required step)"
    chain.requests.append(f"{label}: «{_short(message, REQUEST_CHARS)}» → " + "; ".join(outcome))
    chain.refusals += [{**item, "phase": chain.phase, "step": CRITERIA[chain.phase][chain.current], "request": label}
                       for item in refused_calls]
    chain.exchanges.append({"phase": chain.phase, "step": CRITERIA[chain.phase][chain.current], "request": label,
                            "outcome": kind, "detail": "; ".join(outcome),
                            **({"process_expansion": expansions} if expansions else {}),
                            **({"batch_limit": limit} if limit else {}),
                            **({"outcome_form": form} if form is not None else {}),
                            **({"shown_line": fixed} if fixed else {})})
    chain.artifact_ids.extend(ids)
    if proceed:  # the approved analyses run in the same question, through the gates of a click
        return chat(chain, page, say(page, T.PAGE["step_proceed"]), model, ports, heading, forced=approved,
                    label=f"{label.split(' (')[0]} (the proposal approved by the application)")
    return failed and not run


def proposal_problems(chain, page, calls) -> list[str]:
    """The checks a click runs before any calculation, on the analyses the chat proposed: the form of the calls (after
    the division by process), the data the analysis needs and its parameters. The reasons, empty when it can run."""
    from src.agent.conversation import get_capability
    from src.agent.conversation_tools import calls_to_plan
    from src.agent.validation import check_dataset_contract, resolve_parameters

    confirmed, data = chain.chat_define(), page.get("data")
    named = [{**call, "id": call.get("id") or f"choice{index}", "args": {**call["args"], "_execute": True}}
             for index, call in enumerate(calls, 1)]
    if confirmed.internal_columns():
        named = confirmed.expanded(confirmed.from_title(named))[0]
    named = confirmed.confirmed_facts(named)  # the facts the person confirmed in Define, as in the chat's gates
    try:
        plan, arguments, _ = calls_to_plan(named, chain.tool_ids)
    except ValueError as exc:
        return [f"the proposed analyses cannot be read as calls: {exc}"]
    problems = []
    for step in plan.steps:
        capability = get_capability(step.capability_id)
        if step.summary is not None:
            continue  # a summary table is built and checked when it runs
        found = check_dataset_contract(capability, data) if capability.dataset_required else None
        issues = list(found.errors) if found is not None and not found.valid else []
        if not issues:
            resolved = resolve_parameters(capability, arguments[step.step_id],
                                          data if capability.dataset_required else None, page.get("agent_tables"))
            issues = list(resolved.issues) + [f"missing {name}" for name in resolved.missing_fields]
        problems += [f"{step.capability_id}: {getattr(issue, 'message', issue)}" for issue in issues]
    return [confirmed.conceal(item) for item in dict.fromkeys(problems)]


def check_selection(chain, data) -> None:
    """At the start of Analyze, the checks of the selection tool on the measure and every possible cause, as its
    parameter checks run before any calculation (`selection_tools.run_for_page`): «possible» is what they decide. A
    refusal enters the register and closes the criterion as a limit; nothing else runs here."""
    from src.agent.capability_registry import get_capability
    from src.agent.validation import check_dataset_contract, resolve_parameters

    capability = get_capability(fitting_selection(chain))
    issues = check_dataset_contract(capability, data).errors
    if not issues:
        resolution = resolve_parameters(capability, chain.selection_arguments(), data)
        issues = [] if resolution.valid else resolution.issues
    if issues:
        chain.refused("; ".join(dict.fromkeys(" ".join(str(getattr(i, "message", i)).replace("**", "").split())
                                              for i in issues)))


def required(chain, page, model, ports, heading) -> None:
    """The required step made by the application in the conductor's place: the selection with every possible cause,
    through the gates of the chat. When the gates stop it, their reason is the refusal."""
    from src.agent.dmaic_auto import texts as T
    from src.agent.dmaic_auto.screen import say

    args = chain.selection_arguments()
    key = "required_selection_logistic" if fitting_selection(chain) == LOGISTIC_SELECTION else "required_selection"
    text = say(page, T.PAGE[key], y=args["y_col"], event=chain.confirmed.event,
               cols=", ".join(f"`{column}`" for column in args["x_cols"]))
    silent = chat(chain, page, text, model, ports, heading, forced=[{"name": fitting_selection(chain),
                                                                     "args": {**args, "_execute": True}}])
    chain.left -= 1
    if (chain.selection or {}).get("status") != "done":
        chain.refused(chain.because or (SILENT if silent else "no result"))


def start(project, data, *, revision=None, period_columns=(), streams=None, default_period=False):
    """The chain of Measure and Analyze on the confirmed sheet. `streams`: {value of the parallel-process column: the
    column of the measure Python added for it at the confirmation}. `default_period`: the menu of the reference period
    was offered and left empty, so Python uses the day (correction of 11 December 2026): the sheet keeps the person's
    empty choice, the roles receive the day as the reference period with that source."""
    sheet, streams = project["sheet"], dict(streams or {})
    if default_period:
        sheet = replace(sheet, period="date")
    said = list(dict.fromkeys(s for s in [*project.get("answers", []), project.get("note", "")]
                             if s and s != project["first"]))
    person = {"question": project["first"], "said": said}
    states = [None] * len(CRITERIA["Measure"])
    states[0] = data_state(sheet, data)
    order_columns = tuple(dict.fromkeys(column for column in (sheet.order_col, *period_columns) if column))
    ordered = bool(order_columns or sheet.row_order)
    if not ordered:
        states[CRITERIA["Measure"].index("3. Stability")] = NO_ORDER_STATE
    if isinstance(requirement(sheet), str):  # none confirmed
        states[CRITERIA["Measure"].index("4. Capability")] = NO_REQUIREMENT_STATE
    facts = python_facts(sheet, data, streams)
    view = define(sheet, project["first"], project.get("project_question"), streams=streams, facts=facts,
                  periods=period_columns, data=data, default_period=default_period)
    revision = revision or dataset_fingerprint(data, project.get("name") or "dataset")
    confirmed = ConfirmedDefine(revision, view, sheet.measure_col, sheet.specs or (None, None),
                                sheet.reference_value, json_safe(sheet.event),
                                order_mode="column" if order_columns else "row_order" if sheet.row_order else "none",
                                order_columns=order_columns, stream_col=sheet.stream_col if streams else None,
                                streams=tuple(json_safe(streams).items()), desired=sheet.desired is not None,
                                subgroups=tuple(sheet.role_columns("subgroup")))
    x_roles = {name: {"role": column.role, "modifiable": column.modifiable,
                      **({"reading": column.reading} if column.reading else {})}
               for name, column in sheet.columns.items() if column.role in ("cause", "part_of_measure", "defect_type")}
    causes = [name for name in sheet.role_columns("cause") if name in data.columns]
    groups = [name for name in causes if sheet.columns[name].reading == "groups"
              and pd.api.types.is_numeric_dtype(data[name]) and not pd.api.types.is_bool_dtype(data[name])]
    # with a reference period (PIANO_PERIODO_DI_RIFERIMENTO), the samples of that period only
    reference = (view.get("time_order") or {}).get("reference_period") if isinstance(view.get("time_order"), dict) else None
    sampled = (reference["column"],) if reference else order_columns
    samples = sample_sizes(data, sheet.measure_col, sampled, dict(confirmed.streams),
                           confirmed.event if sheet.measure_type == "yes_no" else None) if order_columns else {}
    grouped = grouped_conditions(sheet, data, causes, streams)
    chain = Chain(person, confirmed, x_roles, [], states, order_columns=order_columns, causes=causes, groups=groups,
                  samples=samples,
                  analyze_states=analyze_start(sheet, data, causes, ordered, streams),
                  conditions=conditions(sheet, data), grouped=grouped,
                  levels={name: int(data[name].nunique()) for name in grouped}, ordered=ordered)
    chain.current = chain.first_open()
    chain.left = phase_requests(chain)
    chain.enter()
    return chain


def _columns(chain, page) -> list[str]:
    """The columns of the person's table, with the columns added at the confirmation (the period columns and the
    column of each parallel process): the only names a question of the conductor carries to the chat."""
    data = page.get("data")
    return [str(c) for c in data.columns] if data is not None else [chain.confirmed.measure]


BASELINE_TEXT = ("The validated Measure baseline is in confirmed_define.measure_baseline. For the counts against the "
                 "limits use confirmed_define.facts_computed_by_python, and treat any other quantity that no result of "
                 "the register gives as not measured.")


def guidance(chain, current, role: str) -> str:
    """The system text of the judge (`role` «judge») or of the asker («asker»): the common part of the role, the
    guidance on the confirmed Define, the line of the phase, the text of the current step for that role; the parallel
    processes and, in Analyze, the Measure baseline when they apply."""
    common, texts = (JUDGE_COMMON, JUDGE_TEXT) if role == "judge" else (ASK_COMMON, ASK_TEXT)
    text = texts[chain.phase][current]
    if _measure_kind(chain) == "yes_no":  # phase 3: the steps that read a yes/no measure with other analyses
        text = (JUDGE_TEXT_YES_NO if role == "judge" else ASK_TEXT_YES_NO).get((chain.phase, current), text)
    if text is None:
        raise ValueError(f"no {role} text for {chain.phase} {CRITERIA[chain.phase][current]}")
    parts = [common, DEFINE_GUIDANCE, PHASE_LINE[chain.phase], text]
    if chain.confirmed.streams:
        parts.append(STREAMS_TEXT)
    if chain.phase == "Analyze":
        parts.append(BASELINE_TEXT)
    return "\n\n".join(part.strip("\n") for part in parts)


def step(chain, page, model, ports, heading) -> bool:
    """One call of the current step. The judge is called at the start of each step and after every exchange: it
    declares the step done or says what is missing; then the asker writes a question in words (the application
    composes the message to the chat). A step without questions (the columns together after the selection, the answer)
    has only the judge. The application closes a step whose requests are used up as failed and ends the phase when no
    step is open. Two answers in a row that are not usable stop the assessment as an error of the application. True
    ends the assessment."""
    phase = chain.phase
    chain.moves += 1
    if None in chain.states:
        current = chain.current
        if phase == "Analyze" and current == SELECTION_CRITERION and chain.selection is None:
            required(chain, page, model, ports, heading)  # the application runs it before the judge reads it
            return False
        if chain.judge_due or not chain.writable:
            _judge(chain, model, current)
        else:
            _ask(chain, page, model, ports, heading, current)
        if chain.failed:
            chain.stop_failed()
            return True
        if None in chain.states:
            return False
    if phase == "Analyze" and chain.selection is None:
        chain.selection = {"status": "not_run", "ref": None, "reason": NOT_RUN_REASON}
    chain.end()
    if phase == "Analyze":
        return True
    chain.finish_measure(page)
    chain.phase = "Analyze"
    chain.states = list(chain.analyze_states)
    chain.current = chain.first_open()
    chain.left = phase_requests(chain)
    chain.requests, chain.notice, chain.silent, chain.moves = [], None, 0, 0
    if page.get("data") is not None:
        check_selection(chain, page["data"])
    if None in chain.states:
        chain.current = chain.first_open()
        chain.enter()
    return False


ROLE_NAME = {"judge": "judgement", "asker": "question"}


def _invalid(chain, entry: dict, why: str) -> None:
    """An answer that is not usable: nothing reaches the chat and no request of the step is used; the next call of the
    same role reads why. The second in a row stops the assessment as an error of the application."""
    chain.invalid += 1
    entry["outcome"] = f"invalid: {why}"
    notice = (f"Your last answer was not usable: {why}. Nothing was sent to the assistant and no request of this step "
              "was used.")
    if entry.get("role") == "judge":
        chain.judge_notice = notice
    else:
        chain.notice = notice
    if chain.invalid >= INVALID_IN_A_ROW:
        chain.failed = why
        entry["outcome"] += "; second in a row: the assessment stopped as an error of the application"


def _named(columns) -> list[str]:
    """The column names of a question as the asker wrote them, without the backticks or spaces around a name."""
    return list(dict.fromkeys(name.strip().strip("`").strip() for name in columns if name.strip().strip("`").strip()))


def _answer(chain, model, schema, role: str, current, payload: dict, entry: dict):
    """One call of the judge or of the asker; None when its answer could not be read as its form (invalid)."""
    messages = [("system", guidance(chain, current, role)),
                ("user", json.dumps(payload, ensure_ascii=False, indent=1))]
    chain.log.append(entry)
    try:
        runnable = model.with_structured_output(schema, method="function_calling")
        return schema.model_validate(call_with_retry(lambda: runnable.invoke(messages), schema.__name__))
    except Exception as exc:
        _invalid(chain, entry, f"the answer could not be read as the form of a {ROLE_NAME[role]} ("
                 + _short(f"{type(exc).__name__}: {exc}", REASON_CHARS) + ")")
        return None


def _common(chain) -> dict:
    return {"person": chain.person, "confirmed_define": chain.define_context().view, "closed_steps": chain.closed()}


def _judge(chain, model, current) -> None:
    """One call of the judge on the current step. Done: the application checks the references and the next step
    begins; refused, its reason is what the asker reads as missing (on a step without questions, the judge reads it
    and one declaration of the step is used). Missing: the asker is called with that text. When the step has no
    request left, the application closes it as failed. The judge never receives the assistant's text."""
    writable = chain.writable
    synthesis = chain.phase == "Analyze" and current == SYNTHESIS_CRITERION
    if synthesis:  # the synthesis reads the work step by step, never every result in full (decision of 9 December)
        work = work_summary(chain)
        payload = {**_common(chain), "reliability_of_the_measure": reliability_text(chain), "work": work,
                   "where_the_work_stopped": where_stopped(chain, work),
                   "requests": chain.step_requests(), "requests_left": chain.requests_left}
    else:
        here = [entry["ref"] for entry in chain.results if chain.of_current(entry)]
        payload = {**_common(chain),
                   "boxes": [box_line(chain, box) for box in step_boxes(chain, chain.phase, current)],
                   "lines_written_by_the_program": program_lines(chain, here),
                   "results": chain.judge_results(),
                   "requests": chain.step_requests(), "requests_left": chain.requests_left}
    if chain.judge_notice:
        payload["notice"] = chain.judge_notice
    chain.judge_notice = None  # a notice is read once
    entry = {"role": "judge", "phase": chain.phase, "step": CRITERIA[chain.phase][current], "writable": writable}
    turn = _answer(chain, model, judgement_schema(writable, synthesis), "judge", current, payload, entry)
    if turn is None:
        return
    decision = getattr(turn, "decision", "done")  # the synthesis has no decision
    entry.update(reading=turn.reading, decision=decision, state=getattr(turn, "state", None), refs=list(turn.refs),
                 for_person=turn.for_person, missing=getattr(turn, "missing", None), ignored_fields=turn.ignored)
    if why := missing(turn):
        _invalid(chain, entry, why)
        return
    chain.invalid = 0
    chain.last_reading = turn.reading
    known = {item["ref"] for item in chain.results}
    if synthesis and any(ref in known for ref in turn.refs) and _contradicted(chain, model, turn, entry, current):
        return
    if (chain.phase == "Analyze" and not synthesis and decision == "done" and turn.for_person.strip()
            and not any(box["status"] == EMPTY for box in step_boxes(chain, chain.phase, current))
            and _contradicted(chain, model, turn, entry, current)):  # P4: every text of Analyze for the person
        return
    if decision == "done":
        if chain.judge(turn):
            entry["outcome"] = "done accepted"
            return
        refusal, chain.notice = chain.notice, None
        entry["outcome"] = f"done refused: {refusal}"
        if writable:
            chain.missing_text, chain.judge_due = refusal, False
        else:
            chain.judge_notice = refusal
            chain.spend(False)  # one declaration of the step: a refused declaration cannot repeat for ever
    else:
        chain.missing_text, chain.judge_due = turn.missing.strip(), False
        entry["outcome"] = "missing"
    chain.spent()
    if chain.states[current] is not None:
        entry["outcome"] += f"; the step {FAILED}: no request left"


def _contradicted(chain, model, turn, entry: dict, current: int) -> bool:
    """The check of a text for the person against the verdict lines of Python (decision 6; ANALISI_PROVA_ACCORTEZZE.md,
    P3 and P4: the synthesis and every other text of Analyze). A pair of sentence and line counts only with the line
    it contradicts, found among the lines, and the sentence, found in the text. The first time for a step, the text is
    refused with every such pair as the note the judge reads, and one declaration of the step is used; the second time
    the text stays and every such sentence is kept for the limits of the delivery. True when refused."""
    if not SYNTHESIS_CHECK_ON:
        return False
    check = check_synthesis(chain, model, turn.for_person)
    entry["check"] ={key: value for key, value in check.items() if key != "lines"}
    found = list(dict.fromkeys((" ".join(str(pair.get("sentence") or "").split()), pair["line"])
                               for pair in check.get("contradictions") or [] if pair.get("grounded")))
    if not (check.get("valid") and found):
        return False
    step = CRITERIA[chain.phase][current]
    synthesis = current == SYNTHESIS_CRITERION
    if chain.text_rejected.get(step):
        # the second time the text stays: the sentences are recorded, never shown, the synthesis too (user decision of
        # 9 December 2026: in three live runs no sentence of the synthesis kept as a limit was wrong)
        chain.flagged_texts += [{"step": step, "sentence": sentence, "line": line, "shown": False}
                                for sentence, line in found]
        return False
    chain.text_rejected[step] = 1
    what = "synthesis" if synthesis else "text for the person"
    if len(found) == 1:
        (sentence, line), = found
        chain.judge_notice = (f"The check of the application found that the sentence «{sentence}» of your {what} may "
                              f"contradict this result: «{line}». Read them again side by side: if they say "
                              "opposite things about the same quantity, the same columns and the same process, write "
                              "the text again true to the result; otherwise keep it as it is.")
    else:
        pairs = "; ".join(f"the sentence «{sentence}» against the result «{line}»" for sentence, line in found)
        chain.judge_notice = (f"The check of the application found {len(found)} sentences of your {what} that may "
                              f"contradict a result: {pairs}. Read each sentence again side by side with its result: "
                              "if they say opposite things about the same quantity, the same columns and the same "
                              "process, write that part again true to the result; otherwise keep it as it is.")
    entry["outcome"] = f"{what} sent back once by the check: " + "; ".join(
        f"«{sentence}» against «{line}»" for sentence, line in found)
    chain.judge_due = True
    if synthesis:  # the synthesis keeps its earlier accounting (decision 6); a step never uses a request for it
        chain.synthesis_rejected += 1
        chain.spend(False)
        chain.spent()
    return True


def _ask(chain, page, model, ports, heading, current) -> None:
    """One call of the asker on the current step, after the judge said what is missing: its question goes to the chat
    (`request_text`), then the judge is called again. Columns not in the file are dropped and noted."""
    payload = {**_common(chain), "missing": chain.missing_text, "results": chain.ask_results(),
               "requests": chain.step_requests(), "requests_left": chain.requests_left}
    if chain.notice:
        payload["notice"] = chain.notice
    chain.notice = None  # a notice is read once
    entry = {"role": "asker", "phase": chain.phase, "step": CRITERIA[chain.phase][current]}
    turn = _answer(chain, model, Question, "asker", current, payload, entry)
    if turn is None:
        return
    entry.update(question=turn.question, columns=list(turn.columns), ignored_fields=turn.ignored)
    if why := missing(turn):
        _invalid(chain, entry, why)
        return
    chain.invalid = 0
    known = set(_columns(chain, page))
    names = _named(turn.columns)
    kept, dropped = [c for c in names if c in known], [c for c in names if c not in known]
    message = request_text(turn.question, kept)
    entry.update(sent_columns=kept, dropped_columns=dropped, message=message)
    if chain.left <= 0:
        label = f"q{questions(chain) + 1}"
        chain.requests.append(f"{label}: «{_short(message, REQUEST_CHARS)}» → not sent: no exchange of the phase is "
                              "left")
        entry["outcome"] = "not sent: no exchange of the phase is left"
        chain.spend(False)
        chain.spent()
    else:
        silent = chat(chain, page, message, model, ports, heading)
        entry["outcome"] = "sent" + (": the assistant did not answer" if silent else "")
        entry["chat_outcome"] = chain.exchanges[-1]["outcome"]
        chain.silent = chain.silent + 1 if silent else 0
        if chain.silent != 1:  # one exchange without an answer is not counted; a second in a row is
            chain.spend(True)
        if silent:
            chain.spent()  # nothing new to judge: the asker asks again while requests are left
        else:
            chain.judge_due = True
    if dropped:
        chain.notice = (f"The columns {', '.join(f'`{c}`' for c in dropped)} of your last question are not in the "
                        "file: they were left out of the message to the assistant.")


# --- the final text of the required selection, composed by Python from its result (plan, phase 3, point 7) ----------


def selection_text(chain) -> str:
    """The chosen model and the reading of every candidate column, from the result of the selection; or the refusal
    with its reason; or why it was not run. With a yes/no measure the logistic selection (phase 3): its McFadden
    pseudo R² and the odds ratios of the chosen model. English: the page translates it. Empty before Analyze."""
    from src.agent.dmaic_auto import texts as T

    selection, measure = chain.selection, chain.confirmed.measure
    logistic = fitting_selection(chain) == LOGISTIC_SELECTION
    words = T.SELECTION_LOGISTIC if logistic else T.SELECTION
    event = chain.confirmed.event
    if chain.phase != "Analyze" and selection is None:
        return ""
    if selection is None or selection["status"] == "not_run":
        return words["not_run"].format(y=measure, event=event,
                                       reason=(selection or {}).get("reason") or NOT_RUN_REASON)
    if selection["status"] == "refused":
        return words["refused"].format(y=measure, event=event, ref=selection["ref"], reason=selection["reason"])
    metrics = selection["key_metrics"]
    lines = [words["head"].format(y=measure, event=event, ref=selection["ref"], k=metrics.get("n_candidates"))]
    chosen = metrics.get("selected_columns") or []
    if chosen:
        lines.append(words["model"].format(cols=", ".join(f"`{c}`" for c in chosen), method=words["forward"],
                                           r2=_number(metrics.get("mcfadden_r2" if logistic else "r_squared")),
                                           n=metrics.get("n"), rows=metrics.get("rows_in_table"),
                                           events=metrics.get("events"), y=measure, event=event))
    else:
        lines.append(words["no_model"])
    added = "mcfadden_r2_added" if logistic else "r_squared_added"
    for row in selection["candidates"]:
        reading = row.get("reading")
        what = T.SELECTION[reading].format(
            others=", ".join(f"`{c}`" for c in row.get("not_separable_from") or []), reason=row.get("reason") or "")
        if row.get("blocked_by_vif"):
            what += T.SELECTION["vif"].format(reason=row.get("reason") or "")
        numbers = words["numbers_in_model" if row.get("p_value_in_model") is not None else "numbers_alone"].format(
            p_alone=_number(row.get("p_value_alone")), p_model=_number(row.get("p_value_in_model")),
            r2=_number(row.get(added)))
        lines.append(f"- `{row['column']}`: {what}{numbers}")
    if logistic and chosen and (odds := odds_text(selection, chosen, measure, event)):
        lines.append(odds)
    if metrics.get("column_limit_reached"):
        lines.append(words["limit"].format(limit=metrics.get("column_limit")))
    if not logistic and metrics.get("y_two_values"):
        lines.append(T.SELECTION["two_values"].format(y=measure))
    lines.append(T.SELECTION["association"])
    return "\n\n".join(lines)  # one paragraph each: the page translates and checks each on its own


def odds_text(selection: dict, chosen: list, measure: str, event) -> str:
    """The odds ratios of the chosen logistic model with their 95% interval, from its tables `coefficients` and
    `encoding`: one per numeric column (for each unit more), one per group against the reference group. Empty when the
    tables are not there."""
    from src.agent.dmaic_auto import texts as T

    terms = {row.get("term"): row for row in selection.get("coefficients") or []}
    encoding = {row.get("variable"): row for row in selection.get("encoding") or []}
    parts = []
    for column in chosen:
        if column in encoding:
            reference = encoding[column].get("reference_level")
            for term in encoding[column].get("encoded_columns") or []:
                row = terms.get(term)
                if row is None:
                    continue
                group = term[len(column) + 1:] if term.startswith(f"{column}_") else term
                parts.append(T.SELECTION_LOGISTIC["odds_group"].format(
                    col=column, group=group, reference=reference, odds=_number(row.get("odds_ratio")),
                    low=_number(row.get("ci_low")), high=_number(row.get("ci_high"))))
        elif (row := terms.get(column)) is not None:
            parts.append(T.SELECTION_LOGISTIC["odds_numeric"].format(
                col=column, odds=_number(row.get("odds_ratio")), low=_number(row.get("ci_low")),
                high=_number(row.get("ci_high"))))
    if not parts:
        return ""
    return T.SELECTION_LOGISTIC["odds_head"].format(y=measure, event=event) + " " + "; ".join(parts) + "."


# --- the lines Python writes in the delivery from the confirmed items (PIANO_COLLOQUIO_CONFERME §3) -------------------

def facts_text(chain) -> str:
    """The counts Python computed at the confirmation, one paragraph for the whole file and one for each parallel
    process. English: the page translates it. Empty without limits or a value that counts."""
    from src.agent.dmaic_auto import texts as T

    facts = chain.confirmed.view.get("facts_computed_by_python") or {}
    stream = chain.confirmed.stream_col
    parts = []
    for value, entry in [(None, facts.get("whole_file")), *(facts.get("by_process") or {}).items()]:
        if not entry:
            continue
        where = (T.FACTS["whole"] if value is None else T.FACTS["process"].format(stream=stream, value=value))
        if "outside_the_limits" in entry:
            sides = [T.FACTS[side].format(count=entry[f"{side}_{which}_limit"], limit=figure(entry[f"{which}_limit"]))
                     for side, which in (("below", "lower"), ("above", "upper")) if f"{which}_limit" in entry]
            parts.append(T.FACTS["limits"].format(where=where, col=entry["column"], outside=entry["outside_the_limits"],
                                                  n=entry["values"], pct=entry["share_outside_pct"],
                                                  sides="; ".join(sides),
                                                  empty=entry["not_counted_empty_or_infinite"]))
        else:
            parts.append(T.FACTS["share"].format(where=where, col=entry["column"],
                                                 k=entry["rows_with_the_value_that_counts"],
                                                 n=entry["rows_with_a_value"], value=entry["value_that_counts"],
                                                 pct=entry["share_pct"], empty=entry["empty"]))
    return "\n\n".join(parts)


def period_text(chain) -> str:
    """Correction of 11 December 2026: the menu of the reference period left empty in Define, so Python used the day
    (`time_order` with its source): one fixed line saying so and why, when the register holds a control chart of the
    share (p chart) or one was asked for and refused. A fact, written by Python; English: the page translates it.
    Empty with a period chosen by the person, without a menu, or without a p chart."""
    from src.agent.dmaic_auto import texts as T

    order = chain.confirmed.view.get("time_order")
    reference = order.get("reference_period") if isinstance(order, dict) else None
    if not isinstance(reference, dict) or reference.get("source") != PERIOD_SOURCES[True]:
        return ""
    charted = any((entry.get("source") or {}).get("capability") == "p_chart" for entry in chain.results)
    asked = any(item.get("capability") == "p_chart" for item in chain.refusals)
    return T.PERIOD_DEFAULT if charted or asked else ""


def hypothesis_text(chain) -> str:
    """The outcome of the person's hypothesis, read from the register: the reading of its column in the required
    selection; otherwise why it is not known. English: the page translates it. Empty without a hypothesis."""
    from src.agent.dmaic_auto import texts as T

    said = chain.confirmed.view.get("persons_hypothesis")
    if not said:
        return ""
    words, column = said.get("words") or "", said.get("column")
    head = T.HYPOTHESIS["head"].format(words=words or column)
    if column not in chain.causes:
        return head + T.HYPOTHESIS["untestable"]
    selection = chain.selection or {}
    if selection.get("status") == "refused":
        return head + T.HYPOTHESIS["refused"].format(col=column, ref=selection["ref"])
    if selection.get("status") != "done":
        return head + T.HYPOTHESIS["not_run"].format(col=column)
    row = next((row for row in selection.get("candidates") or [] if row.get("column") == column), None)
    if row is None or row.get("reading") not in ("holds", "does_not_hold", "not_separable", "not_estimable"):
        return head + T.HYPOTHESIS["not_examined"].format(col=column)
    return head + T.HYPOTHESIS[row["reading"]].format(
        col=column, ref=selection["ref"], reason=row.get("reason") or "",
        others=", ".join(f"`{c}`" for c in row.get("not_separable_from") or []))
