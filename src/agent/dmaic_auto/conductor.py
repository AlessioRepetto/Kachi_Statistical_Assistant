"""Measure and Analyze of the Statistical Assessment after confirmation of the interview sheet."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, create_model, field_validator, model_validator

from src.agent.conversation import (TIME_CHARTS, ConfirmedDefine, prepared_proposal,
                                    run_conversation_turn, too_many_text)
from src.agent.dmaic_auto import baseline
from src.agent.dmaic_auto.screen import figure
from src.agent.dmaic_auto.sheet import person_words
from src.agent.llm_factory import call_with_retry
from src.agent.tools.common import json_safe
from src.agent.validation import dataset_fingerprint
from src.stats.hypothesis_tests import chi_square_levels, chi_square_sparse
from src.utils import compared_numbers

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
- open_requirements: the results this step still needs, computed by the application, one for each requirement: its
  key, what it is, the columns and the scope (the whole file, each process, the comparison between the processes, a
  pair of conditions), a result already found for it that only describes what it asks to compare, and what blocked it
  (a request refused by the application with its reason, or analyses not run because another analysis of the same
  request was refused).
- results: one line for each result in the register, with what it found.
- requests: your earlier questions in this step and what came of each: results, refused by the application with its
  reason, too many analyses, not possible in this step, already done.
- requests_left: how many more questions you can ask in this step.

Your answer
- question: one message to the assistant, in words.
- columns: the columns of the file the question is about, written as they are in the file.
- covers: the keys of open_requirements your question asks for.
Ask only for what open_requirements lists: a requirement no longer listed is satisfied, never ask for it again; a
result that only describes what a requirement asks to compare does not satisfy it, so ask for the comparison, not again
for the description. Never ask again for what requests show as not possible in this step. When the application refused
a request, read its reason: ask in another way for the analysis it names, and ask again for the analyses that did not
run only because another analysis of the same request was refused.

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
- boxes: one line for each result this step needs, computed by the application from confirmed_define and the register,
  with its key and its scope: true (with the references that make it true, also of earlier steps, each said a test, a
  description or both; or the source of the application that gives it, such as the counts computed by Python), refused
  (the data cannot give it: the tool refused every analysis that answers it, with its reason) or not in the register
  (no result gives it yet: a description where a comparison is needed does not; what blocked a request is said).
- lines_written_by_the_program: one line for each result of this step that the application reads from its numbers
  (a comparison with a limit, the signals of a chart, what a test found, the shares within each group, the shape within
  each process), written by the application, not by a model. They can read a narrower scope than the sentence of a tool
  in results, for instance within each process where that sentence is of all the processes together: use the reading
  whose scope answers the step.
- results: every result of this step in full; the results of earlier steps in one line each, with what they found.
  Every result has a reference (r1, r2…). Results are written by the application from the analyses that ran: they are
  the evidence. What the assistant wrote is not evidence and is not given to you.
- requests: the questions asked in this step and what came of each.
- requests_left: how many more questions can be asked in this step.

How you judge
- "Satisfied when" says which results must exist; the boxes say, one by one, whether they are in the register. The
  application accepts done only when no box is not in the register, with the state the boxes give (established when
  every box is true, partial when every box that is not true was refused) and refs that cite, for each true box with
  references, at least one of them. Read the results
  behind the true boxes: is the analysis right for these data (the type of the measure, the confirmed subgroups, the
  confirmed time order)? A result of the wrong kind for these data does not count. A box not in the register is
  missing. The boxes are every result the step needs, each with its scope: when no box is left not in the register,
  nothing is missing, and a result with a scope no box asks for (for instance each process, where the box reads the
  whole file) is not required and is never written as missing.
- What each source settles, and nothing more:
  confirmed_define settles what only the person knows (the measure, the requirement, the time order, the processes);
  the boxes settle which required results were completed, not what they found;
  the results settle the findings: the numbers, test decisions and intervals the analyses computed, each on its own
  population, rows, conditions and comparison;
  the lines written by the program settle how the application reads those numbers, within the scope each line states;
  a text written by a model (the assistant, or a for_person of an earlier step when you receive it) is not evidence:
  where it is not supported by the results and the lines, or says otherwise, leave it out and use the results.
  An interpretation without support in the results never prevails over a validated result. Keep the same population,
  comparison direction, units and limitations in reading and in for_person. Each statistic keeps its own name: a mean
  is never called a median, nor the reverse, never a «typical» or «central» value without its name, and a mean and a
  median are never merged into one value or one range.
- Before calling two findings a conflict, compare their scope: two results on different populations, processes, rows,
  periods, conditions or comparisons (for instance a column alone and the same column with other columns) can both be
  right; say each with its scope. The difference between two groups compared directly (the groups alone) and their
  difference in a model, holding its other columns fixed, can differ in size and even in direction: when both are
  given for the same groups, say both, each with its scope, and say explicitly when the direction is reversed or the
  size changes. Only when two results or lines say opposite things about the same comparison on the
  same scope, and nothing you receive settles it, write that they contradict each other and leave that finding
  unresolved: never pick one of them.
- What the results mean is yours to write, never to ask for: whether an index is a forecast or describes this period
  only, whether an association is a cause, which reservations hold. You write it in reading and for_person.
- missing names only results that a box not in the register asks for and that do not exist yet: what must be
  evaluated, on which columns, for which processes.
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
the file, between backticks (`temp_z2`, `hrs_since_service`), never translated, paraphrased or explained, not even next
to its name: a name that seems to say what the column measures is not a meaning the person gave. A unit is written only
when the person gave it or a result states it, never read from a column name. In for_person you write plain words,
never above the person.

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
- «What share of the rows has `late` = 1, out of how many rows?»
""",
        """Current step: 3. Stability

To be evaluated: whether the process is in statistical control over time, in the time order confirmed in Define,
for each parallel process when they were confirmed. For a share of bad units, on the reference_period of time_order.

Examples of questions, from other cases
- «Is `torque_nm` in statistical control over time, in the confirmed order, for each `station`?»
- «¿La proporción de `late` = 1 está bajo control estadístico de una semana a otra?»
""",
        """Current step: 4. Capability

To be evaluated: whether the process meets the requirement confirmed in Define: against specification limits, for
each parallel process when they were confirmed; against a target value, the level of the whole measure.

Examples of questions, from other cases
- «How well does `diameter_mm` meet its specification limits, for each `machine`: is the problem where the values are
  centred, how much they vary, or both?»
- «La quota di `returned` = 1 è diversa dall'obiettivo del 3% più di quanto darebbe il caso?»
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
- «Il livello di `spessore_mm` cambia fra i gruppi di `squadra`? Quanto sono grandi le differenze, e sono
  statisticamente significative?»
""",
        """Current step: 2. Conditions by groups together

To be evaluated: whether the conditions by groups interact (the effect of one depends on another) or overlap (they
come together, so the data cannot tell them apart), two at a time: the column of the parallel processes with each other
condition by groups; without parallel processes, every pair. A table only describes the combinations observed: whether
there is evidence of interaction needs an interaction test, so ask for the interaction, not only for the combinations.

Examples of questions, from other cases
- «Does the difference in `thickness_mm` between the `shift` groups hold within each `line`, and the other way round?»
- «A diferença entre fornecedores (`supplier`) mantém-se em cada turno (`shift`)?»
""",
        """Current step: 3. Shape of the relations

To be evaluated: the shape of the relation between the measure and each numeric condition
(confirmed_define.numeric_conditions), within each parallel process when they were confirmed.

Examples of questions, from other cases
- «What shape does the relation of `thickness_mm` with `oven_temp_c` and with `belt_speed` have, within each `line`?»
- «Come si muove `peso_g` al variare di `temp_stampo`: in linea retta, in curva o senza un andamento?»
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
are outliers by the quartile rule, with the program's line on them. They are counted on the fences of the quartile
rule, the values outside the specification limits on the confirmed limits: two counts on different thresholds, and a
value can be in both. No result counts how many are in both, so never say how many of one count are in the other
(neither «none of them» nor «all of them»).
for_person covers step 1 too: how complete the data are and for which part, then the distribution. Whether the
measure can be relied on is confirmed_define.measure_reliability: when it was not verified, never write that the
measure is reliable; the application says it in the delivery.

Examples, from other cases
- results: r1, the distribution of `cycle_time_s` of all the cells together; parallel processes `cell` confirmed. →
  missing: «Location, variability and shape of `cycle_time_s` for each `cell` on its own. Do not ask again for all
  the cells together.»
- results: r2, the median, variability and shape of `wait_min` for each `clinic`; one clinic has two peaks. → done,
  established on r2; for_person: «La médiane de `wait_min` est proche pour les deux valeurs de `clinic`; pour `clinic`
  = B, `wait_min` varie davantage et se répartit en deux groupes, peut-être deux façons de travailler mélangées: une
  piste, pas une conclusion.»
""",
        """Current step: 3. Stability

To be evaluated: whether the process is in statistical control over time, in the confirmed time order.

Satisfied when the results contain, for each parallel process when they were confirmed, a control chart in the
confirmed time order, of the kind that fits the measure (individual values, rational subgroups when confirmed, a
share of bad units, a count of defects). For a share of bad units the chart is on the reference_period of time_order.
The assistant has only the chart that fits these data. When the application
or the tool refused it, with its reason, the step is partial with that refusal; no chart of another kind counts,
because it does not fit these data.

In reading and for_person: signals say when and where something particular happened, never why; a chart without
signals is said as what it is, no signal detected by the applied rules in the period observed, never that the process
is stable or in control as such; with no signal, improving means changing the process itself rather than
looking for one event. A chart with many signals satisfies the step: its result already says where they are.

Examples, from other cases
- results: r3, a chart of `torque_nm` over time without control limits. → missing: «Whether `torque_nm` is in
  statistical control in the confirmed order, for each `station`. The chart of r3 is done: do not ask for it again.»
- results: r4, r5, control charts of `wait_min` for clinic A and clinic B; r5 has points beyond the limits from 13 to
  20 March; r4 has no signal. → done, established on r4, r5; for_person: «Per `clinic` = B, `wait_min` è uscito dal suo
  comportamento abituale fra il 13 e il 20 marzo: è successo qualcosa di particolare in quei giorni, da cercare in
  Analyze. Per `clinic` = A, le regole applicate dalla carta non segnalano nulla nel periodo osservato.»
""",
        """Current step: 4. Capability

To be evaluated: whether the process meets the requirement confirmed in Define. Whether it meets it or not is the
finding, never the condition.

Satisfied when the results contain
- against specification limits: for each parallel process when they were confirmed, a capability analysis against the
  confirmed limits, with the check of the assumptions it rests on;
- against a target value: the comparison of the level of the whole measure with the target, with its margin: one
  comparison on the whole file, also when parallel processes were confirmed; a comparison of each process with the
  target is not required by this step and is never missing.
The counts outside the limits are Python's: they do not satisfy this step alone. A judgement against a limit or a
target that is not in confirmed_define does not count.

What step 3 found changes only what you write, never whether this step is satisfied: when the results above exist,
the step is done, also when step 3 found signals or could not assess the behaviour in time.

In reading and for_person: when Cpk is below the threshold, say whether the shortfall comes from the location, the
variability or both (they call for different actions), as the lines written by the program read Cp and Cpk; when it
comes from both, say both without ranking them: which weighs more is said only when a result gives a quantity that
compares the two, never from the values of Cp and Cpk; when Cpk meets the threshold there is no shortfall to
attribute; a mean above or below the centre is a direction, not a failure against a requirement; distinguish observed
performance from a prediction, and state when the prediction is unsupported: an index is a forecast only if the charts
of step 3 showed no signal and the assumptions hold, otherwise it describes this period only; the behaviour in time
and meeting the requirement are two different questions.

Examples, from other cases
- results: only the counts outside the limits and the mean of each `machine`. → missing: «Whether `diameter_mm` meets
  the confirmed limits for each `machine`, with the check of the assumptions. The means are done: do not ask for them
  again.»
- results: r6, capability of `diameter_mm` against the limits, assumptions checked: Cpk below the threshold and Cp
  above it, the mean 0.4 above the middle; 12 of 500 values above the upper limit; step 3 found signals. → done,
  established on r6; reading: the index describes this period, not a forecast; for_person: «Sur la période observée,
  l'exigence n'est pas tenue: la moyenne de `diameter_mm` est à 0,4 au-dessus du milieu des limites, alors que la
  dispersion seule suffirait. Comme le processus a bougé dans le temps, ce constat vaut pour cette période.»
""",
    ),
    "Analyze": (
        """Current step: 1. Differences between groups

To be evaluated: for each condition by groups (confirmed_define.conditions_by_groups, with the column of the parallel
processes when they were confirmed), how the measure changes between its groups on the whole file, how large the
differences are and whether they are statistically significant.

Satisfied when the results contain, for each condition by groups, the measure compared between its groups with the
size of the differences and their significance. Groups that are the same units measured twice are compared as pairs.

In reading and for_person: the group where the measure is worst is where to look, not the cause; statistical
significance is evidence under the assumptions of the test: give the observed difference, and its practical relevance
only when something supports it; a global test alone does not establish which pairs differ; a share already takes into
account how much each group produced.

Examples, from other cases
- results: r6, a summary of `wait_min` for each `doctor`, without a test. → missing: «Whether the differences of
  `wait_min` between the `doctor` groups are statistically significant, with their size and interval. The summary by
  group is done: do not ask for it again.»
- results: r14, the mean of `torque` 1.3 lower for `line` = B than for the others (interval 1.2 to 1.4), significant;
  0.4 higher for `line` = C than for A, significant; r15, no significant difference between the `shift` groups. →
  done, established on r14, r15; for_person: «Com `line` = B, a média de `torque` fica cerca de 1,3 abaixo das outras
  linhas; a diferença entre A e C, 0,4, também é estatisticamente significativa. Entre os grupos de `shift` estes dados
  não mostram uma diferença significativa, o que não demonstra que sejam iguais.»
""",
        """Current step: 2. Conditions by groups together

To be evaluated: whether the conditions by groups interact (the effect of one depends on another) or overlap. The
pairs to read are in the boxes: the column of the parallel processes with each other condition by groups; without
parallel processes, every pair. The application records this step as not applicable when fewer than two conditions by
groups were confirmed.

Satisfied when the results contain, for each pair, the measure read on the two conditions together, with their
interaction.

In reading and for_person: a table describes the observed combinations; only an interaction test can support a
statement about statistical evidence of interaction. When the interaction test is not significant, these data do not
allow one to establish whether the difference between the groups of one condition changes between the groups of the
other. An average effect is not given
for all groups when they behave differently; when two conditions always come together, the data cannot tell them apart: that is a finding of the reading, said plainly; the state of the step still
follows its boxes (established when every box is true). Name each condition by its own column: the effect of one is
never given to the other.

Examples, from other cases
- results: r10, `thickness_mm` by `shift`; r11, by `line`, each on its own. → missing: «`thickness_mm` read on
  `shift` and `line` together. The separate comparisons are done.»
- results: r12, `shift` = night is almost only on `line` = 2; its box is true. → done, established on r12; for_person:
  «Con `shift` = night los valores de `thickness_mm` son más bajos, pero casi todas sus filas tienen `line` = 2: con
  estos datos no se puede saber si cuenta `shift` o `line`.»
- results: r13, `cycle_time` on `cell` and `shift` together: both significant, interaction not significant. → done,
  established on r13; for_person: «`cell` e `shift` vanno entrambi con `cycle_time`. Con questi dati non si può
  stabilire se la differenza fra i gruppi di `shift` cambi da una `cell` all'altra.»
""",
        """Current step: 3. Shape of the relations

To be evaluated: the shape of the relation between the measure and each numeric condition
(confirmed_define.numeric_conditions), within each parallel process when they were confirmed. The application records
this step as not applicable when no numeric condition was confirmed or the measure is not a number.

Satisfied when the results contain, for each numeric condition, the relation with the measure shown in a way that
reveals its shape, for each parallel process when they were confirmed (divided by the column of the processes, which
gives the shape within each process). How much each condition weighs together with the others is read in step 4.

In reading and for_person: moving together is not causing; a relation is not stretched outside the observed range of
the condition; a relation seen on all the processes together may not hold within each: say what each process shows. A
simple regression answers three different questions, which its line keeps apart: whether the slope is statistically
significant, how much of the variability the straight line explains (R²), and whether a straight line suits the
relation (residuals, shape): say each; a significant slope that explains little is a weak association, not the absence
of one.

Examples, from other cases
- results: r15, only the correlation of `thickness_mm` with `oven_temp_c`. → missing: «The shape of the relation of
  `thickness_mm` with `oven_temp_c`, within each `line`. The correlation is done: do not ask for it again.»
- results: r16, `thickness_mm` against `oven_temp_c` divided by `line`: it falls in a straight line within each line.
  → done, established on r16; for_person: «`thickness_mm` cala quando sale `oven_temp_c`, in linea retta, per ogni
  valore di `line`. È un'associazione, non una prova di causa.»
""",
        """Current step: 4. Selection of the columns

To be evaluated: which conditions are associated with the measure when the others are taken into account. As soon as
this step became current, the application ran the multiple regression with forward selection on the measure and
every condition to examine: at each step the condition with the lowest p-value enters, if it is below the threshold
and every VIF of the model stays below 5 with it; it stops when no condition can enter. The p-value of a condition is
that of the partial F test of all its terms together, so a condition by groups is tested as a whole.

Satisfied when the results contain that result: declare it done on its reference (only that result satisfies this
step). If the analysis was refused, the application has already closed this step with the reason.

In reading and for_person: the share of the variability each condition that holds adds says how much it weighs, and
the application writes that order in the delivery. Name the variables actually included in each comparison.
Distinguish a test of adding a candidate to the model from a test in the fitted model. Each condition has one reading
of the tool, which its line in lines_written_by_the_program gives with its meaning: say each with that meaning, and a
condition not separable with the columns named and the reason given (for instance the VIF and its limit, or columns
perfectly collinear). Conditions are said together only when their readings are the same: does not hold, no additional
evidence, not separable, not estimable and not tested are different findings, and none of them is the absence of an
association. An association is not a cause.

Example, from another case
- results: r18, `supplier` enters first and adds most of the explained variability, `shift` second and adds little;
  `operator` adds no demonstrated evidence beyond `supplier` and `shift`; `batch_size` does not hold; `humidity` is not
  separable from `season` (with it the VIF reaches 6.4, at or above 5). → done, established on r18; for_person:
  «`supplier` hängt am stärksten mit dem Messwert zusammen, `shift` nur wenig, auch wenn die anderen Spalten
  berücksichtigt werden. Für `operator` zeigen diese Daten keinen zusätzlichen Beitrag über `supplier` und `shift`
  hinaus; das heisst nicht, dass er keine Rolle spielt. Für `batch_size` reicht die Evidenz an dieser Schwelle nicht
  aus. `humidity` lässt sich in diesen Daten nicht von `season` trennen (VIF 6,4, über der Grenze 5): ihr eigener
  Beitrag bleibt offen.»
""",
        """Current step: 5. Synthesis

To be evaluated: the answer to the person's question, within the goal of this DMAIC cycle (person and
confirmed_define: the question, the project question, the measure, the requirement, the person's hypothesis), with
what the work found and indications to go on from where it stopped.

You receive the work step by step (work) in place of closed_steps, Measure then Analyze, as each step was when it
closed. For each step: its status; its requirements, each with its scope, its level of evidence (a test, a description, both, or missing) and its
references; the results that bear on them, each with the reading of its tool and the lines written by the program
(given once: a result met again names the step where its reading is) and the requirements it is evidence for or only
describes; the results only consulted and the analyses that did not run, named apart: they are not evidence; and the
text written by the model at that step for the person. That text is a model's text: it is not evidence and may contain
mistakes; where it says something the results and the lines written by the program do not support, or say otherwise,
use the results and the lines, as the rule on what each source settles says. where_the_work_stopped keeps apart the
steps not completed, those closed by a limit of the data, those completed in part with what stays unknown, those
Define excluded (not work left undone), and every requirement not established with why: these data cannot give it (a
limit of the data), the request had an error, or it was not obtained; then which phase of DMAIC comes next.
priorities, when present, gives facts the application read from values already computed, each with what it is read
on: the process with the worst result, the processes on the wrong side of the requirement, and the condition whose
addition improves the fit of the model most. Use them to say where the problem is largest and which condition goes
most with the measure in these data, in your own words; they never say why: a process or a condition is never called
the cause or said to drive, influence or determine the measure.
The answer re-presents what the work says: every figure, comparison and finding comes from it as written; you never
compute, compare or infer a new one. A description is never a test: where a requirement has a description and its
test is missing, say what was described and that the test is missing.

This step has no decision: you write reading, refs (the references of the results the answer rests on: only results
given in work, never a refusal) and for_person, which is the answer. When work gives no result as evidence (only the
counts of the application, its sources and the documented limits), refs is empty and the answer says only those facts
and limits.

The application writes after your answer exactly the paragraphs in added_by_the_application, and nothing else: say
none of them again and never say them otherwise; what is not there is not written by the application. A column is
named as it is in columns_of_the_file, every column of the loaded file: never give it a meaning the person did not
give, and never give the effect of one column to another.

Use the evidence and the limitations attached to each requirement. Distinguish observations, supported associations
and explanations still to be tested. A proposed check is a way to test an explanation. Reaching a target alone does not
demonstrate the effect of a change. A recommendation never rests, as if it were shown, on a requirement that
where_the_work_stopped lists as not established.

In for_person: each finding with its label: observed in the data; a supposition about why; checked, and under which
conditions; still uncertain. Each condition of step 4 is said with its own reading, which its line written by the
program gives with its meaning; a condition not separable is said with the columns named and the reason given. Does
not hold is never «without effect»: a relation that does not go the same way over the whole range (for instance worse
at both ends) is not excluded by it, and you say so. Only conditions with the same reading go in one sentence or one
list: does not hold, no additional evidence, not separable, not estimable and not tested are different findings, none
of them is the absence of an association, and a heading that gathers different readings gives them a meaning they do
not have. What a test or a chart did not find is said as what these data do not show, with its scope: a chart without
signals, as no signal by the rules it applies in the period observed, never as a stable or in-control process; an
interaction that is not significant, as data that do not allow one to establish whether the difference changes between
the groups. Steps that failed or were not applicable are said as such, with their reason: a step not
completed says nothing about the process; what it would have shown is not invented.

Then how to go on, from where the work stopped. A requirement that these data cannot give (a limit of the data) is
said as a limit of these data, never as something to complete, solve or obtain with them: say, in words, what
different data would need to give it, only when it matters for the question. A requirement still obtainable (an
error of the request, or not obtained) is named as still to obtain only when it matters for the person's question,
with what it would add and on which columns (in words, never a method). Then the next phase of DMAIC: which trial
would check the suppositions that matter most, on what, and what to measure to see whether it worked.

Examples, from other cases
- refs r7, r14, r18; for_person: «Observed: with `line` = B the mean of `torque` is about 1.3 lower, in each group of
  `shift`. Checked: the association with `line` holds when the other conditions are taken into account. Supposition,
  not checked: something in how line B is set differs. Uncertain: what `operator` adds beyond `line`; alone it goes
  with `torque`, but its contribution beyond `line` and `shift` is not demonstrated, which is not the absence of a
  link. Not assessable with these data: whether the difference of `line` changes with `supplier`, since each
  `supplier` delivered to one `line` only; only data with every supplier on every line could show it. Next, in Improve: record on each line how it is set and compare it with `torque`, to test that supposition
  before changing anything.»
- refs r3, r9, r11; for_person: «Observé : `wait_min` augmente quand `staff` diminue, pour chacune des deux valeurs
  de `clinic`. Supposition : les rendez-vous ne sont pas répartis selon le personnel présent. Incertain : l'apport de
  `weekday`, exclu par la limite du VIF (VIF 6,8, au-delà de 5) : ces données ne le séparent pas de `staff`. Le
  comportement dans le temps n'a pas été évalué : il manque encore la lecture de `wait_min` semaine après semaine, pour
  chaque `clinic`. Ensuite : faire cette lecture pour achever Measure ; un essai sur la répartition des rendez-vous ne
  se prépare qu'après, en Improve.»
"""
    ),
}

# The sentence of the chat and the form of the outcome of an exchange without analyses (PROMPT_GIUDICE_E_DOMANDE.md,
# «La chat nella Valutazione»).
OUTCOME_FORM = """You answered without running an analysis. Say which of these is the case.
  outcome (required): not_possible_in_this_step | already_done | asks_to_proceed | inconclusive
    asks_to_proceed: your answer proposed specific analyses on these data without running them (for example it
      asked whether to go ahead with them)
    inconclusive: none of the three: your answer proposed no specific analysis, cited no result that answers the
      request and identified nothing that cannot be done in this step
  reason (text): for not_possible_in_this_step and inconclusive, one sentence, in the user's language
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
nor why; a global test alone does not establish which pairs differ; statistical significance is evidence under the
assumptions of the test: give the observed difference, and its practical relevance only when something supports it. For
event rates use the events within each group divided by the valid units in that group, as the lines written by the
program supply them, never the composition of the events. The group where the share is worst is where to look, not the
cause; a share already takes into account how much each group produced.

Examples, from other cases
- results: r6, the share of `late` = 1 for each `desk`, without a test. → missing: «Whether the share of `late` = 1
  changes among all the `desk` groups, with the strength and the significance of the association. The shares by group
  are done: do not ask for them again.»
- results: r14, the share of `returned` = 1 changes among the `carrier` groups, a weak but significant association,
  within `carrier` = C 9% of the rows have `returned` = 1 against about 4% within each of the others; r15, no
  significant association with `weekday`. → done, established on r14, r15; for_person: «Der Anteil von `returned` = 1
  hängt mit `carrier` zusammen: bei `carrier` = C sind es etwa 9% der Zeilen, bei den anderen rund 4%; der
  Zusammenhang ist schwach, aber statistisch signifikant. Für `weekday` zeigen diese Daten keinen signifikanten
  Zusammenhang, was nicht beweist, dass es keinen gibt.»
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

In reading and for_person: McFadden R² added measures how much a column improves the fit of the model, it is not a
share of the cases or of the events explained, and the application writes that order in the delivery. An odds ratio
says how many times the odds of the value that counts multiply for one unit more of a numeric condition, or for a group
against the reference group, with the other conditions of the model held fixed: odds are not probabilities, so never
write that something is a number of times more likely. Name the variables actually included in each comparison.
Distinguish a test of adding a candidate to the model from a test in the fitted model. Each condition has one reading
of the tool, which its line in lines_written_by_the_program gives with its meaning: say each with that meaning, and a
condition not separable with the columns named and the reason given (for instance the VIF and its limit, or columns
perfectly collinear). Conditions are said together only when their readings are the same: does not hold, no additional
evidence, not separable, not estimable and not tested are different findings, and none of them is the absence of an
association. An association is not a cause.

Example, from another case
- results: r18, on the odds of `scrap` = 1: `supplier` enters first and improves the fit most, `oven_temp` second and
  improves it little, with an odds ratio of 1.08 for each unit more (interval 1.03 to 1.13); `operator` adds no
  demonstrated evidence beyond `supplier` and `oven_temp`; `batch_size` does not hold; `press_code` is not separable
  from `press_line`, perfectly collinear with it. → done, established on r18; for_person: «`supplier` est la colonne
  la plus liée à `scrap` = 1, `oven_temp` un peu: plus `oven_temp` est élevé, plus la cote de `scrap` = 1
  est élevée, `supplier` restant le même. Pour `operator`, ces données ne montrent pas
  d'apport en plus de `supplier` et `oven_temp`; cela ne prouve pas qu'il ne compte pas. Pour `batch_size`, la preuve
  est insuffisante au seuil appliqué. `press_code` ne se sépare pas de `press_line` : les deux colonnes vont exactement
  ensemble dans ces données, donc l'apport de l'une ne peut pas être isolé de celui de l'autre.»
""",
}
ASK_TEXT_YES_NO = {
    ("Analyze", DIFFERENCES_CRITERION): """Current step: 1. Differences between groups

To be evaluated: for each condition by groups (confirmed_define.conditions_by_groups, with the column of the parallel
processes when they were confirmed), how the share of the value that counts changes among all its groups on the whole
file, how strong the association is and whether it is statistically significant.

Examples of questions, from other cases
- «Does the share of `late` = 1 change among all the `desk` groups? How strong is the association, and is it
  statistically significant?»
- «La quota di `returned` = 1 cambia fra tutti i gruppi di `carrier`? Quanto è forte il legame, ed è statisticamente
  significativo?»
""",
}


def fitting_selection(chain) -> str:
    """The selection of the columns that fits the confirmed measure (phase 3): the logistic one for a yes/no measure,
    the linear one otherwise."""
    return LOGISTIC_SELECTION if _measure_kind(chain) == "yes_no" else LINEAR_SELECTION


# E of the third review of block 2 (user decision of 15 December 2026): the analyses that read the single values of the
# measure as a continuous quantity, left out of the steps of a yes/no measure. The single values of such a measure are
# only the value that counts and the other: their distribution is the share (frequencies, bar chart, the share by group
# and over time); a test of normality, a histogram or box plot of the values, the outliers by quartiles, a capability on
# limits of a continuous measure or a t test of their mean say nothing more, and a test of normality of the single
# values never decides whether a test of proportions applies (that depends on the counts of the value that counts).
CONTINUOUS_ONLY = ("normality_shapiro", "normality_anderson", "histogram_chart", "boxplot_chart", "iqr_outliers",
                   "normal_capability", "one_sample_ttest")


def criterion_tools(chain, phase: str, index: int) -> list[str]:
    """The analyses of a step for the confirmed Define: the control chart that fits it in Measure 3; with a yes/no
    measure, the chi-square test in place of the tests for numbers in Analyze 1, the logistic selection in Analyze 4,
    and none of the analyses of a continuous quantity (`CONTINUOUS_ONLY`) in any step. A numeric measure has the lists
    of `CRITERION_TOOLS`."""
    tools = list(CRITERION_TOOLS[phase][index])
    if _measure_kind(chain) == "yes_no":
        tools = [name for name in tools if name not in CONTINUOUS_ONLY]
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
- parallel_processes: when confirmed, the column of the processes and its values. Each requirement of a step says its
  scope: the whole measure, the comparison between the processes, or each process on its own. The analyses that cannot
  divide by group (the charts over time and those that receive the specification limits) are run by the application
  once for each process, their results titled with the measure and the process. When none was confirmed, the rows form
  one process.
- conditions_by_groups and numeric_conditions: the columns Analyze examines together with the measure, read by groups
  or as numbers.
- persons_hypothesis: a supposition of the person, to check with the data in Analyze, never a fact.
- facts_computed_by_python: counts and shares the application computed from the file at the confirmation. When you
  speak of these quantities, use these numbers and no others. The values outside the limits are counted on the
  confirmed limits: they are not the outliers of the quartile rule, a count on other thresholds."""

STREAMS_TEXT = """Processes running side by side were confirmed (confirmed_define.parallel_processes): put together
they can hide each other, so the scope of each requirement of the step says whether it reads the whole measure, compares
the processes or reads each process on its own; the application runs the charts over time and the analyses against the
specification limits once for each process, while the comparison with a target value is one, on the whole file; in
the summary they are not judged together. Each result says its scope:
one process, each process as its own group, or the whole file with all the processes together. A result on the whole
file is aggregated: say it as such, never as what a single process shows."""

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
                        "question; without the paragraphs of added_by_the_application, which the application writes "
                        "after it.")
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
COVERS = "The keys of open_requirements the question asks for, written as they are there."
# What came of a message to the chat (PROMPT_GIUDICE_E_DOMANDE.md, second version, «Come gira uno scambio»): one of
# five outcomes. Analyses run (a proposal of analyses run by the application counts as analyses); analyses refused by
# the application, with its reason; too many analyses in one question, with the number; and, when the chat answered
# without running analyses, what it said in the outcome form: not possible in this step, with its reason, or already
# done, with a reference of the register. An invalid form, or a reference not in the register: no analysis was run.
ANALYSES, REFUSED, TOO_MANY = "analyses", "refused by the application", "too many analyses"
NOT_POSSIBLE_HERE, DONE_BEFORE, TEXT_ONLY = "not possible in this step", "already done", "no analysis was run"
OUTCOME_NOT_POSSIBLE, OUTCOME_DONE, OUTCOME_PROCEED = "not_possible_in_this_step", "already_done", "asks_to_proceed"
OUTCOME_INCONCLUSIVE = "inconclusive"  # none of the three (plan A, B, D, G, block 2, §2.3): no «yes», nothing prepared
NOT_COVERED = "a cited result does not answer the request"  # already done with a result outside its requirements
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
    covers: list[str] = Field(default_factory=list, description=COVERS)

    @field_validator("question", mode="before")
    @classmethod
    def _question(cls, value):
        return _text(value)

    @field_validator("columns", "covers", mode="before")
    @classmethod
    def _column_names(cls, value):
        return _names(value)


class ExchangeOutcome(BaseModel):
    """The outcome form the chat fills when it answered a question of the assessment without running an analysis
    (`OUTCOME_FORM`): a field it does not have is ignored; the outcome is required, the reference is checked by the
    application in the register."""
    model_config = ConfigDict(extra="ignore")
    outcome: Literal["not_possible_in_this_step", "already_done", "asks_to_proceed", "inconclusive"] = Field(
        description="Required: not_possible_in_this_step, already_done, asks_to_proceed or inconclusive.")
    reason: str = Field(default="", description=("For not_possible_in_this_step and inconclusive, one sentence, in the "
                                                  "user's language."))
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


# the values the program compares and prints: kept as the tool computed them, before the rounding of the previews
EXACT_METRICS = ("mean", "sample_mean", "observed_proportion", "cp", "cpk", "cpk_threshold")


def _group_shares(evidence: dict, confirmed: ConfirmedDefine, data) -> dict | None:
    """For a chi-square test of the yes/no measure against a column: for each group of that column the rows with the
    value that counts and all the rows, from the complete table of counts of the tool. The value that counts is matched
    to its level on the original type of the column, never on its text."""
    args = evidence["arguments"]
    columns = (args.get("row_col"), args.get("col_col"))
    measure = next((name for name in columns if name in confirmed.measures()), None)
    if confirmed.event is None or measure is None:
        return None
    group = columns[1] if columns[0] == measure else columns[0]
    out = {"measure": measure, "group_col": group, "event": confirmed.event}
    cells = (evidence["result"].get("tables_as_records") or {}).get("observed") or []
    if not cells or data is None or evidence.get("summary_table") or any(name not in data.columns for name in columns):
        return {**out, "reason": "the table of counts or the values of the columns are not available"}
    levels = chi_square_levels(data, *columns)
    axis = {name: key for name, key in zip(columns, ("row_level", "col_level"))}
    complete = data[list(columns)].replace([math.inf, -math.inf], math.nan).notna().all(axis=1)
    if sum(cell["count"] for cell in cells) != int(complete.sum()):
        return {**out, "reason": "the table of counts does not match the rows of the file"}
    event = [label for label, value in levels[measure].items()
             if type(value) is type(confirmed.event) and value == confirmed.event]
    if len(event) != 1:
        return {**out, "reason": "the value that counts is not among the observed values of the column"}
    groups = []
    for label in dict.fromkeys(cell[axis[group]] for cell in cells):
        own = [cell for cell in cells if cell[axis[group]] == label]
        units = sum(cell["count"] for cell in own)
        if not units:
            return {**out, "reason": f"the group {label} has no rows"}
        groups.append({"group": label, "units": units,
                       "events": sum(cell["count"] for cell in own if cell[axis[measure]] == event[0])})
    return {**out, "groups": groups}


def interaction_estimated(result: dict) -> bool:
    """A two-way ANOVA estimated the interaction of its two factors: the model had the term and the ANOVA table gives
    it a finite p-value."""
    if not (result.get("key_metrics") or {}).get("include_interaction"):
        return False
    rows = (result.get("tables_as_records") or {}).get("anova_table") or []
    for row in rows if isinstance(rows, list) else []:
        value = row.get("PR(>F)") if isinstance(row, dict) else None
        if ":" in str(row.get("term", "")) and isinstance(value, (int, float)) and math.isfinite(value):
            return True
    return False


# The reading of the interaction chart in the tool's interpretation: from its first sentence on the lines to its
# closing sentence (src/agent/chart_reading.py, interaction_sentences).
LINES_SENTENCE_START = "In the interaction chart the lines of "
LINES_SENTENCE_END = "This describes the means drawn in the chart; the ANOVA table gives the test of each term."


def _without_line_shape(result: dict, raw: dict) -> dict:
    """A two-way ANOVA whose interaction test is not significant, as the judge and the synthesis read it: without the
    shape of the lines of the interaction chart (the tool's sentences on the lines, `lines_reading`, `effect_reversal`
    and the table `interaction_lines`), which the models read as equal or similar effects (correction C5, 16 December
    2026). The decisions, the cell means and the rest of the reading stay; the tool's own result is not changed."""
    decisions = [decision_for_verdict("two_way_anova", row.get("decision"))
                 for row in (raw.get("tables_as_records") or {}).get("decisions") or []
                 if isinstance(row, dict) and ":" in str(row.get("term") or "")]
    if decisions != [False]:
        return result
    text = result.get("deterministic_interpretation") or ""
    start = text.find(LINES_SENTENCE_START)
    end = text.find(LINES_SENTENCE_END, start)
    if start >= 0 and end >= 0:
        text = (text[:start].rstrip() + " " + text[end + len(LINES_SENTENCE_END):].lstrip()).strip()
    metrics = {key: value for key, value in (result.get("key_metrics") or {}).items()
               if key not in ("lines_reading", "effect_reversal")}
    tables = result.get("aggregate_tables_preview")
    if isinstance(tables, dict):
        tables = {name: table for name, table in tables.items() if name != "interaction_lines"}
    whole = result.get("whole_table")
    if isinstance(whole, dict):
        whole = {name: table for name, table in whole.items() if name != "interaction_lines"}
    return {**result, "deterministic_interpretation": text, "key_metrics": metrics, "aggregate_tables_preview": tables,
            **({"whole_table": whole} if whole is not None else {})}


TOLERANCE_SHARE = re.compile(r" \(a distance equal to [^%()]*% of the tolerance width, the distance between the two "
                             r"limits\)")


def _without_tolerance_percentage(result: dict) -> dict:
    """A capability analysis as the judge and the synthesis read it: without the share of the tolerance width
    (`mean_offset_from_center_pct` and the parenthetical on it in the tool's reading), which the models read as an offset
    from the centre (correction R3, 17 December 2026: «11.6% below the centre»). The offset in units of the measure and
    in standard deviations, the indices and the warnings stay; the tool's own result is not changed."""
    metrics = {key: value for key, value in (result.get("key_metrics") or {}).items()
               if key != "mean_offset_from_center_pct"}
    text = result.get("deterministic_interpretation")
    return {**result, "key_metrics": metrics,
            **({"deterministic_interpretation": TOLERANCE_SHARE.sub("", text)} if isinstance(text, str) else {})}


def found(work: dict, confirmed: ConfirmedDefine | None = None, data=None) -> list[dict]:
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
        if cap.id == "two_way_anova":  # correction C5: no shape of the lines with a non-significant interaction
            result = _without_line_shape(result, evidence["result"])
        if cap.id == "normal_capability":  # correction R3: no share of the tolerance width
            result = _without_tolerance_percentage(result)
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
        if table:  # a result on a summary table is not a result on the rows of the file (block 2, §2.1)
            source["summary_table"] = str(table)
        if cap.id == "two_way_anova":  # whether the interaction term was estimated, not only asked for (§2.1)
            source["interaction_estimated"] = interaction_estimated(evidence["result"])
        exact = {key: value for key, value in (evidence["result"].get("key_metrics") or {}).items()
                 if key in EXACT_METRICS}
        if exact:
            source["exact"] = json_safe(exact)
        if cap.id == CHI_SQUARE and confirmed is not None:
            shares = _group_shares(evidence, confirmed, data)
            if shares:
                source["shares"] = json_safe(shares)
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
NO_NUMBER_STATE = "not applicable: this assessment does not run this step for the confirmed response type"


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
    # the code of the state of each closed step, apart from the sentence that describes it (plan A, B, D, G, block 2,
    # §2.6): «phase index» (text, so that the chain can be saved as JSON) → established, partial, documented limit,
    # incomplete, failed, answered...
    codes: dict = field(default_factory=dict)
    # the questions of the asker that asked for each requirement of the current phase, by its key (§2.5)
    key_requests: dict = field(default_factory=dict)
    asked_keys: list = field(default_factory=list)  # the keys the asker's question in progress covers, checked
    # «phase index» → what the step closed on (R8 of the review of block 2): the references cited or verified, also of
    # earlier steps, and each requirement with what its evidence gives (test, description, both), what only describes
    # or compares part of it, its note and the refusal that documents a limit
    closing: dict = field(default_factory=dict)
    synthesis_rejected: int = 0  # syntheses refused by the check against the verdicts (decision 6)
    declined: list = field(default_factory=list)  # declarations of the judge not accepted: step and kind of reason,
    # for the text of the person when the step closes without one (review of block 3, D1)
    flagged: str = ""  # the sentence of the synthesis the check still found in contrast, the second time
    # the check of the language of the whole delivery (interventi conclusivi del Blocco 3, 16/12): what was found, what
    # was recovered and what stayed as it was, with the calls it made (`session._language_checked`)
    language_check: dict = field(default_factory=dict)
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
    # the columns of the file at the confirmation (block 3, §3.2): a column of the person's hypothesis is said absent from
    # the file only when it is not among them; empty for a chain made before (then it is never said absent)
    file_columns: list = field(default_factory=list)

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
        exchange of the phase is left to ask with), the application closes it with the state its requirements give
        (`step_status`, plan A, B, D, G, block 2, §2.6): the calculation complete without an accepted reading keeps its
        state with the verified references and says that the interpretation is missing; every requirement refused is
        a documented limit; otherwise incomplete (with part of the results) or failed, with what was asked for it and
        what came of it, and the judge's last reading. The judge's reading is never the text for the person."""
        if self.states[self.current] is not None:
            return
        no_exchange = self.writable and self.left <= 0
        if self.used < self.budget and not no_exchange:
            return
        asked = self.requests[self.since:]
        boxes = step_boxes(self, self.phase, self.current)
        code = step_status(boxes, exhausted=True) or FAILED
        got = list(dict.fromkeys(ref for box in boxes for ref in box["refs"]))
        if code in (ESTABLISHED, PARTIAL):
            refused = [box["what"] for box in boxes if box["status"] == REFUSED_BOX]
            text = (f"{code} on {', '.join(got) or ', '.join(dict.fromkeys(s for b in boxes for s in b['sources']))}: "
                    f"{INTERPRETATION_MISSING}" + (f"; refused for a limit of the data: {'; '.join(refused)}"
                                                    if refused else ""))
            self.close(self.current, code, text, got)
            return
        if code == LIMIT:
            self.close(self.current, code, limit_text(boxes))
            return
        lacking = [box["what"] + (f" (described by {', '.join(box['described'])}, not compared)"
                                  if box.get("described") else "") for box in boxes if box["status"] == EMPTY]
        text = (f"{INCOMPLETE} on {', '.join(got)}: the requests of the step ended with these results still not in the "
                f"register: {'; '.join(lacking)}; " if code == INCOMPLETE else f"{FAILED}: ")
        if code == FAILED and lacking and any(box.get("described") for box in boxes):
            text += f"still not in the register: {'; '.join(lacking)}; "
        declined = self.declined_here(self.current)
        if asked:
            text += "asked for it: " + " | ".join(asked)
        elif declined:  # a step without questions (the synthesis): its declarations were refused, never «nothing
            # was asked» (review of block 3, D1)
            text += f"its declarations were not accepted ({len(declined)}): {declined[-1]['why']}"
        else:
            text += "nothing was asked for it"
        if no_exchange and self.used < self.budget:
            text += "; no exchange of the phase was left"
        if self.last_reading:
            text += f"{LAST_READING}{self.last_reading}"
        self.close(self.current, code, text, got)

    def declined_here(self, index: int) -> list[dict]:
        """The declarations of the judge not accepted on a step of the current phase."""
        return [item for item in self.declined
                if item["phase"] == self.phase and item["step"] == CRITERIA[self.phase][index]]

    def person_text(self, index: int, code: str, state: str) -> str:
        """The paragraph for the person of a step closed without a text of the model (review of block 3, D1): from its
        code, the results it has and the reason, in a few words; the detail stays in the register (`states`,
        `step_records`). Calculation missing, interpretation missing and synthesis refused are said apart; the other
        states (excluded by Define, a limit of the data, stopped, not reached, an error) are already short."""
        from src.agent.dmaic_auto import texts as T

        name = CRITERIA[self.phase][index].split(". ", 1)[1]
        words = T.STEP_FOR_PERSON
        declined = self.declined_here(index)
        if self.phase == "Analyze" and index == SYNTHESIS_CRITERION and code == FAILED and declined:
            return words["synthesis_refused"].format(step=name, n=len(declined),
                                                     reason=words["reasons"].get(declined[-1]["kind"],
                                                                                 words["reasons"]["state"]))
        if code not in (ESTABLISHED, PARTIAL, INCOMPLETE, FAILED) or state.startswith("established by the application"):
            return f"{name}: {state.split(LAST_READING)[0].rstrip('.')}."
        kept = self.closing.get(step_key(self.phase, index))  # as the step closed: no later result changes it
        if kept:
            boxes, got = kept["requirements"], list(kept["refs"])
        else:
            boxes = step_boxes(self, self.phase, index)
            got = list(dict.fromkeys(ref for box in boxes for ref in box["refs"]))
        if code in (ESTABLISHED, PARTIAL):
            text = words["interpretation_missing"].format(step=name, state=words["state"][code],
                                                          refs=", ".join(got) or words["application"])
            unknown = [box["what"] for box in boxes if box["status"] != TRUE]
            return text + (words["unknown"].format(what="; ".join(unknown)) if unknown else "")
        # a requirement whose analyses were refused because the data cannot give them says so (intervento 4, 16
        # December 2026): «the requests ended» alone read as if more requests would have obtained it
        reasons = {box.get("key"): (box.get("tried") or {}).get("data_limit_reasons")
                   for box in step_boxes(self, self.phase, index) if box.get("key")}

        def limited(box) -> str:
            found = self.confirmed.conceal(reasons.get(box.get("key")) or [])
            return words["limited"].format(reason="; ".join(reason.rstrip(". ") for reason in found)) if found else ""
        lacking = [box["what"] + (words["described"].format(refs=", ".join(box["described"]))
                                  if box.get("described") else "") + limited(box)
                   for box in boxes if box["status"] == EMPTY]
        lacking = lacking or [box["what"] + limited(box) for box in boxes if box["status"] != TRUE]
        if not lacking:  # nothing to name (no requirement left open): what happened, never «missing: none»
            text = words["ended"].format(step=name, state=words["state"][code])
        else:
            # what is there said as what it gives, with its results, or as counted by the application
            available = [together_described(self, box) or box["what"]
                         + (f" ({', '.join(refs)})" if (refs := list(box.get("refs") or box.get("evidence") or []))
                            else words["by_application"])
                         for box in boxes if box["status"] == TRUE]
            key = "calculation_missing" if code == INCOMPLETE else "failed"
            if any(limited(box) for box in boxes if box["status"] != TRUE):
                key += "_limited"
            text = words[key].format(step=name, available="; ".join(available) or words["none"],
                                     missing="; ".join(lacking))
        return text + (words["declined"].format(n=len(declined)) if declined else "")

    def close(self, index: int, code: str, text: str, refs=()) -> None:
        """The application closes a step: its code and its sentence, kept apart (§2.6), and what it closed on (R8);
        the next open step begins."""
        self.states[index] = text
        self.codes[step_key(self.phase, index)] = code
        self.keep_closing(index, refs)
        if index == self.current:
            self.advance()

    def keep_closing(self, index: int, refs=()) -> None:
        """What a step closed on, for the synthesis (R8; plan A, B, D, G, block 3, §3.1): a stable copy taken when it
        closes, that no later record changes: its code, whether a text for the person was accepted, its references,
        each requirement with its scope, its level of evidence and its reason, and what each result of the step was
        for it (evidence, description only, consulted, refused by the tool) with how many times it had run."""
        boxes = step_boxes(self, self.phase, index) if self.phase in CRITERIA else []
        cited = list(dict.fromkeys([*refs, *(ref for box in boxes for ref in box["refs"])]))
        self.closing[step_key(self.phase, index)] = json_safe({
            "code": self.codes.get(step_key(self.phase, index)), "text_available": bool(self.for_person.get(index)),
            "refs": cited, "requirements": [requirement_record(box) for box in boxes],
            "results": result_roles(self, self.phase, index, boxes, cited)})

    def code_of(self, index: int, phase: str | None = None) -> str:
        """The code of the state of a step (§2.6): the one recorded when it closed; for the steps the application
        closed at the start, from what closed them: excluded by Define, the data read by the application, the required
        selection refused by its tool; a step never closed was not reached."""
        phase = phase or self.phase
        if step_key(phase, index) in self.codes:
            return self.codes[step_key(phase, index)]
        state = (self.states if phase == self.phase else
                 [record["state"] for record in self.step_records if record["phase"] == phase])[index]
        if state is None:
            return NOT_REACHED
        if state.startswith(PRESET):
            return NOT_APPLICABLE
        if state.startswith("established by the application"):
            return ESTABLISHED
        if state.startswith("not possible with these data"):
            return LIMIT
        if state == FAILED_STATE:
            return ERROR
        if state == STOPPED_STATE:
            return STOPPED
        if state.startswith(NOT_REACHED_STATE):
            return NOT_REACHED
        return FAILED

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
                and (fitting != LOGISTIC_SELECTION or self.confirmed.counts(args.get("success_value")))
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
        self.codes[step_key(self.phase, SELECTION_CRITERION)] = LIMIT
        self.keep_closing(SELECTION_CRITERION, [ref])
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

    def end(self, reached: bool = True) -> None:
        """The phase is over (or stopped): its texts, criterion by criterion. Measure 1 is in the judge's text of
        Measure 2; without that text, the application writes it. A step left open (R7 of the review of block 2): the
        current one was stopped by the person or by an error of the application, each later one was never reached;
        `reached` False: the phase never began (an error in the phase before it)."""
        for i, name in enumerate(CRITERIA[self.phase]):
            here = reached and i == self.current
            if self.states[i] is not None:
                code = self.code_of(i)
            elif here:
                code = ERROR if self.failed else STOPPED
            else:
                code = NOT_REACHED
            stopped = (FAILED_STATE if code == ERROR else STOPPED_STATE if code == STOPPED else
                       NOT_REACHED_STATE + (f" ({FAILED_REASON})" if self.failed else ""))
            self.closed_steps.append(self.step_line(i, self.states[i] or stopped))
            self.step_records.append({"phase": self.phase, "index": i, "step": name, "code": code,
                                      "state": self.states[i] or stopped, "text": self.for_person.get(i, "")})
            if self.phase == "Measure" and i == 0 and 1 in self.for_person:
                continue
            if i in self.for_person:
                section = {"phase": self.phase, "criterion": name, "text": self.for_person[i], "by": "conductor"}
            else:
                # the judge's last reading is never the text for the person (§2.6), and neither is the register of the
                # step: a short paragraph from its code, its results and the reason (review of block 3, D1)
                section = {"phase": self.phase, "criterion": name, "by": "application",
                           "text": self.person_text(i, code, self.states[i] or stopped)}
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
            self.end(reached=False)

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
                     and self.confirmed.counts(args.get("success_value")) and args.get("target_prop") == reference)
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
        # V3 of the second review: asked again and given from the register, never computed again
        again += (f"; asked again {entry['reused']} times, given from the register without computing it again"
                  if entry.get("reused") else "")
        return f"{entry['ref']}: {item['analysis']} ({where}{again}): {what}"

    def judge_results(self) -> dict:
        """What the judge reads: every result of the current step in full, the others in one line each. With parallel
        processes each result says its scope, and the results of the single processes come first, those on the whole
        file last (`_scope`)."""
        here = [entry for entry in self.results if self.of_current(entry)]
        earlier = [entry for entry in self.results if not self.of_current(entry)]
        if not self.confirmed.streams:
            return {"of_this_step": [{"ref": entry["ref"], **entry["item"]} for entry in here],
                    "of_earlier_steps": [self.result_line(entry) for entry in earlier]}
        here.sort(key=lambda entry: _scope(self, entry)[0])
        earlier.sort(key=lambda entry: _scope(self, entry)[0])
        return {"of_this_step": [{"ref": entry["ref"], "scope": _scope(self, entry)[1], **entry["item"]}
                                 for entry in here],
                "of_earlier_steps": [f"{self.result_line(entry)} [scope: {_scope(self, entry)[1]}]"
                                     for entry in earlier]}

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
        """A done of the judge on the current criterion (plan A, B, D, G, block 2, §§2.5-2.6): accepted only with refs
        of the register, the criterion of the required selection only on its own result, only when no requirement of
        the step is empty (`step_boxes`), with at least one cited result for each requirement a result satisfies (the
        same result may serve several), and with the state the requirements give (`step_status`): a declaration in
        disagreement, in either direction, is sent back with the state of the step, so that its text for the person
        never says another state. The counts of Python, the profile of the data and the confirmed Define are sources
        without a reference: a step that only they satisfy needs none. Accepted: the criterion is closed with the
        judge's text for the person and the next open one begins. Refused: `notice` says why. True when accepted."""
        current, self.notice = self.current, None
        if self.states[current] is not None:  # closed by the application: no declaration changes it
            return False
        known = {entry["ref"] for entry in self.results}
        refs = list(dict.fromkeys(turn.refs))
        valid, unknown = [r for r in refs if r in known], [r for r in refs if r not in known]
        state = getattr(turn, "state", None) or SYNTHESIS_STATE
        boxes = step_boxes(self, self.phase, current)
        sourced = bool(boxes) and all(box["status"] == TRUE and not box["refs"] for box in boxes)
        synthesis = self.phase == "Analyze" and current == SYNTHESIS_CRITERION
        # a synthesis when work gives no result as evidence (only the counts of the application, its sources and the
        # documented limits): no reference to cite, an answer limited to those facts (review of block 3, S1); never
        # when a result is given, and never with a reference that is not one of them
        facts_only = synthesis and not refs and not synthesis_evidence(self)
        why, kind = "", ""
        if not valid and not sourced and not facts_only:
            why, kind = ((f"the references {', '.join(unknown)} are not in the register", "unknown") if unknown
                         else ("it cites no result of the register" + (
                             f": work gives these results as evidence: {', '.join(sorted(synthesis_evidence(self), key=_ref_order))}"
                             if synthesis else ""), "no_reference"))
        elif self.phase == "Analyze" and current == SELECTION_CRITERION:
            done = self.selection if (self.selection or {}).get("status") == "done" else None
            if done is None:
                why = (f"{_selection_words(self)}, on the measure and every possible cause, is not in the register")
            elif done["ref"] not in valid:
                why = f"it does not cite the result of the selection ({done['ref']})"
        empty = [box for box in boxes if box["status"] == EMPTY]
        if not why and synthesis:
            why, kind = synthesis_refs_problem(self, refs, kinds=True)
        if not why and empty:
            why = "these results of the step are not in the register: " + "; ".join(
                box["what"] + (f" (described by {', '.join(box['described'])}, which does not compare: the "
                               "comparison is missing)" if box.get("described") else "")
                + (f" ({', '.join(box['narrower'])}: {NARROWER})" if box.get("narrower") else "") for box in empty)
        if not why and (uncited := [box for box in boxes if box["status"] == TRUE and box["refs"]
                                    and not set(box["refs"]) & set(valid)]):
            why = "it cites no result for these requirements of the step, which the register satisfies: " + "; ".join(
                f"{box['what']} ({', '.join(box['refs'])})" for box in uncited)
        # the same table for every step, the required selection included (R7 of the review of block 2): its own check
        # on the reference above stays, its state follows its requirement
        computed = step_status(boxes) if boxes else None
        if getattr(turn, "state", None) is None and computed in (ESTABLISHED, PARTIAL):
            state = computed  # no state declared (the form of a step without questions allows it): the table's
        if not why and computed is not None and state != computed:
            refused = [box["what"] for box in boxes if box["status"] == REFUSED_BOX]
            why = (f"the state of the step is {computed}, not {state}" + (
                f": refused for a limit of the data: {'; '.join(refused)}" if refused
                else ": every requirement of the step is satisfied") + f". Declare it {computed}, with a text for the "
                "person that says the same")
        if why:
            self.notice = self.confirmed.conceal(
                f"The declaration «done, {state}» was not accepted: {why}. The step stays open.")
            self.declined.append({"phase": self.phase, "step": CRITERIA[self.phase][current], "kind": kind or "state",
                                  "why": why})
            return False
        on = (FACTS_ONLY if facts_only else
              ', '.join(valid) or ', '.join(dict.fromkeys(s for b in boxes for s in b['sources'])))
        text = state + f" on {on}: " + turn.reading
        if unknown:
            text += f" (references not in the register, left out: {', '.join(unknown)})"
        self.states[current] = text
        self.codes[step_key(self.phase, current)] = state
        self.for_person[current] = turn.for_person.strip()
        self.keep_closing(current, valid)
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


def _response_fields() -> dict[str, tuple[str, ...]]:
    """The parameters that hold the response of each method that tells the response (the measure studied) from what
    groups or explains it (B of the third review of block 2): read from the contracts the application already uses for
    the comparisons, the value that counts and the charts over time, and completed for the other methods with a
    response. A symmetric method (the chi-square test of independence) and a method of one column have none."""
    from src.agent.conversation import EVENT_FIELDS

    fields = {cap: (response,) for cap, (response, _) in COMPARISON_TOOLS.items()}
    fields.update({cap: (column,) for cap, (column, _) in EVENT_FIELDS.items() if cap != "pareto_analysis"})
    fields.update({cap: tuple(columns) for cap, columns in TIME_CHARTS.items()})
    fields.update({"two_way_anova": ("response_col",), "simple_linear_regression": ("y_col",),
                   "scatter_chart": ("y_col",), "multiple_regression_selection": ("y_col",),
                   "grouped_numeric_summary": ("numeric_col", "label_col"), "line_chart": ("y_col", "label_col"),
                   "boxplot_chart": ("column",), "histogram_chart": ("column",), "normal_capability": ("value_col",),
                   "one_sample_ttest": ("column",)})
    return fields
FACTS_REF = "the counts computed by Python at the confirmation"
PROFILE_SOURCE = "the profile of the data, written by the application"
DEFINE_SOURCE = "the confirmed Define"
# What a result gives a requirement (plan A, B, D, G, block 2, §2.1): a test, a description, or both. Read from the
# analysis and from what its result holds, never from its sentence.
TEST_TOOLS = frozenset({"one_way_anova", "two_sample_ttest", "mann_whitney_test", "paired_ttest", "wilcoxon_test",
                        "two_proportion_test_dataset", "one_proportion_test_dataset", "one_sample_ttest",
                        "normality_shapiro", "normality_anderson", "simple_linear_regression", LINEAR_SELECTION,
                        LOGISTIC_SELECTION})
BOTH_TOOLS = frozenset({"normal_capability", "imr_chart", "xbar_r_chart", "p_chart", "c_chart"})
DESCRIBING_TOOLS = ("grouped_numeric_summary", "boxplot_chart", "bar_chart", "pareto_analysis", "categorical_summary")
# The issue codes with which the gates of a tool say that the data cannot give the analysis (§2.4): a statistical
# limit. Any other code is an error of the request, which another request can avoid: it never closes a requirement.
DATA_LIMIT_CODES = frozenset({"NOT_ESTIMABLE", "INSUFFICIENT_VALID_VALUES", "CONSTANT_COLUMN", "TOO_FEW_ROWS",
                              "NEGATIVE_COUNTS", "NON_POSITIVE_TOTAL", "EMPTY_DATASET", "NO_NUMERIC_COLUMNS",
                              "NON_FINITE", "INVALID_COUNTS"})
DATA_LIMIT, REQUEST_ERROR, BLOCKED = "data limit", "request", "blocked"
NO_INTERACTION_TEST = "interaction not verified with a test"

# The states of a step (§2.6): one table, used by the judge's declaration, the end of the requests, the closing of the
# phase and what the synthesis reads. The code is kept apart from the sentence that describes it (`Chain.codes`).
ESTABLISHED, PARTIAL, LIMIT = "established", "partial", "documented limit"
NOT_APPLICABLE, NOT_REACHED, ERROR = PRESET, "not reached", "stopped by an error of the application"
# a step the person stopped while it was open, apart from the steps after it, never reached (R7 of the review)
STOPPED = "stopped by the person"
STOPPED_STATE = "stopped by the person before it was done"
NOT_REACHED_STATE = "not reached: the assessment stopped before this step"
COMPLETED = (ESTABLISHED, PARTIAL, SYNTHESIS_STATE)
LAST_READING = "; the judge's last reading: "
INTERPRETATION_MISSING = ("the results the step needs are in the register, but no reading of them was accepted before "
                          "its requests ended: the interpretation is missing")


def step_key(phase: str, index: int) -> str:
    """The key of a step in `Chain.codes`."""
    return f"{phase} {index}"


def step_status(boxes: list[dict], *, exhausted: bool = False, preset: bool = False, stopped: str | None = None):
    """The state of a step from its requirements (`step_boxes`) and why it stopped, as the table of §2.6 says:
    excluded by Define → not applicable; every requirement satisfied → established; at least one satisfied and every
    other refused for a statistical limit → partial; none satisfied and every one refused → documented limit; a
    requirement still empty → open (None) while requests are left, then incomplete with at least one satisfied, failed
    without. An error, an interruption or a step never reached keeps its own state; an empty list of requirements gives
    no state (the rule «every one true» does not hold on nothing)."""
    if preset:
        return NOT_APPLICABLE
    if stopped:
        return stopped
    if not boxes:
        return None
    states = [box["status"] for box in boxes]
    if all(state == TRUE for state in states):
        return ESTABLISHED
    if EMPTY not in states:
        return PARTIAL if TRUE in states else LIMIT
    if not exhausted:
        return None
    return INCOMPLETE if TRUE in states else FAILED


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
    """The results of the register of these analyses, with their arguments and the columns they read. A result on a
    summary table is not a result on the rows of the file (§2.1): it stays in the register, it gives no requirement."""
    for entry in chain.results:
        source = entry.get("source") or {}
        if (source.get("capability") in capabilities and "refused_by_the_tool" not in entry["item"]
                and not source.get("summary_table")):
            yield entry, source.get("arguments") or {}, source.get("columns") or []


def _kind(entry: dict) -> str:
    """What a result gives a requirement: «test», «description» or «both»."""
    source = entry.get("source") or {}
    cap = source.get("capability")
    if cap == "two_way_anova":  # a result recorded before the check of the term keeps its acceptance
        return "both" if source.get("interaction_estimated", True) else "description"
    if cap == CHI_SQUARE:
        return "both" if (source.get("shares") or {}).get("groups") else "test"
    return "test" if cap in TEST_TOOLS else "both" if cap in BOTH_TOOLS else "description"


def _attempts(chain, test) -> list[dict]:
    """The analyses of the requests of the assessment that `test(capability, arguments)` accepts and that did not run:
    refused (with their reason and whether it is a limit of the data) or not run because another analysis of the same
    request was refused (§2.4). From the register of the exchanges, never from the chat's words."""
    return [item for item in chain.refusals
            if item.get("capability") and test(item["capability"], item.get("arguments") or {})]


def _refusal(chain, test, accepts=()) -> str | None:
    """The refusal that makes a requirement impossible in this step: every analysis that answers it (`accepts`) was
    refused by its tool because the data cannot give it; its requests and reasons. A request error, an analysis blocked
    by another, or an alternative not yet refused keeps the requirement open (§2.4)."""
    limits = [item for item in _attempts(chain, test)
              if item.get("status", "refused") == "refused" and item.get("kind") == DATA_LIMIT]
    if not limits or not set(accepts or {item["capability"] for item in limits}) <= {item["capability"] for item in limits}:
        return None
    return "; ".join(dict.fromkeys(f"refused in {item['request']}: {item['reason']}" for item in limits))


def _impediments(chain, test) -> list[str]:
    """What stopped the analyses of a requirement that is still open: the last three, for the asker and the judge."""
    lines = []
    for item in _attempts(chain, test):
        if item.get("status") == "blocked":
            lines.append(f"{item['request']}: {item.get('name') or item['capability']} did not run because "
                         f"{', '.join(item.get('blocked_by') or ['another analysis'])} was refused")
        else:
            kind = " (a limit of the data)" if item.get("kind") == DATA_LIMIT else ""
            lines.append(f"{item['request']}: {item.get('name') or item['capability']} refused{kind}: {item['reason']}")
    return list(dict.fromkeys(lines))[-3:]


def _tried(chain, test) -> dict:
    """What every analysis that answers a requirement still open met when it did not run, by kind (§2.4), for what the
    synthesis reads of the requirements not established: the refusals for a limit of the data (the analysis, its request
    and reason), whether one was refused for an error of the request, whether one was blocked by another. Read from the
    register at the call, never kept: the state of the box does not change with it."""
    attempts = _attempts(chain, test)
    refused = [item for item in attempts if item.get("status", "refused") == "refused"]
    limits: dict[str, dict] = {}  # one line for each reason: the analyses and the requests it refused
    for item in refused:
        if item.get("kind") == DATA_LIMIT:
            seen = limits.setdefault(item["reason"], {"names": {}, "requests": {}})
            seen["names"][item.get("name") or item["capability"]] = None
            seen["requests"][item["request"]] = None
    return {"data_limit": [f"{'; '.join(seen['names'])} (refused in {', '.join(seen['requests'])}): {reason}"
                           for reason, seen in limits.items()],
            "data_limit_reasons": list(limits),
            "request_error": any(item.get("kind") != DATA_LIMIT for item in refused),
            "blocked": any(item.get("status") == "blocked" for item in attempts)}


def _two_way_on(measure: str, pair):
    """The test of the requests of the analysis with interaction of `measure` on the two columns of `pair`."""
    return lambda cap, args: (cap == "two_way_anova" and args.get("response_col") == measure
                              and {args.get("factor_a"), args.get("factor_b")} == set(pair)
                              and args.get("include_interaction") is not False)


def together_described(chain, box: dict) -> str | None:
    """What a requirement of «conditions by groups together» satisfied only by a description of the combinations of the
    groups says to the person and to the synthesis, in place of its `what` («with their interaction»): described, the
    interaction not verified with a test, and, if the register documents it, that the test was refused because the data
    cannot give it. From the fields of the requirement (measure, columns), never from the sentence; the refusal read from
    the register at the call, as `_tried` does. None for any other requirement."""
    from src.agent.dmaic_auto import texts as T

    fields = box.get("requirement") or box
    columns = list(fields.get("columns") or [])
    if box.get("note") != NO_INTERACTION_TEST or len(columns) != 2:
        return None
    measure = fields.get("measure", chain.confirmed.measure)
    refs = list(box.get("refs") or box.get("evidence") or [])
    text = T.STEP_FOR_PERSON["together_described"].format(measure=measure, first=columns[0], second=columns[1],
                                                          refs=", ".join(refs))
    found = chain.confirmed.conceal(_tried(chain, _two_way_on(measure, columns))["data_limit_reasons"])
    if found:
        text += T.STEP_FOR_PERSON["together_refused"].format(reason="; ".join(reason.rstrip(". ") for reason in found))
    return text


def _obstacles(chain, test) -> dict:
    """The fields of a box on what stopped its analyses: the last ones for the asker and the judge (`impediments`) and
    all of them by kind for the synthesis (`tried`)."""
    return {"impediments": _impediments(chain, test), "tried": _tried(chain, test)}


def _requirement(chain, phase: str, index: int, question: str, columns=(), process=None, *, ordered: bool = False,
                 scope: str | None = None) -> dict:
    """The stable key of a requirement and its fields (§2.1): phase, step, statistical question, measure, value that
    counts, the columns it reads besides the measure, scope and process. Original values, never read from the sentence
    `what`; the columns of a symmetric comparison in a fixed order, those of a directional one as given."""
    measure = chain.confirmed.measure
    event = chain.confirmed.event if _measure_kind(chain) == "yes_no" else None
    columns = [str(name) for name in columns]
    columns = columns if ordered else sorted(columns)
    scope = scope or ("each process" if process is not None else "whole file")
    fields = {"phase": phase, "step": CRITERIA[phase][index], "question": question, "measure": measure,
              **({"event": event} if event is not None else {}), "columns": columns, "scope": scope,
              **({"process": process} if process is not None else {})}
    key = (f"{phase[0]}{index + 1}:{question}:{measure}" + (f"={event}" if event is not None else "")
           + (":" + "+".join(columns) if columns else "") + (f"@{process}" if process is not None else ""))
    return {"key": key, "requirement": json_safe(fields)}


def _box(what: str, refs, refusal: str | None = None, other=(), *, requirement: dict | None = None, sources=(),
         kinds: dict | None = None, described=(), impediments=(), note: str | None = None, narrower=(),
         tried: dict | None = None) -> dict:
    """A requirement of the step and whether the register satisfies it: true (results of the register, or a source of
    the application without a reference: the counts of Python, the profile of the data, the confirmed Define),
    refused (`refusal`: a statistical limit for every analysis that answers it) or empty. `kinds`: what each reference
    gives; `described`: results that only describe what it asks to compare; `impediments`: what stopped its requests;
    `narrower`: results that compare only some of the groups it asks to compare (R3 of the review of block 2);
    `tried`: what all its analyses met by kind (`_tried`), read only by the synthesis and never copied in the closing."""
    refs, sources = list(dict.fromkeys(refs)), list(dict.fromkeys(sources))
    done = bool(refs or sources)
    box = {"what": what, "status": TRUE if done else REFUSED_BOX if refusal else EMPTY, "refs": refs,
           "sources": sources, "refusal": None if done else refusal, "other": list(dict.fromkeys(other)),
           "evidence": {ref: (kinds or {}).get(ref, "result") for ref in refs},
           "described": [] if done else [ref for ref in dict.fromkeys(described) if ref not in refs],
           "impediments": [] if done else list(impediments), "note": note,
           **({"tried": tried} if tried and not done else {}),
           **({"narrower": [ref for ref in dict.fromkeys(narrower) if ref not in refs]}
              if narrower and not done else {})}
    return {**box, **(requirement or {})}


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


def _as_confirmed(chain, capability: str, arguments: dict) -> bool:
    """A chart over time read with what the person confirmed in Define (R2 of the review of block 2): the confirmed
    time order (its column or a period column made from it, or the row order), the confirmed rational subgroups for the
    chart of the subgroup means, the confirmed value that counts for the chart of a share. A result or a refusal of a
    chart made otherwise answers another configuration: it never satisfies, nor makes impossible, the confirmed one."""
    confirmed = chain.confirmed
    if confirmed.order_mode == "column" and (arguments.get("order_mode") != "column"
                                             or arguments.get("order_col") not in confirmed.order_columns):
        return False
    if confirmed.order_mode == "row_order" and arguments.get("order_mode") != "row_order":
        return False
    if capability == "xbar_r_chart" and confirmed.subgroups and arguments.get("subgroup_col") not in confirmed.subgroups:
        return False
    if capability == "p_chart" and _measure_kind(chain) == "yes_no" and confirmed.event is not None:
        return confirmed.counts(arguments.get("counted_label"))
    return True


def _run_boxes(chain, kind: str) -> list[dict]:
    """Measure 2 with a confirmed time order column: how the values of the measure move along it, for each process
    (a line chart whose X is the confirmed order or a period column made from it). For a measure of good and bad units
    the chart draws a share for each X value, so its X must gather more than one row in most of its values: the
    timing of each unit draws no share. The value that counts is the confirmed one, on its type."""
    if chain.confirmed.order_mode != "column":
        return []
    measure, boxes = chain.confirmed.measure, []
    for process in _processes(chain):
        def fits(cap, args, process=process):
            x = args.get("x_col")
            if cap != "line_chart" or x not in chain.confirmed.order_columns:
                return False
            if kind != "yes_no":
                return _on(chain, process, [args.get("y_col")], [args.get("group_col")])
            # C of the third review of block 2: the share of the value that counts for each value of the order
            # (`label_measure` share), never the number of rows with it (the default, count): the same count is another
            # share on another number of units
            return (_on(chain, process, [args.get("label_col")], [args.get("group_col")])
                    and chain.confirmed.counts(args.get("counted_label")) and _gathers(chain, x, process)
                    and (args.get("label_measure") or "count") == "share")
        refs = [entry["ref"] for entry, args, _ in _entries(chain, ("line_chart",)) if fits("line_chart", args)]
        what = (f"how the share of the rows of `{measure}` with the value that counts {chain.confirmed.event!r} "
                f"(label_measure \"share\", not the count) moves along the confirmed time order"
                if kind == "yes_no" else f"how the values of `{measure}` move along the confirmed time order")
        boxes.append(_box(f"{what}{_where(chain, process)}",
                          refs, _refusal(chain, fits, ("line_chart",)),
                          requirement=_requirement(chain, "Measure", 1, "time", chain.confirmed.order_columns[:1],
                                                   process), **_obstacles(chain, fits)))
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


def _described(chain, condition) -> list[str]:
    """The results that describe the measure by the groups of `condition` without comparing them (§2.1): a summary,
    chart or table of the measure by those groups. They never satisfy a comparison."""
    measure = chain.confirmed.measure
    return [entry["ref"] for entry, args, columns in _entries(chain, DESCRIBING_TOOLS)
            if measure in _values(args, columns) and condition in _values(args, columns)]


def _share_boxes(chain) -> list[dict]:
    """Analyze 1 with a yes/no measure (phase 3): for each condition by groups, the share of the value that counts
    compared among all its groups. The chi-square test of the measure against the condition does it (in either order:
    the test is symmetric); the test of two proportions only when the condition has two groups, where it is the same
    test as the chi-square of the 2×2 table, and on the confirmed value that counts: a pair of groups among more does
    not compare all of them. A summary of the shares by group describes them and leaves the comparison open (§2.1)."""
    measure, event, boxes = chain.confirmed.measure, chain.confirmed.event, []
    for condition in chain.grouped:
        def fits(cap, args, condition=condition):
            if cap == CHI_SQUARE:
                return {args.get("row_col"), args.get("col_col")} == {measure, condition}
            return (cap == TWO_PROPORTIONS and chain.levels.get(condition) == 2
                    and args.get("outcome_col") == measure and args.get("group_col") == condition
                    and chain.confirmed.counts(args.get("success_value")))
        found = [entry for entry, args, _ in _entries(chain, (CHI_SQUARE, TWO_PROPORTIONS))
                 if fits(entry["source"]["capability"], args)]
        # two of the groups among more, on the value that counts: a narrower question, kept apart (R3)
        narrower = [entry["ref"] for entry, args, _ in _entries(chain, (TWO_PROPORTIONS,))
                    if entry not in found and args.get("outcome_col") == measure and args.get("group_col") == condition
                    and chain.confirmed.counts(args.get("success_value"))]
        kinds = {entry["ref"]: _kind(entry) for entry in found}
        described = _described(chain, condition)
        note = None
        if found and not any(kind == "both" for kind in kinds.values()) and not described:
            note = "the comparison is done; the shares within each group are not described"
        accepts = (CHI_SQUARE, *((TWO_PROPORTIONS,) if chain.levels.get(condition) == 2 else ()))
        boxes.append(_box(f"the share of {event} of `{measure}` compared among all the groups of `{condition}` on the "
                          "whole file, with the strength and the significance of the association",
                          [entry["ref"] for entry in found], _refusal(chain, fits, accepts),
                          requirement=_requirement(chain, "Analyze", DIFFERENCES_CRITERION, "compare", [condition]),
                          kinds=kinds, described=described, **_obstacles(chain, fits), note=note,
                          narrower=narrower))
    return boxes


def requirement_record(box: dict) -> dict:
    """A requirement as the closing of its step keeps it (R8 of the review of block 2): key, what it asks, its state,
    what each reference gives, what only describes or compares part of it, its note and the documented refusal."""
    requirement = box.get("requirement") or {}
    record = {"key": box.get("key"), "what": box["what"], "status": box["status"],
              **{name: requirement[name] for name in ("question", "scope", "columns", "process") if name in requirement},
              "evidence_level": evidence_level(box),
              "evidence": dict(box.get("evidence") or {}), "sources": list(box.get("sources") or [])}
    for field_name in ("described", "narrower", "impediments"):
        if box.get(field_name):
            record[field_name] = list(box[field_name])
    if box.get("note"):
        record["note"] = box["note"]
    if box.get("refusal"):
        record["refusal"] = box["refusal"]
    return record


def evidence_level(box: dict) -> str:
    """What a requirement rests on (block 3, §3.1), from its state and what each of its references gives: a test, a
    description, both, a source of the application without a reference; missing, with the results that only describe
    it or compare part of it (a description is never the missing test); or not obtainable, refused for a limit of the
    data."""
    if box["status"] == TRUE:
        kinds = set((box.get("evidence") or {}).values())
        if not box.get("refs"):
            return "a source of the application: " + ", ".join(box.get("sources") or [])
        if "both" in kinds or {"test", "description"} <= kinds:
            return "test and description"
        return "test" if kinds == {"test"} else "description" if kinds == {"description"} else "result"
    if box["status"] == REFUSED_BOX:
        return "not obtainable: refused for a limit of the data"
    level = "missing"
    if box.get("described"):
        level += f": only described by {', '.join(box['described'])}, a description, not the test"
    if box.get("narrower"):
        level += f"; {', '.join(box['narrower'])} {NARROWER}"
    return level


EVIDENCE, DESCRIBES, CONSULTED, REFUSED_RESULT, OF_THE_STEP = (
    "evidence", "description only", "consulted", "refused by the tool", "result of the step")


def result_roles(chain, phase: str, index: int, boxes: list[dict], cited=()) -> dict:
    """What each result of a step is for it (block 3, §3.1): evidence of a requirement (its keys), a description of a
    requirement still missing (its keys), a refusal of the tool (never evidence), a result the step cited without a
    requirement, or only consulted; with how many times it had run and been given again at that moment. The results of
    a step without requirements are all its own. In the order of the register."""
    here, cited = [phase, index], set(cited)
    out = {}
    for entry in chain.results:
        ref = entry["ref"]
        supports = [box.get("key") or box["what"] for box in boxes if ref in box["refs"]]
        describes = [box.get("key") or box["what"] for box in boxes
                     if ref in (box.get("described") or []) or ref in (box.get("narrower") or [])]
        if not (here in entry.get("steps", []) or ref in cited or supports or describes):
            continue
        if "refused_by_the_tool" in entry["item"]:
            role = REFUSED_RESULT
        elif supports:
            role = EVIDENCE
        elif describes:
            role = DESCRIBES
        elif not boxes or ref in cited:
            role = OF_THE_STEP
        else:
            role = CONSULTED
        out[ref] = {"role": role, **({"supports": supports} if supports else {}),
                    **({"describes": describes} if describes else {}), "times": entry.get("times", 1),
                    **({"reused": entry["reused"]} if entry.get("reused") else {})}
    return out


def step_boxes(chain, phase: str, index: int) -> list[dict]:
    """The boxes of a step, each reference with what it gives the requirement (test, description or both, from the
    analysis and its result; R8 of the review of block 2), as `_step_boxes` finds them."""
    boxes = _step_boxes(chain, phase, index)
    kinds = None
    for box in boxes:
        if any(kind == "result" for kind in (box.get("evidence") or {}).values()):
            kinds = kinds or {entry["ref"]: _kind(entry) for entry in chain.results}
            box["evidence"] = {ref: kinds.get(ref, "result") if kind == "result" else kind
                               for ref, kind in box["evidence"].items()}
    return boxes


def _step_boxes(chain, phase: str, index: int) -> list[dict]:
    """The boxes of a step of Measure or Analyze. A step the confirmed Define rules out is closed by the application
    and never judged; a step with no box (the synthesis) imposes nothing. Each box is a requirement with its stable key
    and scope (§2.1)."""
    measure, kind, view = chain.confirmed.measure, _measure_kind(chain), chain.confirmed.view
    processes, boxes = _processes(chain), []

    def req(question, columns=(), process=None, **more):
        return _requirement(chain, phase, index, question, columns, process, **more)

    if phase == "Measure" and index == 0:
        return [_box("the profile of the data", [], sources=[PROFILE_SOURCE], requirement=req("data")),
                _box(f"the reliability of the measure as confirmed in Define: {view.get('measure_reliability')}",
                     [], sources=[DEFINE_SOURCE], requirement=req("reliability"))]
    if phase == "Measure" and index == 1:
        facts = (view.get("facts_computed_by_python") or {}).get("whole_file") or {}
        if kind == "yes_no" and facts.get("share_pct") is not None:
            return [_box(f"the overall share of the value that counts of `{measure}`, with the number of units",
                         [], sources=[FACTS_REF], requirement=req("share")), *_run_boxes(chain, kind)]
        for process in processes:
            refs = [entry["ref"] for entry, args, columns in _entries(chain, LOCATION_TOOLS)
                    if _on(chain, process, _values(args, columns), (args.get("group_col"), args.get("group_col_2")))]
            boxes.append(_box(f"the location and the variability of `{measure}`{_where(chain, process)}", refs,
                              requirement=req("location", (), process)))
            if kind == "numeric":
                refs = [entry["ref"] for entry, args, _ in _entries(chain, ("histogram_chart",))
                        if _on(chain, process, [args.get("column")], [args.get("group_col")])]
                boxes.append(_box(f"the shape of the distribution of `{measure}`{_where(chain, process)}", refs,
                                  requirement=req("shape", (), process)))
        return boxes + _run_boxes(chain, kind)
    if phase == "Measure" and index == 2:
        fitting = _fitting_chart(chain)
        for process in processes:
            column = _column_of(chain, process)

            def near(cap, args, column=column):
                return cap == fitting and _chart_on(cap, args, column)

            def fits(cap, args):
                return near(cap, args) and _as_confirmed(chain, cap, args)
            refs = [entry["ref"] for entry, args, _ in _entries(chain, (fitting,)) if fits(fitting, args)]
            # what blocked the requests: also a chart asked otherwise than Define confirmed, which never closes it
            boxes.append(_box(f"{CHART_WORDS[fitting]} of `{measure}`{_where(chain, process)}, in the confirmed time "
                              "order", refs, _refusal(chain, fits, (fitting,)),
                              requirement=req("control chart", (), process), **_obstacles(chain, near)))
        return boxes
    if phase == "Measure" and index == 3:
        low, high = chain.confirmed.limits
        reference = chain.confirmed.reference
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
                                  "limits", refs, _refusal(chain, fits, ("normal_capability",)),
                                  requirement=req("capability", (), process), **_obstacles(chain, fits)))
        elif reference is not None:
            # a test cannot be divided by process: on the whole measure, as the judge's text; a test on the column of
            # one process is not the comparison of the whole measure (§2.1)
            test_tool = "one_proportion_test_dataset" if kind == "yes_no" else "one_sample_ttest"

            def fits(cap, args):
                if kind == "yes_no":
                    return (cap == "one_proportion_test_dataset" and args.get("outcome_col") == measure
                            and chain.confirmed.counts(args.get("success_value"))
                            and _same(args.get("target_prop"), reference))
                return (cap == "one_sample_ttest" and args.get("column") == measure
                        and _same(args.get("target"), reference))
            refs = [entry["ref"] for entry, args, _ in _entries(chain, ("one_proportion_test_dataset", "one_sample_ttest"))
                    if fits(entry["source"]["capability"], args)]
            boxes.append(_box(f"the comparison of the level of `{measure}` with the confirmed target", refs,
                              _refusal(chain, fits, (test_tool,)), requirement=req("target", scope="whole file"),
                              **_obstacles(chain, fits)))
        return boxes
    if phase == "Analyze" and index == DIFFERENCES_CRITERION:
        pairs = view.get("pairs")
        if pairs:
            def fits(cap, args):
                return (cap in PAIRED_TOOLS and {args.get("before_col"), args.get("after_col")} == set(pairs.values())
                        and args.get("rows_are_pairs") is not False)
            found = [entry for entry, args, _ in _entries(chain, PAIRED_TOOLS)
                     if fits(entry["source"]["capability"], args)]
            return [_box(f"`{measure}` before and after, compared as pairs", [entry["ref"] for entry in found],
                         _refusal(chain, fits, PAIRED_TOOLS),
                         requirement=req("pairs", [pairs.get("before"), pairs.get("after")], ordered=True),
                         kinds={entry["ref"]: _kind(entry) for entry in found},
                         **_obstacles(chain, fits))]
        if kind == "yes_no":
            return _share_boxes(chain)
        for condition in chain.grouped:
            def on(cap, args, condition=condition):
                fields = COMPARISON_TOOLS.get(cap)
                return bool(fields) and args.get(fields[0]) == measure and args.get(fields[1]) == condition

            def fits(cap, args, condition=condition):
                # a test of two groups compares all the groups only when the condition has two (R3 of the review of
                # block 2): among more groups it answers a narrower question, kept apart, never the comparison
                return on(cap, args) and (cap == "one_way_anova" or (chain.levels.get(condition) == 2
                                                                     and args.get("group_a") != args.get("group_b")))
            entries = [entry for entry, args, _ in _entries(chain, tuple(COMPARISON_TOOLS))
                       if on(entry["source"]["capability"], args)]
            found = [entry for entry in entries if fits(entry["source"]["capability"], entry["source"]["arguments"])]
            accepts = ("one_way_anova", *(("two_sample_ttest", "mann_whitney_test")
                                          if chain.levels.get(condition) == 2 else ()))
            boxes.append(_box(f"`{measure}` compared between the groups of `{condition}` on the whole file, with the "
                              "size and the significance of the differences", [entry["ref"] for entry in found],
                              _refusal(chain, fits, accepts), requirement=req("compare", [condition]),
                              kinds={entry["ref"]: _kind(entry) for entry in found},
                              described=_described(chain, condition), **_obstacles(chain, on),
                              narrower=[entry["ref"] for entry in entries if entry not in found]))
        return boxes
    if phase == "Analyze" and index == TOGETHER_CRITERION:
        stream = chain.confirmed.stream_col
        grouped = chain.grouped
        pairs = ([(stream, other) for other in grouped if other != stream] if stream in grouped
                 else [(a, b) for i, a in enumerate(grouped) for b in grouped[i + 1:]])
        for pair in pairs:
            def fits(cap, args, pair=pair):
                if kind == "yes_no" and cap == "grouped_numeric_summary":  # the table of the shares, or the ANOVA below
                    return (args.get("label_col") == measure and chain.confirmed.counts(args.get("counted_label"))
                            and {args.get("group_col"), args.get("group_col_2")} == set(pair))
                return _two_way_on(measure, pair)(cap, args)
            found = [entry for entry, args, _ in _entries(chain, ("two_way_anova", "grouped_numeric_summary"))
                     if fits(entry["source"]["capability"], args)
                     and (entry["source"]["capability"] != "two_way_anova"
                          or entry["source"].get("interaction_estimated", True))]
            kinds = {entry["ref"]: _kind(entry) for entry in found}
            tested = any(kind_of in ("test", "both") for kind_of in kinds.values())
            accepts = ("two_way_anova", "grouped_numeric_summary") if kind == "yes_no" else ("two_way_anova",)
            boxes.append(_box(f"`{measure}` read on `{pair[0]}` and `{pair[1]}` together, with their interaction",
                              [entry["ref"] for entry in found], _refusal(chain, fits, accepts),
                              requirement=req("together", pair, scope="pair"), kinds=kinds,
                              **_obstacles(chain, fits),
                              note=NO_INTERACTION_TEST if found and not tested else None))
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
                accepts = ("scatter_chart", *(("simple_linear_regression",) if process is None else ()))
                boxes.append(_box(f"the shape of the relation of `{measure}` with `{condition}`"
                                  f"{_where(chain, process).replace(' for ', ' within ')}", refs,
                                  _refusal(chain, fits, accepts), requirement=req("relation", [condition], process),
                                  **_obstacles(chain, fits)))
        return boxes
    if phase == "Analyze" and index == SELECTION_CRITERION:
        selection = chain.selection or {}
        refs = [selection["ref"]] if selection.get("status") == "done" else []
        refusal = selection.get("reason") if selection.get("status") == "refused" else None
        names = ", ".join(f"`{name}`" for name in chain.causes)
        y = f"`{measure}` = {chain.confirmed.event}" if kind == "yes_no" else f"`{measure}`"
        return [_box(f"{_selection_words(chain)}: {y} against every condition ({names})", refs, refusal,
                     requirement=req("selection", chain.causes), kinds={ref: "test" for ref in refs})]
    return []


def step_budget(chain, phase: str, index: int) -> int:
    """The requests of a step (user decision of 9 December 2026): the analyses it needs, as its boxes count them, plus
    SPARE_REQUESTS. A chart, a capability or a relation divided by process is one analysis for every process (the
    application divides it), so those boxes count once per process; 0 for a step without analyses. A requirement with
    two parts (a test and its description) is one box, counted once."""
    if not CRITERION_TOOLS[phase][index]:
        return 0
    boxes = step_boxes(chain, phase, index)
    divided = (phase == "Measure" and index in (1, 2, 3)) or (phase == "Analyze" and index == SHAPE_CRITERION)
    # the overall share of a measure of good and bad units is one box for all the processes (the counts of Python)
    shared = sum(1 for box in boxes if FACTS_REF in box["sources"])
    needed = shared + (len(boxes) - shared) // len(_processes(chain)) if divided else len(boxes)
    return max(1, needed) + SPARE_REQUESTS


def phase_requests(chain) -> int:
    """The exchanges of the phase: the sum of the requests of its open steps (no fixed share any more)."""
    return sum(step_budget(chain, chain.phase, index) for index, state in enumerate(chain.states) if state is None)


def box_line(chain, box: dict) -> str:
    """One line of a box, as the judge reads it: its state, what it asks, its references with what each gives (or the
    source of the application), then its key and scope, what only describes it and what blocked its requests."""
    if box["status"] == TRUE:
        line = f"true · {box['what']}: {', '.join(box['refs'] or box.get('sources') or [])}"
        if len(box["refs"]) and any(kind != "result" for kind in (box.get("evidence") or {}).values()):
            line += " (" + ", ".join(f"{ref} {box['evidence'][ref]}" for ref in box["refs"]) + ")"
    elif box["status"] == REFUSED_BOX:
        line = f"refused · {box['what']}: {box['refusal']}"
        if box["other"]:
            line += f"; a chart of another kind, which counts with this refusal as its reason: {', '.join(box['other'])}"
    else:
        line = f"not in the register · {box['what']}"
    if box.get("note"):
        line += f"; {box['note']}"
    if box.get("described"):
        line += (f"; described by {', '.join(box['described'])}, which does not compare the groups: the comparison "
                 "is still missing")
    if box.get("narrower"):
        line += (f"; {', '.join(box['narrower'])} {NARROWER}: the comparison of all the groups in one test is still "
                 "missing")
    if box.get("impediments"):
        line += "; what blocked it: " + " | ".join(box["impediments"])
    if box.get("key"):
        line += f" [key {box['key']}; scope: {box['requirement']['scope']}]"
    return chain.confirmed.conceal(line)


# a result of the register given again in place of computing it (second review of block 2, V3)
REUSED = "already in the register, given again without computing them again"


# a test of two groups of a condition with more groups (R3 of the review of block 2): each such test compares one pair,
# never all the groups at once, even when the tests of every pair are there
NARROWER = "compares two groups at a time, not all the groups of the condition"


def open_requirements(chain) -> list[dict]:
    """What the asker reads of the requirements of the current step (§2.5): the open ones, with their key, what they
    ask, the columns and the scope, the results that only describe them, what blocked their requests and the questions
    of this step that asked for them. The satisfied and the refused ones are not there: nothing to ask."""
    out = []
    for box in step_boxes(chain, chain.phase, chain.current):
        if box["status"] != EMPTY or not box.get("key"):
            continue
        requirement = box["requirement"]
        item = {"key": box["key"], "what": box["what"], "columns": [requirement["measure"], *requirement["columns"]],
                "scope": requirement["scope"] + (f" ({chain.confirmed.stream_col} = {requirement['process']})"
                                                 if "process" in requirement else "")}
        if box["described"]:
            item["described_by"] = (f"{', '.join(box['described'])}: a description, not the comparison asked; do not "
                                    "ask for the description again")
        if box.get("narrower"):
            item["narrower"] = (f"{', '.join(box['narrower'])}: {NARROWER}; the comparison of all the groups in one "
                                "test is still missing")
        if box["impediments"]:
            item["blocked"] = box["impediments"]
        if asked := chain.key_requests.get(box["key"]):
            item["asked_in"] = asked
        out.append(chain.confirmed.conceal(item))
    return out


# --- the lines Python computes from the register: limits, reliability, where to look first, verdicts (steps D, E) ---

def _number(value) -> str:
    return "n/a" if value is None else f"{value:.3g}"


def apart(value, limit) -> tuple[str, str]:
    """Two values that are compared, as `figure` writes them; with more digits when they differ and would read the
    same, so that what is printed never contradicts the sign computed from the values (`compared_numbers`)."""
    return compared_numbers.apart(value, limit, 6)


def _p_against(value, limit) -> str:
    """A p-value whose decision was taken against `limit` (alpha, or the entry threshold), written as `_number` does,
    with more digits only when it would otherwise read the same as the limit; "n/a" when absent."""
    return "n/a" if value is None else compared_numbers.against(value, limit, 3)


def _alpha(capability: str, metrics: dict, arguments: dict):
    """The significance level the decision of a test was taken at: from its result, else from the arguments of the
    call, else the default of the registered tool. None when none of them says it."""
    from src.agent.capability_registry import get_capability

    for value in (metrics.get("alpha"), (arguments or {}).get("alpha")):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
    registered = get_capability(capability)
    spec = next((item for item in registered.parameters if item.name == "alpha"), None) if registered else None
    return spec.default if spec is not None else None


def _p_and_threshold(values: dict, threshold) -> tuple[dict, str]:
    """Several p-values compared with one threshold: each written so that it never reads the same as the threshold,
    and the threshold with the most digits any of them needed (a threshold like 0.025 reads the same at any number of
    digits; 0.05/3 does not)."""
    if not isinstance(threshold, (int, float)):
        return {key: _number(value) for key, value in values.items()}, _number(threshold)
    shown, limit = {}, _number(threshold)
    for key, value in values.items():
        if value is None:
            shown[key] = "n/a"
            continue
        shown[key], its_limit = compared_numbers.apart(value, threshold, 3)
        limit = max(limit, its_limit, key=len)
    return shown, limit


# the two decisions each family of tests writes: any other text, or none, is no decision
ASSOCIATION_DECISIONS = {"Reject independence": True, "Do not reject independence": False}
NULL_DECISIONS = {"Reject H0": True, "Do not reject H0": False}


def decision_for_verdict(capability: str, decision) -> bool | None:
    """True when the test of `capability` rejects its hypothesis, False when it does not, None when its result gives
    no decision this application knows. Never derived from the p-value shown."""
    table = ASSOCIATION_DECISIONS if capability == CHI_SQUARE else NULL_DECISIONS
    return table.get(decision) if isinstance(decision, str) else None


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
        metrics = {**(entry["item"].get("key_metrics") or {}), **(source.get("exact") or {})}
        if cap == "normal_capability" and args.get("value_col") in chain.confirmed.measures():
            value = metrics.get("mean")
            for side, name, limit in (("lower", "lsl", low), ("upper", "usl", high)):
                if limit is not None and _same(args.get(name), limit) and _same(value, value):
                    process = _process_of(chain, args["value_col"])
                    out[(process, side)] = {"ref": entry["ref"], "process": process, "what": "mean", "value": value,
                                            "side": side, "limit": limit}
        elif reference is not None and cap in ("one_sample_ttest", "one_proportion_test_dataset"):
            # the level of the whole measure (plan A, B, D, G, block 2, §2.1): the original measure, never the column
            # of one process, and for a share the value that counts confirmed in Define
            value = metrics.get("sample_mean" if cap == "one_sample_ttest" else "observed_proportion")
            target = args.get("target" if cap == "one_sample_ttest" else "target_prop")
            column = args.get("column" if cap == "one_sample_ttest" else "outcome_col")
            counted = cap == "one_sample_ttest" or chain.confirmed.counts(args.get("success_value"))
            if column == chain.confirmed.measure and counted and _same(target, reference) and _same(value, value):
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
        value, limit = apart(item["value"], item["limit"])
        head = lines.setdefault(item["process"], [T.LIMITS["head"].format(
            where=where, ref=item["ref"], what=T.LIMITS[item["what"]], col=chain.confirmed.measure, value=value)])
        head.append(T.LIMITS[f"{item['side']}{item['sign']}"].format(value=value, limit=limit))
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


def _expected_side(chain) -> str | None:
    """Where the person confirmed the measure should be against the target: «below» or «above», or None."""
    target = (chain.confirmed.view.get("requirement") or {})
    target = target.get("target_value") if isinstance(target, dict) else None
    return (target or {}).get("expected_side") or None


def priority_facts(chain) -> dict:
    """What the synthesis reads apart to set its priorities (intervento 4, 16 December 2026), from values already
    computed, never a new statistic: the process with the worst result and the processes on the wrong side of the
    requirement, from the counts of Python on each confirmed process (`facts_computed_by_python`) compared with the
    confirmed target or limits, and with limits also the processes whose latest capability result has Cpk below its
    threshold; the condition whose addition improves the fit of the model most in the selection of the columns
    (`where_order`). Each item says what it is read on, and which way is worse as the person confirmed it; with no
    confirmed direction, no process is called worse. Built at the call, never kept; empty when nothing applies."""
    out = {}
    confirmed, measure = chain.confirmed, chain.confirmed.measure
    facts = (confirmed.view.get("facts_computed_by_python") or {}).get("by_process") or {}
    stream, kind = confirmed.stream_col, _measure_kind(chain)
    low, high = confirmed.limits
    reference = confirmed.reference
    name = lambda process: f"`{stream}` = {process}"  # noqa: E731
    if stream and facts and kind == "yes_no":
        rows = {process: item for process, item in facts.items() if item.get("rows_with_a_value")
                and item.get("share_pct") is not None}
        side = _expected_side(chain)
        lower = side == "below" or (side is None and confirmed.desired)
        higher = side == "above"
        event = next((item.get("value_that_counts") for item in rows.values()), confirmed.event)
        said = {process: f"{name(process)}: {item['rows_with_the_value_that_counts']} of {item['rows_with_a_value']} rows "
                         f"with `{measure}` = {event} ({item['share_pct']}%)" for process, item in rows.items()}
        if rows and (lower or higher):
            pick = max if lower else min
            worst = pick(item["share_pct"] for item in rows.values())
            out["worst_process"] = {
                "read_on": (f"the share of the rows with `{measure}` = {event} in each process, counted by Python; "
                            f"{'a higher' if lower else 'a lower'} share is worse, as confirmed in Define"),
                "processes": [said[process] for process, item in rows.items() if item["share_pct"] == worst]}
        if rows and reference is not None and (lower or higher):
            # the counts against the target, compared on the exact counts (never the rounded share)
            wrong = [process for process, item in rows.items()
                     if (item["rows_with_the_value_that_counts"] > reference * item["rows_with_a_value"]) == lower
                     and item["rows_with_the_value_that_counts"] != reference * item["rows_with_a_value"]]
            out["processes_on_the_wrong_side_of_the_target"] = {
                "read_on": (f"the share of each process against the confirmed target {figure(reference)}, which the "
                            f"share should be {'below' if lower else 'above'}; the target was tested on the whole file "
                            "only, so for each process this is a comparison of the counts, not a test"),
                "processes": [said[process] for process in wrong] or "none"}
    elif stream and facts and (low is not None or high is not None):
        rows = {process: item for process, item in facts.items() if item.get("values")
                and item.get("share_outside_pct") is not None}
        said = {process: f"{name(process)}: {item['outside_the_limits']} of {item['values']} values outside the "
                         f"confirmed limits ({item['share_outside_pct']}%)" for process, item in rows.items()}
        if rows:
            worst = max(item["share_outside_pct"] for item in rows.values())
            if worst > 0:
                out["worst_process"] = {
                    "read_on": ("the share of the values outside the confirmed limits in each process, counted by "
                                "Python; a larger share is worse"),
                    "processes": [said[process] for process, item in rows.items() if item["share_outside_pct"] == worst]}
            out["processes_with_values_outside_the_limits"] = {
                "read_on": "the processes with at least one value outside the confirmed limits, counted by Python",
                "processes": [said[process] for process, item in rows.items() if item["outside_the_limits"]] or "none"}
        below = []
        for process, entry in _latest_capabilities(chain).items():
            metrics = {**(entry["item"].get("key_metrics") or {}), **((entry.get("source") or {}).get("exact") or {})}
            cpk, threshold = metrics.get("cpk"), metrics.get("cpk_threshold")
            if process is not None and _finite(cpk) and _finite(threshold) and cpk < threshold:
                shown, limit = apart(cpk, threshold)
                below.append(f"{name(process)}: Cpk {shown} < {limit} ({entry['ref']})")
        if _latest_capabilities(chain):
            out["processes_with_cpk_below_the_threshold"] = {
                "read_on": ("the latest capability result of each process on the confirmed limits: Cpk below its "
                            "threshold, a reading of this period, not a forecast"),
                "processes": below or "none"}
    rows = where_order(chain)
    if rows:
        added = _added(chain)
        largest = rows[0].get(added) or 0
        words = "McFadden R² added" if added == "mcfadden_r2_added" else "R² added"
        out["largest_additional_contribution"] = {
            "read_on": (f"{words} in the selection of the columns ({chain.selection['ref']}): how much adding the "
                        f"condition improves the fit of the model of `{measure}` with the other chosen conditions in "
                        "it; an association in these data, not a cause"),
            "conditions": [f"`{row['column']}`: {words} {_number(row.get(added))}" for row in rows
                           if (row.get(added) or 0) == largest]}
    return confirmed.conceal(json_safe(out))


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
                         f"({QUARTILE_RULE_SHARE * n:.0f} of {n:g}); counted on these fences, not on the "
                         "specification limits: a value can be both an outlier and outside the limits, and how many "
                         "are both is not counted")
    return lines


def _latest_capabilities(chain) -> dict:
    """The latest capability analysis of the register on the confirmed limits for each process (None: the whole
    measure), in the order they were first met."""
    low, high = chain.confirmed.limits
    latest = {}
    for entry in chain.results:
        source = entry.get("source") or {}
        args = source.get("arguments") or {}
        if (source.get("capability") == "normal_capability" and args.get("value_col") in chain.confirmed.measures()
                and _same_limit(args.get("lsl"), low) and _same_limit(args.get("usl"), high)):
            latest[_process_of(chain, args["value_col"])] = entry
    return latest


def capability_lines(chain) -> list[str]:
    """For each capability analysis on the confirmed limits (the latest of each process), three lines computed here: the
    values outside the limits, with their share in percent; where the mean lies against the middle of the limits, in
    units of the measure and in standard deviations; Cp against the threshold, which says
    whether the spread alone would meet it (the share of the tolerance width is not given: the models read it as an offset
    from the centre, correction R3, 17 December 2026; 10 December 2026: the judge wrote 1.6% for 1599 ppm, «centred» for a mean
    0.79 standard deviations below the middle, and «the spread is enough» with Cp 1.145 below 1.33)."""
    low, high = chain.confirmed.limits
    measure, latest = chain.confirmed.measure, _latest_capabilities(chain)
    lines = []
    for process, entry in latest.items():
        metrics = {**(entry["item"].get("key_metrics") or {}), **((entry.get("source") or {}).get("exact") or {})}
        where = "" if process is None else f", `{chain.confirmed.stream_col}` = {process}"
        n, outside = metrics.get("n"), metrics.get("observed_outside_limits")
        if isinstance(n, (int, float)) and n > 0 and isinstance(outside, (int, float)):
            sides = [f"{metrics.get(key) or 0:g} {words}" for limit, key, words in (
                (low, "observed_below_lsl", "below the lower limit"), (high, "observed_above_usl", "above the upper limit"))
                if limit is not None]  # one confirmed limit: only its side
            lines.append(f"{entry['ref']}: observed values of `{measure}`{where} outside the confirmed limits: "
                         f"{outside:g} of {n:g} ({100 * outside / n:.2f}%): " + ", ".join(sides)
                         + " (counted on the confirmed limits, not on the fences of the quartile rule)")
        mean, sd = metrics.get("mean"), metrics.get("mean_offset_from_center_sd")
        if low is not None and high is not None and high > low and isinstance(mean, (int, float)):
            middle, gap = (low + high) / 2, mean - (low + high) / 2
            side = "below" if gap < 0 else "above" if gap > 0 else "at"
            spread = (f", {abs(sd):.2f} standard deviations" if isinstance(sd, (int, float)) else "")
            shown, centre = apart(mean, middle)
            lines.append(f"{entry['ref']}: mean of `{measure}`{where}: {shown}, {figure(abs(gap))} {side} the middle of "
                         f"the limits {centre}{spread}")
        if (line := _index_line(metrics, low, high, f"`{measure}`{where}")) is not None:
            lines.append(f"{entry['ref']}: {line}")
    return lines


def _same_limit(value, expected) -> bool:
    """A limit of the analysis equal to the confirmed one, an absent limit included: with one confirmed limit the
    capability analysis has the other absent too (check of 15 December 2026: one-sided limits had no line)."""
    return (value is None and expected is None) or _same(value, expected)


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _index_line(metrics: dict, low, high, name: str) -> str | None:
    """Cp and Cpk against the threshold, read as the indices allow (check of 15 December 2026: with Cp and Cpk both
    about 4.07 against 1.33 the line said «the shortfall comes from the location»). Cpk decides whether there is a
    shortfall at all; only then Cp, the capability with the mean at the middle, says how the indices divide it between
    the spread and the position of the mean; when both contribute, it never ranks them, since the two indices give no
    quantity that compares them (16 December 2026: «the shortfall comes from the spread, and also from the location»
    was read as the spread weighing more). It is a reading of the two indices on these data, not a demonstrated cause,
    and says nothing on stability, on future performance or on the values observed outside the limits. Empty without a
    threshold. `name` is the measure as the line names it, with its process."""
    cp, cpk, threshold = metrics.get("cp"), metrics.get("cpk"), metrics.get("cpk_threshold")
    if not _finite(threshold):
        return None
    head = f"Cp and Cpk of {name}"
    if not _finite(cpk):
        return head + ": Cpk not available, so these indices give no reading against the threshold"

    def against(value) -> str:
        shown, limit = apart(value, threshold)
        return f"{shown} {'<' if value < threshold else '>='} {limit} (the threshold)"

    two_sided = low is not None and high is not None
    if not two_sided or not _finite(cp):
        if cpk >= threshold:
            return f"{head}: Cpk {against(cpk)}: the index meets the threshold, no shortfall against it"
        why = "with one limit there is no Cp" if not two_sided else "Cp is not available"
        return (f"{head}: Cpk {against(cpk)}: below the threshold; {why}, so these indices do not tell the location "
                "from the spread")
    cp_part = f"Cp (the capability with the mean at the middle) {against(cp)}, Cpk {against(cpk)}"
    if cpk >= threshold:
        return f"{head}: {cp_part}: both meet it, so these indices show no shortfall to attribute"
    if cp >= threshold:
        return (f"{head}: {cp_part}: with the mean at the middle the spread alone would meet it; Cpk is below it "
                "because the mean is off the middle: on these indices the shortfall comes from the location")
    if math.isclose(cp, cpk, rel_tol=1e-12):  # equal but for floating-point error: the mean is at the middle
        return (f"{head}: {cp_part}: with the mean at the middle the spread alone would still not meet it, and the "
                "mean is at the middle: on these indices the shortfall comes from the spread")
    return (f"{head}: {cp_part}: with the mean at the middle the spread alone would still not meet it, and Cpk is "
            "lower than Cp because the mean is off the middle: on these indices both the spread and the location "
            "contribute to the shortfall; these indices do not say which of the two weighs more")


def _reading_words(row: dict, selection: dict) -> str:
    """The reading the selection tool gave a candidate column, in English for the models, with its meaning, so that
    readings that differ are never taken for one another: holds (an association confirmed in the model), does not hold
    (evidence insufficient at the threshold), no additional evidence (passes alone, contribution beyond the columns of
    its test not demonstrated), not separable (with the columns it cannot be separated from and the reason the tool
    recorded, the VIF limit when it excluded it), not estimable, not tested. Nothing is reclassified: only the fields
    of the tool are read."""
    reading = row.get("reading")
    if reading == "holds":
        return "holds: an association confirmed in the model, with its other columns held fixed"
    if reading == "does_not_hold":
        return ("does not hold: the evidence is insufficient at the threshold of the selection, which is not proof that "
                "it has no effect")
    if reading == "no_additional_evidence":
        return ("no additional evidence demonstrated: it passes alone, but its contribution beyond the columns it was "
                "tested with is not demonstrated (neither the absence of an association nor inseparability)")
    if reading == "not_separable":
        others = ", ".join(f"`{name}`" for name in row.get("not_separable_from") or [])
        words = (f"not separable from {others}: its contribution cannot be isolated from theirs in these data" if others
                 else "not separable: its contribution cannot be isolated in these data (the tool names no column)")
        if row.get("blocked_by_vif"):
            limit = (selection.get("key_metrics") or {}).get("vif_limit")
            words += "; excluded by the VIF limit of the application" + (f" ({_number(limit)})" if _finite(limit) else "")
        if row.get("reason"):
            words += f"; the reason the tool records: {row['reason']}"
        return words
    if reading == "not_estimable":
        return "not estimable: no estimate of it was possible"
    if reading == "not_tested":
        return "not tested: the test was not run"
    return str(reading)


def _evidence_words(row: dict, selection: dict) -> str:
    """The test behind the reading of a candidate column, in English for the models: which test, in which model, its
    p-value and the threshold; the reason when no test was made. A result without these fields gives nothing."""
    if row.get("reading") in ("not_estimable", "not_tested"):
        return _short(str(row.get("reason") or ""), REASON_CHARS)
    if "tested_with" not in row:
        return ""
    test = ("likelihood-ratio test" if selection.get("capability") == LOGISTIC_SELECTION else "partial F test")
    threshold = (selection.get("key_metrics") or {}).get("threshold")
    with_ = ", ".join(f"`{name}`" for name in row.get("tested_with") or [])
    if row.get("p_value_in_model") is not None:
        where = f"{test} in the final model" + (f" with {with_}" if with_ else " with no other column")
        value = row["p_value_in_model"]
    elif row.get("p_value_if_added") is not None:
        where, value = f"{test} of adding it to {with_}", row["p_value_if_added"]
    elif row.get("p_value_alone") is not None:
        where, value = f"{test} of the column alone", row["p_value_alone"]
    else:
        return ""
    alone_values = {"p_alone": row.get("p_value_alone"), "p_same": row.get("p_value_alone_same_rows")} if with_ else {}
    shown, limit = _p_and_threshold({"p": value, **alone_values}, threshold)
    alone = _alone_words(row, shown) if with_ else ""
    return f"{where}: p-value {shown['p']}, threshold {limit}" + (f"; {alone}" if alone else "")


def _share_line(chain, entry: dict) -> list[str]:
    """The share of the value that counts within each group of the other column of a chi-square test on the measure:
    the comparison the step asks for, whichever way round the table was asked (the test itself is symmetric)."""
    shares = (entry.get("source") or {}).get("shares")
    if not shares:
        return []
    head = (f"{entry['ref']}: share of `{shares['measure']}` = {shares['event']} within each group of "
            f"`{shares['group_col']}` (rows with both values; a direct comparison of the groups alone, no other column "
            "held fixed)")
    if shares.get("reason"):
        return [f"{head} cannot be computed: {shares['reason']}"]
    groups = "; ".join(f"`{shares['group_col']}` = {row['group']}: {row['events'] / row['units']:.2%} "
                       f"({row['events']} of {row['units']})" for row in shares["groups"])
    return [f"{head}: {groups}"]


def _artifact_tables(entry: dict, artifacts) -> dict | None:
    """The complete tables of a result (`tables_as_records` of its artifact, which the application keeps for the whole
    assessment); None without the artifacts of the page, or when the artifact is gone or is not that of the result."""
    source = entry.get("source") or {}
    if artifacts is None or not source.get("artifact"):
        return None
    artifact = artifacts.get(source["artifact"])
    if artifact is None or getattr(artifact, "capability_id", None) != source.get("capability"):
        return None
    tables = (getattr(artifact, "payload", None) or {}).get("tables_as_records")
    return tables if isinstance(tables, dict) else None


def _table(entry: dict, artifacts, name: str) -> tuple[list[dict], int]:
    """The rows of the table `name` of a result and how many rows the table has: all of them from the artifact of the
    result; without it, the rows the result shows (its preview), with the size of the whole table the result names."""
    tables = _artifact_tables(entry, artifacts)
    if tables is not None and name in tables:
        rows = [row for row in tables[name] or [] if isinstance(row, dict)]
        return rows, len(rows)
    item = entry["item"]
    rows = _records((item.get("tables") or {}).get(name))
    sizes = [((item.get("whole_table") or {}).get(name) or {}).get("rows_total"),
             *(part.get("rows") for part in item.get("left_out") or [] if part.get("table") == name)]
    return rows, max([len(rows), *(size for size in sizes if isinstance(size, int))])


def _more(total: int, shown: int, what: str) -> str:
    return f"; {total - shown} more {what} are not in this input" if total > shown else ""


def _scope(chain, entry: dict) -> tuple[int, str]:
    """With parallel processes, the scope of a result, read from the columns of its call (never from its sentence),
    with its rank in what the models read: one process (first), each process as its own group of the column of the
    processes, all the processes with that column among the columns analysed, the whole file aggregated (last).
    (0, "") without parallel processes."""
    confirmed = chain.confirmed
    if not confirmed.streams:
        return 0, ""
    source = entry.get("source") or {}
    args = source.get("arguments") or {}
    names = set(source.get("columns") or [])
    for value in args.values():
        names.update([value] if isinstance(value, str) else
                     [part for part in value if isinstance(part, str)] if isinstance(value, (list, tuple)) else [])
    stream = confirmed.stream_col
    own = [value for value, column in confirmed.streams if column in names]
    if own:
        return 0, "one process: " + ", ".join(f"`{stream}` = {value}" for value in own)
    if any(value == stream for value in args.values() if isinstance(value, str)):
        return 1, f"each process as its own group of `{stream}`"
    if stream in names:
        return 2, f"all the processes together, with `{stream}` as one of the columns of the analysis"
    return 3, "the whole file: all the processes together (aggregated), not any single process"


def _head(chain, entry: dict) -> str:
    """The head of a line on a result: its reference, its analysis and, with parallel processes, its scope (a result
    on one process already names it in its analysis)."""
    rank, words = _scope(chain, entry)
    return f"{entry['ref']}: {entry['item']['analysis']}" + (f" [scope: {words}]" if rank else "")


def _finite_p(value, alpha) -> tuple[str, str]:
    """A p-value and the decision against alpha, as the tools take it (p below alpha: significant)."""
    if not _finite(value):
        return "n/a", "decision not available"
    if not _finite(alpha):
        return _number(value), "decision not available"
    return _p_against(value, alpha), "significant" if value < alpha else "not significant"


def _interval(low, high, alpha) -> str:
    if _finite(low) and _finite(high):
        return f"{interval_level(alpha)}interval {figure(low)} to {figure(high)}"
    return "interval not available"


SERIES_TABLES = ("series_steps", "series_spikes", "series_blocks")


def _plotted(cap: str, args: dict) -> tuple[str, bool]:
    """What each point of a chart over time is, and whether its values are shares (whose mean is a mean of the
    shares of the points, not the share over all the rows). The period is the column of X of the call."""
    if cap == "line_chart":
        x = args.get("x_col")
        if args.get("label_col"):
            share = args.get("label_measure") == "share"
            return (f"the {'share' if share else 'number'} of the rows with `{args['label_col']}` = "
                    f"{args.get('counted_label')} for one value of `{x}`"), share
        return f"one value of `{args.get('y_col')}`, in the order of `{x}`", False
    return (f"the value {CHART_WORDS.get(cap, 'the chart')} plots at one position, numbered from 1 in the order of "
            "the chart", cap == "p_chart")


def _series_lines(chain, entry: dict, artifacts) -> list[str]:
    """The behaviour in time of a chart over time, from the tables of its tool and kept apart: the changes of level
    the tool detected (`series_steps`), the isolated points (`series_spikes`) and the means of regular blocks of equal
    width (`series_blocks`), a description that is never a change. Each with its group and its points; the values are
    those plotted. From the complete tables of the artifact; without it, from the tables the result shows."""
    source, item = entry.get("source") or {}, entry["item"]
    cap, args = source.get("capability"), source.get("arguments") or {}
    tables = {name: _table(entry, artifacts, name) for name in (*SERIES_TABLES, "series_groups")}
    if not any(tables[name][0] for name in SERIES_TABLES):
        return []
    plotted, share = _plotted(cap, args)
    by = args.get("group_col") if cap == "line_chart" else None
    metrics, groups = item.get("key_metrics") or {}, tables["series_groups"][0]

    def value(number) -> str:
        return "n/a" if not _finite(number) else f"{number:.2%}" if share else figure(number)

    def at(x) -> str:
        if cap != "line_chart":
            return f"point {figure(x)}" if _finite(x) else str(x)
        return figure(x) if _finite(x) else str(x)

    def group(row) -> str:
        return f"within `{by}` = {row['group']}: " if by and row.get("group") is not None else ""

    def counted(key):  # how many the tool found, also beyond the rows it lists
        found = [row.get(key) for row in groups] if groups else [metrics.get(key)]
        found = [number for number in found if _finite(number)]
        return int(sum(found)) if found else None

    ref = entry["ref"]
    lines = [f"{_head(chain, entry)}: each point is {plotted}; every mean below is a mean of these points"
             + (" (a mean of the shares of the points, not the share over all the rows)" if share else "")]
    (steps, _), n_steps = tables["series_steps"], counted("n_steps")
    if steps:
        parts = [f"{group(row)}from {at(row.get('x_at'))} on (the first point of the new segment): mean "
                 f"{value(row.get('mean_before'))} over the {row.get('n_before')} points before, "
                 f"{value(row.get('mean_after'))} over the {row.get('n_after')} points from there on" for row in steps]
        lines.append(f"{ref}: changes of level the tool detected (a segment with a different mean begins; a "
                     "description, not a control-chart signal): " + "; ".join(parts)
                     + _more(n_steps or 0, len(steps), "changes"))
    elif n_steps == 0:
        lines.append(f"{ref}: changes of level the tool detected: none")
    (spikes, _), n_spikes = tables["series_spikes"], counted("n_spikes")
    if spikes:
        parts = [f"{group(row)}at {at(row.get('x_at'))}, {row.get('direction') or 'apart from'} the values around it"
                 for row in spikes]
        lines.append(f"{ref}: isolated points standing out from the values around them (single points, not changes "
                     "of level): " + "; ".join(parts) + _more(n_spikes or 0, len(spikes), "isolated points"))
    elif n_spikes == 0:
        lines.append(f"{ref}: isolated points standing out from the values around them: none")
    blocks, total = tables["series_blocks"]
    if blocks:
        parts = [f"{group(row)}{at(row.get('x_from'))} to {at(row.get('x_to'))}: {value(row.get('mean'))} "
                 f"({row.get('n')} points)" for row in blocks]
        lines.append(f"{ref}: means in regular blocks of equal width along the chart (fixed intervals the tool cuts to "
                     "describe the series, not detected changes: their edges are not the dates of a change): "
                     + "; ".join(parts) + _more(total, len(blocks), "blocks"))
    return lines


def _residual_words(metrics: dict) -> str:
    bend, fan = metrics.get("residual_bend"), metrics.get("residual_fan")
    words = ["the bend of the residuals was not read" if bend is None else
             "the residuals bend: the straight line misses a curve in the data" if bend else
             "the residuals show no bend"]
    if fan is not None:
        words.append("their spread grows along the fitted values" if fan else "their spread stays about the same")
    return ", ".join(words)


def _simple_regression_lines(chain, entry: dict, artifacts) -> list[str]:
    """A simple regression on three separate counts: the statistical significance of the slope (its row of the table
    of the coefficients against alpha, as the tool decides it), the explanatory capacity (R²), the adequacy of the
    straight line (the residuals and the shape of the cloud, as the tool reads them)."""
    source, item = entry.get("source") or {}, entry["item"]
    cap, args = source.get("capability"), source.get("arguments") or {}
    metrics = item.get("key_metrics") or {}
    x, y = args.get("x_col"), args.get("y_col")
    alpha = _alpha(cap, metrics, args)
    rows, _ = _table(entry, artifacts, "coefficients")
    slope = next((row for row in rows if row.get("term") == x), None)
    if slope is None or not _finite(slope.get("coefficient")):
        test = "statistical significance of the slope: not available in this result"
    else:
        coefficient = slope["coefficient"]
        way = "rises" if coefficient > 0 else "falls" if coefficient < 0 else "stays level"
        p, said = _finite_p(slope.get("p_value"), alpha)
        test = (f"slope {figure(coefficient)} (`{y}` {way} for each unit more of `{x}`; "
                f"{_interval(slope.get('ci_low'), slope.get('ci_high'), alpha)}); statistical significance of the "
                f"slope: p-value {p} against alpha {_number(alpha)}: {said}")
    capacity = (f"explanatory capacity: R² {_number(metrics.get('r_squared'))} (the share of the variability of `{y}` "
                "the straight line explains)")
    adequacy = f"adequacy of the straight line: {_residual_words(metrics)}" + (
        f"; shape of the cloud as the tool reads it: {metrics['xy_reading']}" if metrics.get("xy_reading") else "")
    return [f"{_head(chain, entry)}: {test}; {capacity}; {adequacy}"]


def _direct_words(chain, y: str, column: str, reference, group, artifacts) -> tuple[list[str], tuple | None]:
    """The direct comparisons of the same two groups in the register (the groups alone, no other column held fixed):
    their reference, with the Tukey difference of the pair (signed) or the share of each group when the result gives
    it. Also, from the Tukey row, the difference of the group minus the reference, its adjusted p-value and the
    decision of the tool (None where the register has no such row): two values already read, for `_model_lines`."""
    pair = {str(reference), str(group)}
    out, signed = [], None
    for other in chain.results:
        source = other.get("source") or {}
        cap, args = source.get("capability"), source.get("arguments") or {}
        if "refused_by_the_tool" in other["item"]:
            continue
        if cap in COMPARISON_TOOLS:
            response, by = COMPARISON_TOOLS[cap]
            if args.get(response) != y or args.get(by) != column:
                continue
            if cap != "one_way_anova" and {str(args.get("group_a")), str(args.get("group_b"))} != pair:
                continue
            words = f"{other['ref']}"
            if cap == "one_way_anova":
                rows, _ = _table(other, artifacts, "tukey_table")
                row = next((row for row in rows if {str(row.get("group1")), str(row.get("group2"))} == pair), None)
                if row is not None and _finite(row.get("meandiff")):
                    words += (f" (Tukey pair: `{column}` = {row.get('group2')} minus `{column}` = {row.get('group1')}: "
                              f"{row['meandiff']:+g})")
                    if signed is None:
                        signed = (row["meandiff"] if str(row.get("group2")) == str(group) else -row["meandiff"],
                                  row.get("p-adj"), row.get("reject"))
            out.append(words)
        elif cap == CHI_SQUARE and {args.get("row_col"), args.get("col_col")} == {y, column}:
            shares = source.get("shares") or {}
            found = {str(row["group"]): row for row in shares.get("groups") or [] if row.get("units")}
            words = f"{other['ref']}"
            if all(name in found for name in (str(group), str(reference))):
                words += " (" + ", ".join(
                    f"`{column}` = {name}: {found[name]['events'] / found[name]['units']:.2%} with `{y}` = "
                    f"{shares.get('event')}" for name in (str(group), str(reference))) + ")"
            out.append(words)
    return out, signed


def _model_lines(chain, entry: dict, artifacts, odds_values: bool = True) -> list[str]:
    """The final model of a multiple regression (of the required selection, or fitted on its own): for each term its
    coefficient (for the logistic selection its odds ratio), its direction, its interval and the test of the term
    against alpha; each group against the reference group of the encoding the fit used (table `encoding`), never one
    guessed. Each is a comparison holding the other columns of the model fixed; next to a group, the direct
    comparisons of the same groups in the register, so that a change of size or direction between the two can be seen;
    when the direction is opposite (a coefficient, not an odds ratio), the line of the group says so with the
    significance of each, from the two values already given. One line for each term, its number written with its sign
    (correction C6, 16 December 2026: in a single paragraph a term was given the sign of another). From the complete tables of the artifact; without it, from the tables the result shows or the selection kept.
    With `odds_values` False (only the synthesis reads it so; correction R4, 17 December 2026) the odds ratio of a
    logistic term and its interval are left out: each term keeps its direction and the test of the term, and the
    application's own paragraph after the synthesis gives the values."""
    source, item = entry.get("source") or {}, entry["item"]
    cap, args = source.get("capability"), source.get("arguments") or {}
    kept = source.get("selection") or {}
    metrics = {**(item.get("key_metrics") or {}), **(kept.get("key_metrics") or {})}
    logistic = cap == LOGISTIC_SELECTION
    coefficients, total = _table(entry, artifacts, "coefficients")
    if not coefficients:
        coefficients = [row for row in kept.get("coefficients") or [] if isinstance(row, dict)]
        total = max(total, len(coefficients))
    encoding = _table(entry, artifacts, "encoding")[0] or [row for row in kept.get("encoding") or []
                                                            if isinstance(row, dict)]
    if not coefficients:
        return []
    y, event = args.get("y_col"), args.get("success_value")
    columns = metrics.get("selected_columns") if cap in SELECTION_TOOLS else (metrics.get("x_cols")
                                                                              or args.get("x_cols"))
    alpha = _alpha(cap, metrics, args)
    terms = {row.get("term"): row for row in coefficients}
    groups = {row.get("variable"): row for row in encoding}
    outcome = f"the odds of `{y}` = {event}" if logistic else f"`{y}`"

    def numbers(row, higher: str, lower: str) -> str:
        value = row.get("odds_ratio" if logistic else "coefficient")
        if not _finite(value):
            return "not available"
        middle = 1 if logistic else 0
        way = higher if value > middle else lower if value < middle else "no difference"
        p, said = _finite_p(row.get("p_value"), alpha)
        if logistic and not odds_values:
            return f"{way}; p-value {p}, {said}"
        return (f"{figure(value) if logistic else format(value, '+g')} ({way}; {_interval(row.get('ci_low'), row.get('ci_high'), alpha)}; p-value {p}, "
                f"{said})")

    used, parts = {"const"}, []
    for column in columns or []:
        if column in groups:
            reference = groups[column].get("reference_level")
            for term in groups[column].get("encoded_columns") or []:
                if (row := terms.get(term)) is None:
                    continue
                used.add(term)
                group = term[len(column) + 1:] if term.startswith(f"{column}_") else term
                direct, signed = _direct_words(chain, y, column, reference, group, artifacts)
                parts.append(f"`{column}` = {group} against the reference `{column}` = {reference}: "
                             + numbers(row, f"{outcome} higher than with the reference",
                                       f"{outcome} lower than with the reference")
                             + (f"; compared directly, the groups alone: {', '.join(direct)}" if direct else "")
                             + _reversal(row, signed, logistic, alpha))
        elif (row := terms.get(column)) is not None:
            used.add(column)
            parts.append(f"`{column}`, for each unit more: " + numbers(row, f"{outcome} higher with each unit more",
                                                                        f"{outcome} lower with each unit more"))
    parts += [f"term `{term}`: " + numbers(row, "positive", "negative") for term, row in terms.items()
              if term not in used]
    if not parts:
        return []
    ref, value = entry["ref"], "odds ratio" if logistic else "coefficient"
    test = "Wald z test" if logistic else "t test"
    held = (f"each {value} {'multiplies ' + outcome if logistic else 'is the difference of ' + outcome}, holding the "
            "other columns of the model fixed")
    if logistic and not odds_values:
        held = (f"each term says whether {outcome} are higher or lower, holding the other columns of the model fixed; the "
                "odds ratios are given by the application after the synthesis")
    entry_note = "; the entry of each column was decided by its own test, in its reading" if cap in SELECTION_TOOLS else ""
    more = _more(total, len(coefficients), "terms")
    return ([f"{_head(chain, entry)}: final model of {outcome}, on {metrics.get('n', 'n/a')} rows: {held} ({test} of "
             f"each term against alpha {_number(alpha)}{entry_note}); one line follows for each term"]
            + [f"{ref}: term: {part}" for part in parts]
            + ([f"{ref}: final model of {outcome}: {more[2:]}"] if more else []))


def _reversal(row: dict, signed: tuple | None, logistic: bool, alpha) -> str:
    """One sentence when a group differs from its reference in opposite directions: directly (the groups alone, the
    Tukey pair of the register) and in the model (the other columns held fixed), each with its significance as already
    read: the p-value of the pair with the decision of the tool (the term's own test is already on its line). Nothing is
    computed: two values put side by side; none for an odds ratio (no signed difference of the groups to compare)."""
    value = row.get("coefficient")
    if logistic or signed is None or not (_finite(value) and _finite(signed[0])) or value * signed[0] >= 0:
        return ""
    direct_p = f"p-value {_number(signed[1])}, " if _finite(signed[1]) else ""
    decided = {True: "significant", False: "not significant"}.get(signed[2], "decision not available")
    return (f"; opposite direction: directly, the group minus the reference, {signed[0]:+g} ({direct_p}{decided}); "
            f"in the model {value:+g}")


def _pair_line(entry: dict, artifacts=None) -> list[str]:
    """Every pair of groups of a one-way ANOVA the judge is given, as a difference written in the order of the
    subtraction, with its sign and interval: the direction is never left to be guessed from the overall test. All the
    pairs from the artifact of the result when the page gives it. A direct comparison of the groups alone."""
    args, item = (entry.get("source") or {}).get("arguments") or {}, entry["item"]
    y, column = args.get("response_col"), args.get("group_col")
    rows, total = _table(entry, artifacts, "tukey_table")
    alpha = (item.get("key_metrics") or {}).get("alpha")
    level = interval_level(alpha)
    pairs = []
    for row in rows:
        difference, low, high = row.get("meandiff"), row.get("lower"), row.get("upper")
        if not isinstance(difference, (int, float)):
            continue
        interval = (f"{level}interval {figure(low)} to {figure(high)}"
                    if isinstance(low, (int, float)) and isinstance(high, (int, float)) else "interval not available")
        said = {True: "significant", False: "not significant"}.get(row.get("reject"), "decision not available")
        pairs.append(f"`{column}` = {row.get('group2')} minus `{column}` = {row.get('group1')}: {figure(difference)} "
                     f"({interval}, {said})")
    if not pairs:
        return []
    more = f"; {total - len(rows)} more pairs are not listed here" if total > len(rows) else ""
    return [f"{entry['ref']}: differences of the mean of `{y}` between pairs of groups (Tukey), a direct comparison of "
            "the groups alone, no other column held fixed: " + "; ".join(pairs) + more]


def _two_way_line(head: str, item: dict, metrics: dict) -> str:
    """A two-way ANOVA: the decision on each term as the tool gives it; the interaction term (the tool's term joining the
    two factors) with what its decision means. The shape of the lines of the interaction chart (a description of the
    observed means, not a test) only with a significant interaction, where it describes how the difference changes:
    with a non-significant one the models turned it into «similar effects» (correction C5, 16 December 2026)."""
    words = {True: "significant", False: "not significant", None: "decision not available"}
    meaning = {True: " (the effect of one factor depends on the other)",
               False: " (these data do not allow one to establish whether the effect of one factor changes between the "
                      "groups of the other)",
               None: ""}
    terms, interaction = [], None
    for row in _records((item.get("tables") or {}).get("decisions")):
        decided = decision_for_verdict("two_way_anova", row.get("decision"))
        joint = ":" in str(row.get("term") or "")
        interaction = decided if joint else interaction
        terms.append(f"{'interaction ' if joint else ''}{row.get('label') or row.get('term')}: {words[decided]}"
                     + (meaning[decided] if joint else ""))
    shape = (f"; lines of the interaction chart {metrics['lines_reading']} (a description of the observed means of the "
             "cells, not a test)" if metrics.get("lines_reading") and interaction is True else "")
    return f"{head}: " + "; ".join(terms) + shape


def verdict_lines(chain, artifacts=None, odds_values: bool = True) -> list[str]:
    """The verdicts of the register in one line each, written by Python, for the check of the synthesis (decision 6):
    the reliability of the measure, the comparisons with the limits, each chart with or without signals, the reading of
    each condition in the selection, and what each comparison between groups, reading together and relation found.
    With the artifacts of the page (`page["agent_artifacts"]`) also from the complete tables of the results: the
    behaviour in time of the charts over time, the slope of each simple regression, every term of the final model of a
    multiple regression; without them, from the tables the results show. With parallel processes each line on a
    result that is not of one process says its scope. `odds_values` False: the lines of a logistic model without the odds
    ratios and their intervals (`_model_lines`; only the synthesis)."""
    measure, lines = chain.confirmed.measure, [reliability_text(chain)]
    whole = ", the whole file (all the processes together)" if chain.confirmed.streams else ""
    for item in limit_comparisons(chain):
        where = whole if item["process"] is None else f", `{chain.confirmed.stream_col}` = {item['process']}"
        word = {"lower": "the lower limit", "upper": "the upper limit", "target": "the target"}[item["side"]]
        value, limit = apart(item["value"], item["limit"])
        lines.append(f"{item['ref']}: {item['what']} of `{measure}`{where}: {value} {item['sign']} {limit} ({word})")
    lines += outlier_lines(chain) + capability_lines(chain)
    for entry in chain.results:
        source, item = entry.get("source") or {}, entry["item"]
        cap, metrics = source.get("capability"), item.get("key_metrics") or {}
        if "refused_by_the_tool" in item:  # a refusal has no numbers to read
            continue
        head = _head(chain, entry)
        if cap in TIME_CHARTS:
            if isinstance(metrics.get("violations_total"), (int, float)):
                count = metrics["violations_total"]
                points = next((metrics[key] for key in ("n", "n_subgroups", "n_samples", "n_units")
                               if _finite(metrics.get(key))), None)  # what each chart plots: values, subgroups, samples
                over = f" over the {points:g} points of the chart" if points is not None else " over the chart"
                lines.append(f"{head}: " + (f"no signal by the rules the chart applies{over}, in the period it covers "
                                            "(what these rules detect in this period, not a proof that the process is "
                                            "stable or in control)" if not count else
                                            f"{count:g} {'signal' if count == 1 else 'signals'} by the rules the chart "
                                            f"applies{over}"))
            lines += _series_lines(chain, entry, artifacts)
        elif cap == "line_chart":
            lines += _series_lines(chain, entry, artifacts)
        elif cap == "simple_linear_regression":
            lines += _simple_regression_lines(chain, entry, artifacts)
        elif cap == "multiple_linear_regression":
            lines += _model_lines(chain, entry, artifacts, odds_values)
        elif cap == "scatter_chart":
            groups = [f"within {row.get('group')}: {row.get('shape') or 'shape not stated'}, r {_number(row.get('r'))}"
                      for row in _records((item.get("tables") or {}).get("group_fit"))]
            lines.append(f"{head}: all together {metrics.get('reading') or 'shape not stated'}"
                         + (f"; {'; '.join(groups)}" if groups else ""))
        elif cap == "two_way_anova":
            lines.append(_two_way_line(head, item, metrics))
        elif cap == CHI_SQUARE and ("p_value" in metrics or "decision" in metrics):
            word = {True: "significant association", False: "insufficient evidence of an association",
                    None: "decision not available"}[decision_for_verdict(cap, metrics.get("decision"))]
            p = f", p-value {_p_against(metrics['p_value'], _alpha(cap, metrics, source.get('arguments')))}" if "p_value" in metrics else ""
            expected, share = metrics.get("min_expected"), metrics.get("share_cells_expected_below_5")
            sparse = ("; the chi-square approximation may be unreliable: some expected counts are too small"
                      if expected is not None and share is not None and chi_square_sparse(expected, share) else "")
            lines.append(f"{head}: {word} (chi-square test of independence{p}{sparse})")
            lines += _share_line(chain, entry)
        elif cap in (*COMPARISON_TOOLS, *PAIRED_TOOLS) and "p_value" in metrics:
            word = {True: "significant difference", False: "no significant difference",
                    None: "decision not available"}[decision_for_verdict(cap, metrics.get("decision"))]
            lines.append(f"{head}: {word} (p-value {_p_against(metrics.get('p_value'), _alpha(cap, metrics, source.get('arguments')))})")
            if cap == "one_way_anova":
                lines += _pair_line(entry, artifacts)
    selection = chain.selection or {}
    if selection.get("status") == "done":
        chosen = next((entry for entry in chain.results if entry["ref"] == selection["ref"]), None)
        lines += _model_lines(chain, chosen, artifacts, odds_values) if chosen is not None else []
        for row in selection.get("candidates") or []:
            detail = _evidence_words(row, selection)
            lines.append(f"{selection['ref']}: `{row.get('column')}` in the selection of the columns: "
                         f"{_reading_words(row, selection)}" + (f" ({detail})" if detail else ""))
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


def program_lines(chain, refs, artifacts=None, odds_values: bool = True) -> list[str]:
    """The lines written by the program (`verdict_lines`) of the results `refs`, in the order of the register; with the
    artifacts of the page, also those read from the complete tables of the results."""
    wanted = {ref for ref in refs}
    return [line for line in verdict_lines(chain, artifacts, odds_values) if line.split(":", 1)[0] in wanted]


def _status(state: str) -> str:
    """The status of a step as the application recorded it: the head of its state, without the judge's reading;
    the state the application wrote (a step it closed, failed or never reached) without the history of its questions
    and the judge's last reading (correction C2, 16 December 2026: what was not obtained and why is in
    where_the_work_stopped, from the refusals of the register), keeping whether no exchange of the phase was left."""
    head = state.split(":", 1)[0].strip()
    if head.startswith(("established on", "partial on", "answered on")) and INTERPRETATION_MISSING not in state:
        return head
    if asked := re.search(r"(?:^|: |; )asked for it: ", state):
        state = (state[:asked.start()].rstrip(" ;:")
                 + ("; no exchange of the phase was left" if "; no exchange of the phase was left" in state else ""))
    return _short(state, 700)


def _closing_of(chain, phase: str, index: int, state) -> dict:
    """The copy a step kept when it closed (`Chain.keep_closing`); for a step closed without one (closed by the
    application at the start, or a chain saved before block 3), the same copy made now from the register."""
    if key := chain.closing.get(step_key(phase, index)):
        return key
    if state is None or phase not in CRITERIA:
        return {}
    boxes = step_boxes(chain, phase, index)
    return json_safe({"requirements": [requirement_record(box) for box in boxes],
                      "results": result_roles(chain, phase, index, boxes)})


def _step_refusals(chain, phase: str, step: str) -> list[str]:
    """The analyses of the requests of a step that did not run, one short line each with its request: refused (an
    error of the request or a limit of the data) or blocked by another. Never evidence (block 3, §3.1)."""
    items = [item for item in chain.refusals if item.get("phase") == phase and item.get("step") == step]
    return list(dict.fromkeys(f"{item.get('request', '')}: {line}".lstrip(": ")
                              for item, line in zip(items, refusal_lines(items))))


SIGNALS_KEPT = 5  # the signals of a control chart the synthesis reads one by one (correction C7, decision D3)
# where an item of the list of the signals begins, after "; ": an optional name of the chart, then its point or stretch
SIGNAL_ITEM = re.compile(r"; (?=[^;`=]*?points? \d+(?:, | to \d+, from ))")


def _fewer_signals(text, keep: int = SIGNALS_KEPT):
    """The reading of a control chart with its list of signals cut to the `keep` earliest (correction C7, 16 December
    2026; decision D3): the list the tool wrote (`spc_tools.SIGNALS`, one item per point or stretch of consecutive
    points with the same rule) gives its earliest items by their first point, then how many items the list has and the
    points with a signal over the whole list, by chart and rule, counted on its items. Everything else of the reading
    stays as the tool wrote it. A text without that list, or with no more than `keep` items, is given unchanged."""
    from src.agent.tools.spc_tools import SIGNALS_HEAD, signals_length

    length = signals_length(text)
    start = text.find(SIGNALS_HEAD) if length else -1
    head = SIGNALS_HEAD + ": "
    sentence = text[start:start + length] if start >= 0 else ""
    if not sentence.startswith(head) or not sentence.endswith("."):
        return text
    items = SIGNAL_ITEM.split(sentence[len(head):-1])
    if len(items) <= keep:
        return text
    counted: dict[str, int] = {}
    for item in items:
        place = re.search(r"points? (\d+)(?: to (\d+))?", item)
        rule = re.search(r"\(([^()]*)\)$", item)
        if place is None or rule is None:
            return text  # not the list the tool writes: left as it is
        first, last = int(place.group(1)), int(place.group(2) or place.group(1))
        chart = item[:place.start()].split(",")[0].strip()  # the name of the chart, empty for a chart alone
        key = f"{chart}, {rule.group(1)}" if chart else rule.group(1)
        counted[key] = counted.get(key, 0) + last - first + 1
    order = sorted(range(len(items)), key=lambda i: int(re.search(r"points? (\d+)", items[i]).group(1)))
    shown = "; ".join(items[i] for i in order[:keep])
    short = (f"{head}{shown}; these are the {keep} earliest of the {len(items)} items of the tool's list (an item is "
             f"one point or a stretch of consecutive points with the same rule), the others are not shown here. "
             f"Points with a signal over the whole list, by chart and rule: "
             + "; ".join(f"{key}: {number}" for key, number in counted.items()) + ".")
    return text[:start] + short + text[start + length:]


def _synthesis_reading(entry: dict):
    """The reading of the tool as the synthesis reads it in work (correction C7, 16 December 2026): none for a selection
    of the columns, which its lines written by the program and the paragraph added by the application already give;
    for a control chart, its signals cut to the earliest (`_fewer_signals`); any other reading whole. Only the synthesis
    reads this: the judge of the steps reads the results whole."""
    if (entry.get("source") or {}).get("capability") in SELECTION_TOOLS:
        return None
    found = entry["item"].get("found")
    return _fewer_signals(found) if isinstance(found, str) else found


def _told_apart(chain, requirement: dict) -> dict:
    """A requirement of the closing as the synthesis reads it: one satisfied only by a description of the combinations
    of the groups says so in its `what` (`together_described`, with the refusal of the test if the register has it) and
    its note, now said there, is not repeated."""
    text = together_described(chain, requirement)
    return {key: value for key, value in {**requirement, "what": text}.items() if key != "note"} if text else requirement


def work_summary(chain, artifacts=None, odds_values: bool = True) -> list[dict]:
    """The work step by step for the synthesis (user decision of 9 December 2026; plan A, B, D, G, block 3, §3.1): for
    each step of Measure and of Analyze before the synthesis, from the copy it kept when it closed, its status and
    code, whether a text for the person was accepted, its requirements (scope, level of evidence, references) and only
    the results that bear on them, also of earlier steps: each with the reading of its tool and the lines written by
    the program, once for the whole work (a result met again names the step where its reading is; a selection of the
    columns without the reading, a control chart with its signals cut to the earliest: `_synthesis_reading`), and what it gives
    to which requirement. The results only consulted are named apart, without their reading; the analyses refused or
    blocked are listed apart from the results, never as evidence; a result run again or given again says so. Then the
    text the model wrote for the person at that step, marked as such. With the artifacts of the page the lines written
    by the program read also the complete tables of the results (`verdict_lines`). With parallel processes each result
    says its scope, the results of the single processes first and those on the whole file last (`_scope`). With
    `odds_values` False the lines of a logistic model give no odds ratio (correction R4; the synthesis reads them so)."""
    records = list(chain.step_records)
    if chain.phase == "Analyze":
        records += [{"phase": "Analyze", "index": i, "step": CRITERIA["Analyze"][i],
                     "code": chain.code_of(i) if chain.states[i] is not None else NOT_REACHED,
                     "state": chain.states[i] or "not reached", "text": chain.for_person.get(i, ""),
                     "open": chain.states[i] is None}
                    for i in range(len(CRITERIA["Analyze"])) if i != SYNTHESIS_CRITERION]
    by_ref = {entry["ref"]: entry for entry in chain.results}
    out, given = [], {}
    for record in records:
        if record["phase"] == "Analyze" and record["index"] == SYNTHESIS_CRITERION:
            continue
        phase, index = record["phase"], record["index"]
        here, name = [phase, index], f"{phase} {record['step']}"
        closing = _closing_of(chain, phase, index, None if record.get("open") else record["state"])
        roles = closing.get("results") or {}
        if not roles and closing.get("refs"):  # a copy kept before block 3: its references only
            roles = {ref: {"role": OF_THE_STEP} for ref in closing["refs"]}
        entries = sorted((by_ref[ref] for ref in roles if ref in by_ref), key=lambda entry: _scope(chain, entry)[0])
        lines = program_lines(chain, [entry["ref"] for entry in entries], artifacts, odds_values)
        results, consulted, refused = [], [], []
        for entry in entries:
            ref, role = entry["ref"], roles[entry["ref"]]
            analysis = entry["item"].get("analysis")
            earlier = ({} if here == (entry.get("steps") or [here])[0] else
                       {"obtained_in_an_earlier_step": " ".join(str(part) for part in (entry.get("steps") or [[]])[0])
                        or True})
            if role["role"] == REFUSED_RESULT:
                refused.append(f"{ref}: {analysis}: refused by the tool: {entry['item']['refused_by_the_tool']}")
                continue
            if role["role"] == CONSULTED:
                consulted.append(f"{ref}: {analysis}")
                continue
            item = {"ref": ref, "analysis": analysis}
            if chain.confirmed.streams:
                item["scope"] = _scope(chain, entry)[1]
            if ref in given:
                item["reading_given_in"] = given[ref]
            else:
                given[ref] = name
                reading = _synthesis_reading(entry)  # correction C7: a selection without it, a chart's signals cut
                item.update({**({"reading_of_the_tool": reading} if reading is not None else {}),
                             "lines_written_by_the_program": [line for line in lines
                                                              if line.split(":", 1)[0] == ref]})
            if role.get("supports"):
                item["evidence_for"] = role["supports"]
            if role.get("describes"):
                item["only_describes"] = role["describes"]
            times = role.get("times", 1)
            again = [f"run {times} times with the same outcome" if times > 1 else "",
                     f"asked again {role['reused']} times, given from the register" if role.get("reused") else ""]
            if any(again):
                item["repeated"] = "; ".join(part for part in again if part)
            item.update(earlier)
            results.append(item)
        item = {"phase": phase, "step": record["step"], "status": _status(record["state"]),
                "code": record.get("code") or chain.code_of(index, phase),
                "text_available": bool(record["text"]), "results": results}
        if closing.get("requirements"):
            item["requirements"] = [_told_apart(chain, requirement) for requirement in closing["requirements"]]
        if consulted:
            item["only_consulted"] = consulted
        if refused := [*refused, *_step_refusals(chain, phase, record["step"])]:
            item["analyses_not_run"] = refused
        if record["text"]:
            item["text_written_by_the_model"] = record["text"]
        out.append(chain.confirmed.conceal(item))
    return out


NEXT_PHASE_NOTE = ("Completing the steps of Measure and Analyze shows what these data say; it is not evidence that any "
                   "change works. In Improve a change is a trial that tests a supposition, and reaching the target alone "
                   "would not show which change made the difference.")
UNPROVEN_NOTE = ("What is listed in not_established is not demonstrated: no conclusion and no recommended action may "
                 "rest on it as if it were. Each line says why it is not established, from what the analyses that "
                 "answer it met: not obtainable from these data, or stopped by a limit of the data (these data cannot "
                 "give the analyses refused for that reason: a limit of these data, never something to complete or "
                 "resolve with them; only other data could give it); refused for an error of the request (another "
                 "request, written validly, could still obtain it from these data); or not obtained (no analysis that "
                 "answers it ran before the requests of its step ended).")
# why a requirement is not established, from the refusals of the register (§2.4): what the synthesis reads
WHY_NOT = {"refused": "not obtainable from these data: every analysis that answers it was refused for a limit of the "
                      "data",
           "limit": "stopped by a limit of the data: {limits}; no other analysis that answers it was obtained",
           "request": "refused for an error of the request, or not run because another analysis of the same request "
                      "was refused: another request, written validly, could still obtain it from these data",
           "none": "not obtained: no analysis that answers it ran before the requests of its step ended"}
NEXT_AFTER_OPEN = ("Improve, once what still matters for the person's question is obtained among what these data can "
                   "still give: a step not reached, or a requirement not established for an error of the request or "
                   "because it was not obtained; never a requirement that a limit of the data stopped, which these "
                   "data cannot give")


def _why_not(chain, item: dict) -> dict:
    """For each requirement not established of a step of work, by its key, why (`WHY_NOT`): from the boxes of the step
    computed again now on the whole register of refusals (`_tried`). Empty without a chain or for a step that is not
    one of Measure and Analyze; a requirement without a key or a box gets no reason."""
    if chain is None or item.get("step") not in CRITERIA.get(item.get("phase"), ()):
        return {}
    out = {}
    for box in step_boxes(chain, item["phase"], CRITERIA[item["phase"]].index(item["step"])):
        if not box.get("key") or box["status"] == TRUE:
            continue
        tried = box.get("tried") or {}
        if box["status"] == REFUSED_BOX:
            out[box["key"]] = WHY_NOT["refused"]
        elif tried.get("data_limit"):
            out[box["key"]] = WHY_NOT["limit"].format(limits=" | ".join(tried["data_limit"]))
        elif tried.get("request_error") or tried.get("blocked"):
            out[box["key"]] = WHY_NOT["request"]
        else:
            out[box["key"]] = WHY_NOT["none"]
    return {key: chain.confirmed.conceal(text) for key, text in out.items()}  # the keys as the records keep them


def where_stopped(chain, work: list[dict]) -> dict:
    """Where the work stopped, from the code of each step (plan A, B, D, G, block 2, §2.6; block 3, §3.1), kept apart:
    the steps not completed (incomplete, failed, not reached, stopped, an error), the steps closed by a documented
    limit of the data, the steps completed in part with what stays unknown, the steps Define excluded (never work left
    undone); every requirement not established (missing, only described, refused), each with why from the refusals of
    the register (`_why_not`: a limit of the data, an error of the request, or not obtained), and the next phase of
    DMAIC with what completing the steps does not show. The next phase never asks to complete every step left open:
    only what these data can still give and what matters for the question (intervento 4, 16 December 2026)."""
    done = (ESTABLISHED, PARTIAL, SYNTHESIS_STATE, NOT_APPLICABLE, LIMIT)  # stopped, not reached, error: not done
    head = lambda item: f"{item['phase']} {item['step']}"  # noqa: E731
    open_steps = [f"{head(item)}: {item['status']}" for item in work if item.get("code") not in done]
    limits = [f"{head(item)}: {item['status']}" for item in work if item.get("code") == LIMIT]
    excluded = [f"{head(item)}: {item['status']}" for item in work if item.get("code") == NOT_APPLICABLE]
    partial = [{"step": head(item), "unknown": [requirement["what"] for requirement in item.get("requirements") or []
                                                if requirement["status"] != TRUE]}
               for item in work if item.get("code") == PARTIAL]
    unproven = []
    for item in work:
        lacking = [requirement for requirement in item.get("requirements") or [] if requirement["status"] != TRUE]
        if item.get("code") == NOT_APPLICABLE or not lacking:
            continue
        why = _why_not(chain, item)
        unproven += [f"{head(item)}: {requirement['what']} ({requirement.get('evidence_level') or requirement['status']})"
                     + (f"; why it is not established: {why[requirement.get('key')]}"
                        if requirement.get("key") in why else "") for requirement in lacking]
    out = {"steps_not_completed": open_steps,
           **({"steps_closed_by_a_limit_of_the_data": limits} if limits else {}),
           **({"steps_completed_in_part": partial} if partial else {}),
           **({"steps_excluded_by_define": excluded} if excluded else {}),
           **({"not_established": unproven, "about_not_established": UNPROVEN_NOTE} if unproven else {}),
           "next_phase_of_dmaic": "Improve" if not open_steps else NEXT_AFTER_OPEN,
           "what_completing_the_steps_does_not_show": NEXT_PHASE_NOTE}
    return out


FACTS_ONLY = "the counts of the application and the documented limits only (no result was given as evidence)"


def _ref_order(ref: str):
    return int(ref[1:]) if ref[1:].isdigit() else 0


def synthesis_evidence(chain) -> set[str]:
    """The references the synthesis is given as evidence in work: the results that bear on a requirement of a step,
    never one only consulted or a refusal (block 3, §3.1)."""
    return {result["ref"] for item in work_summary(chain) for result in item["results"]}


def synthesis_refs_problem(chain, refs, kinds: bool = False):
    """Why the references of a synthesis cannot be accepted (block 3, §3.1), checked before its text: a reference not
    in the register, a refusal of a tool cited as a result, or a result the synthesis was not given as evidence (only
    consulted, or bearing on no requirement of the work). Empty when every reference is a result given to it. With
    `kinds`, also the kind of the first reason (unknown, refusal, not_given), for the text of the person (D1)."""
    known = {entry["ref"]: entry for entry in chain.results}
    given = synthesis_evidence(chain)
    unknown = [ref for ref in refs if ref not in known]
    refusals = [ref for ref in refs if ref in known and "refused_by_the_tool" in known[ref]["item"]]
    foreign = [ref for ref in refs if ref in known and ref not in refusals and ref not in given]
    why = []
    if unknown:
        why.append(f"the references {', '.join(unknown)} are not in the register")
    if refusals:
        why.append(f"{', '.join(refusals)} {'is a refusal' if len(refusals) == 1 else 'are refusals'} of the tool, "
                   "not a result: say the refusal in the text if it matters, never cite it as a result the answer "
                   "rests on")
    if foreign:
        why.append(f"{', '.join(foreign)} {'was' if len(foreign) == 1 else 'were'} not given to you as evidence in "
                   "work (only consulted, or bearing on no requirement): cite only the results given there")
    if not kinds:
        return "; ".join(why)
    kind = "unknown" if unknown else "refusal" if refusals else "not_given" if foreign else ""
    return "; ".join(why), kind


def target_text(chain) -> str:
    """The comparison with the confirmed target when the register has no test of it (block 3, §3.1): the counts or
    the descriptions are not that test. English: the page translates it. Empty without a target or with its test."""
    from src.agent.dmaic_auto import texts as T

    reference = chain.confirmed.reference
    if reference is None or any(item["side"] == "target" for item in limit_comparisons(chain)):
        return ""
    return T.LIMITS["target_missing"].format(col=chain.confirmed.measure, limit=figure(reference))


def delivery_additions(chain, odds_values: bool = True) -> list[dict]:
    """The paragraphs the application adds after the texts of the steps, in their order and with the same conditions
    as the delivery (`session.step`): the counts of Python, the period used by default, the comparisons with the
    limits or the target (or that the test of the target is missing), the reliability of the measure, the selection
    of the columns and where to look first once Analyze has begun, the person's hypothesis. The synthesis reads
    exactly these (block 3, §3.1), so that it neither repeats them nor counts on one that will not be there. With
    `odds_values` False the selection paragraph of the odds ratios is one line saying where they are (correction R4);
    what the person receives is never given so."""
    begun = chain.phase == "Analyze" and chain.moves > 0
    parts = [("counts computed by Python", facts_text(chain)), ("period used by default", period_text(chain)),
             ("comparison with the limits or the target", limits_text(chain)),
             ("test of the target", target_text(chain)), ("reliability of the measure", reliability_text(chain)),
             ("selection of the columns", selection_text(chain, odds_values) if begun else ""),
             ("where to look first", where_text(chain) if begun else ""),
             ("the person's hypothesis", hypothesis_text(chain))]
    return [{"what": what, "text": text} for what, text in parts if text]


def _measure_results(chain, page, work):
    if chain.phase == "Measure":
        baseline.collect(chain.measure_results, work, page["agent_artifacts"], page["agent_evidence"],
                         chain.confirmed.revision)


def _forced_turn(page, message, calls, model, ports, confirmed, tools, gate=None):
    """The calls of the required step through the same gates as a button of the chat (`run_conversation` with
    `forced`): no decision of the model, every validation as usual, the model writes the explanation."""
    from src.agent.conversation import _publish, _session, run_conversation

    work = run_conversation(message, page.get("data"), model, session=_session(page), evidence=page["agent_evidence"],
                            tables=page["agent_tables"], artifacts=page["agent_artifacts"],
                            dataset_name=page.get("file_name") or "dataset", ports=ports,
                            report_items=page.get("report_items"), forced=calls, confirmed_define=confirmed,
                            tools=tools, gate=gate)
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


def _reason(message) -> str:
    return _short(" ".join(str(message or "").replace("**", "").split()), REASON_CHARS)


def _refused_calls(work: dict, confirmed: ConfirmedDefine | None = None) -> list[dict]:
    """One item for each analysis of a turn that did not run (plan A, B, D, G, block 2, §2.4), from the register of the
    run, never from what the chat wrote: the analysis refused, with its step, arguments, reason, code and field, and
    whether the refusal is a limit of the data (an issue code of the gates that says the data cannot give it) or an
    error of the request that another request can avoid; each other analysis of the same request that did not run
    because the application stops the whole batch, blocked by the analyses refused (`blocked_by`, never a statistical
    refusal); an issue that names no analysis kept once for the request, never given to each analysis. The calls that
    made no valid plan are one refusal of the request."""
    invalid = work.get("invalid_plan")
    if invalid:
        # each call not valid on its own is refused with its reason, the others are blocked by them; when every call
        # is valid on its own, the request as a whole is refused with its reason (R1, R8 of the review of block 2)
        rejected = [item for item in invalid.get("rejected") or [] if item.get("name")]
        names = [call_title(confirmed, item["name"], item.get("args")) for item in rejected]
        out = [{"capability": item["name"], "arguments": dict(item.get("args") or {}), "status": "refused",
                "kind": REQUEST_ERROR, "code": "INVALID_PLAN", "field": None, "step_id": None, "blocked_by": [],
                "name": title, "reason": _reason(item["reason"])} for item, title in zip(rejected, names)]
        if not out:
            out = [{"capability": None, "arguments": {}, "status": "refused", "kind": REQUEST_ERROR,
                    "code": "INVALID_PLAN", "field": None, "step_id": None, "blocked_by": [],
                    "calls": list(invalid.get("calls") or []),
                    "reason": _reason("the calls of the request could not be read as analyses of this step"
                                      + (f": {invalid['reason']}" if invalid.get("reason") else "")
                                      + "; nothing was run")}]
        by = list(dict.fromkeys(names)) or ["the request as a whole"]
        out += [{"capability": item.get("name"), "arguments": dict(item.get("args") or {}), "status": "blocked",
                 "kind": BLOCKED, "code": None, "field": None, "step_id": None, "blocked_by": by,
                 "name": call_title(confirmed, item.get("name"), item.get("args")),
                 "reason": "not run: the application stopped the whole request because of " + ", ".join(by)}
                for item in invalid.get("recognised") or []]
        return out
    plan, arguments = work.get("plan"), work.get("step_arguments") or {}
    if plan is None:
        return []
    steps = {step.step_id: step for step in plan.steps}

    def name(step) -> str:
        return named(step, confirmed) if confirmed is not None else step.capability_id

    out, culprits = [], []
    for issue in work.get("validation_errors") or []:
        if not isinstance(issue, dict) or not issue.get("message"):
            continue
        step, code = steps.get(issue.get("step_id")), issue.get("code")
        item = {"status": "refused", "kind": DATA_LIMIT if code in DATA_LIMIT_CODES else REQUEST_ERROR, "code": code,
                "field": issue.get("field"), "reason": _reason(issue["message"]), "blocked_by": []}
        if step is None:  # the request as a whole: its reason, never each analysis's
            out.append({**item, "capability": None, "arguments": {}, "step_id": None})
            continue
        culprits.append(step.step_id)
        out.append({**item, "capability": step.capability_id, "step_id": step.step_id, "name": name(step),
                    "arguments": dict(arguments.get(step.step_id) or {})})
    ran = {item.get("step_id") for item in work.get("evidence") or []}
    if out and not ran:  # the application stopped the whole batch: the other analyses did not run because of these
        by = list(dict.fromkeys(name(steps[step_id]) for step_id in culprits)) or ["the request as a whole"]
        out += [{"status": "blocked", "kind": BLOCKED, "code": None, "field": None, "blocked_by": by,
                 "capability": step.capability_id, "step_id": step.step_id, "name": name(step),
                 "arguments": dict(arguments.get(step.step_id) or {}),
                 "reason": "not run: the application stopped the whole request because of " + ", ".join(by)}
                for step in plan.steps if step.step_id not in culprits]
    return out


def call_title(confirmed: ConfirmedDefine | None, name, arguments) -> str:
    """The readable title of a call that made no plan: the analysis and its arguments, as `named` writes a step; the
    name as it was written when it is no analysis of the application."""
    from src.agent.conversation import _describe, get_capability

    capability = get_capability(name) if isinstance(name, str) else None
    if capability is None:
        return str(name)
    arguments = dict(arguments or {})
    shown = _describe(capability, confirmed.readable(arguments) if confirmed is not None else arguments,
                      arguments.get("columns") or [])
    return capability.name + (f" ({shown})" if shown else "")


def _repeated(chain, item: dict) -> str | None:
    """The request of an earlier refusal of the same analysis with the same arguments (§2.4): an exact repetition."""
    if not item.get("capability") or item.get("status") != "refused":
        return None
    same = _normalised(item["capability"], item.get("arguments"))
    return next((old["request"] for old in chain.refusals if old.get("capability") == item["capability"]
                 and old.get("status", "refused") == "refused"
                 and _normalised(old["capability"], old.get("arguments")) == same), None)


def _normalised(capability: str, arguments) -> str:
    """The arguments of an attempt as the analysis reads them (R8 of the review of block 2): a parameter left out and
    the same parameter written with its default are the same attempt; an argument of the tool without a value is left
    out. A name the tool does not have stays, with or without a value (A of the third review of block 2): a call outside
    the contract is never the same analysis as a result of the register."""
    from src.agent.capability_registry import get_capability

    spec = get_capability(capability) if isinstance(capability, str) else None
    known = {parameter.name for parameter in spec.parameters} if spec is not None else set()
    arguments = {key: value for key, value in dict(arguments or {}).items()
                 if value is not None or (spec is not None and key not in known)}
    for parameter in (spec.parameters if spec is not None else ()):
        if parameter.name not in arguments and parameter.default is not None:
            arguments[parameter.name] = parameter.default
        # a number is the same number written 0 or 0.0: the run stores the limits as decimals (third review of block 2,
        # found beside A: a capability asked again was computed again)
        value = arguments.get(parameter.name)
        if parameter.kind in ("number", "probability", "integer") and isinstance(value, (int, float)) \
                and not isinstance(value, bool):
            arguments[parameter.name] = float(value)
    return json.dumps(arguments, sort_keys=True, default=str)


def for_person(text: str, columns=()) -> str:
    """A text the application wrote for the person, without the internal names of its analyses and their parameters
    (interventi conclusivi del Blocco 3, 16/12: «label_measure», «x_cols» reached the delivery): the message of the
    validation «Parameter 'x' is not valid.» said in words, an aside in parentheses that names a parameter left out (it
    is written for the model, which reads the register and the requirements unchanged), the identifier of an analysis
    replaced by its title. The names are those of the registry of the analyses, written with an underscore; a name
    between backticks or quotation marks, or that is a column of the file, is never touched."""
    from src.agent.capability_registry import CAPABILITY_REGISTRY
    from src.agent.dmaic_auto import texts as T

    columns = {str(column) for column in columns}
    analyses = {cid: capability.name for cid, capability in CAPABILITY_REGISTRY.items() if cid not in columns}
    parameters = {spec.name for capability in CAPABILITY_REGISTRY.values() for spec in capability.parameters
                  if "_" in spec.name and spec.name not in columns}
    word = r"(?<![\w`'\"«“]){}(?![\w`'\"»”])"
    named = re.compile("|".join(word.format(re.escape(name)) for name in sorted(parameters, key=len, reverse=True)))
    quoted = re.compile(r"`[^`\n]*`|«[^»\n]*»|“[^”\n]*”")

    def plain(piece: str) -> str:
        piece = re.sub(r"Parameter '(\w+)' is not valid\.",
                       lambda match: T.FOR_PERSON["invalid"] if match.group(1) in parameters else match.group(0), piece)
        piece = re.sub(r" ?\(([^()]*)\)", lambda match: "" if named.search(match.group(1)) else match.group(0), piece)
        for cid, title in sorted(analyses.items(), key=lambda item: len(item[0]), reverse=True):
            piece = re.sub(word.format(re.escape(cid)), lambda match, title=title: title, piece)
        return piece

    out, last = [], 0
    for match in quoted.finditer(text):
        out += [plain(text[last:match.start()]), match.group(0)]
        last = match.end()
    return "".join(out + [plain(text[last:])])


def refusal_lines(items: list[dict]) -> list[str]:
    """What the asker and the judge read of the analyses of a request that did not run (§2.4): one short line each,
    with its readable title."""
    lines = []
    for item in items:
        what = item.get("name") or item.get("capability") or "the request"
        if item.get("status") == "blocked":
            lines.append(f"{what}: not run, blocked by {', '.join(item['blocked_by'])}")
            continue
        field = f" (parameter {item['field']})" if item.get("field") else ""
        kind = "a limit of the data" if item.get("kind") == DATA_LIMIT else "an error of the request"
        again = f"; the same analysis with the same parameters was refused in {item['repeat_of']}" if item.get(
            "repeat_of") else ""
        lines.append(f"{what}: refused{field}, {kind}: {item['reason']}{again}")
    return lines


def limit_text(boxes: list[dict]) -> str:
    """The sentence of a documented limit (§2.6): every requirement of the step refused, with its distinct reasons."""
    reasons = list(dict.fromkeys(box["refusal"] for box in boxes if box.get("refusal")))
    return (f"{LIMIT}: every analysis that answers the step was refused because the data cannot give it: "
            + " | ".join(reasons))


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

    # the question and what the chat adds for it are the internal dialogue: kept whole, drawn by the page only when
    # ASSESSMENT_SHOW_INTERNAL_DIALOGUE is true (`configuration.assessment_dialogue_shown`)
    asked_at = len(page["agent_messages"])
    page["agent_messages"].append({"role": "user", "content": f"{heading}\n\n{message}", "internal": True})
    # the keys of the requirements the asker's question covers (plan A, B, D, G, block 2, §2.5): only for a question
    # of the asker, never for the opening, a required step or an approved proposal. A question of the asker is guided
    # also when it named no valid key (R6 of the review of block 2): it is never an opening. What it asks for: its keys,
    # or the open requirements of the step when it named none (R4)
    guided = label is None and not opening and forced is None
    keys = list(chain.asked_keys) if guided else []
    targets = (keys or [item["key"] for item in open_requirements(chain)]) if guided else []
    confirmed, tools = chain.chat_define(), chain.tool_ids
    if keys:  # the chat reads what the question asks for: in the register already, or still missing (V3)
        asked = {box["key"]: box for box in step_boxes(chain, chain.phase, chain.current) if box.get("key") in keys}
        confirmed = replace(confirmed, view={**confirmed.view, "requirements_of_this_question": [
            {"what": chain.confirmed.conceal(asked[key]["what"]),
             "in_the_register": (f"yes: {', '.join(asked[key]['refs'] or asked[key]['sources'])}, do not compute it "
                                 "again" if asked[key]["status"] == TRUE else
                                 f"refused: {asked[key]['refusal']}" if asked[key]["status"] == REFUSED_BOX
                                 else "no: still missing")} for key in keys if key in asked]})

    def gate(calls):
        """Before any calculation (second review of block 2): a question of the asker runs only analyses pertinent to
        what it asked (V2: the whole request is refused otherwise); an analysis identical to a result of the register is
        given from it, never computed again (V3). Only what would be computed is judged for pertinence: a result of the
        register given again reads nothing new."""
        reuse = reused_results(chain, page, calls)
        rest = [index for index in range(len(calls)) if index not in reuse]
        if targets and rest and (problems := pertinence_problems(chain, [calls[index] for index in rest], targets)):
            return {"refused": {calls[rest[int(item["step_id"][1:]) - 1]].get("id"): item["message"]
                                for item in problems}}
        if targets:  # D: the chat reads what each result given again answers of the question, and what it does not
            for value in reuse.values():
                value["for_this_question"] = reuse_coverage(chain, value["refs"], targets)["text"]
        return {"reuse": {calls[index].get("id"): value for index, value in reuse.items()}}
    work = (_forced_turn(page, message, forced, model, ports, confirmed, tools, gate) if forced is not None else
            run_conversation_turn(page, message, model, ports, confirmed_define=confirmed, tools=tools, gate=gate))
    for added in page["agent_messages"][asked_at:]:
        added["internal"] = True
    hide = chain.confirmed.conceal  # the internal columns of the parallel processes, as their readable titles
    shown_at = len(page["agent_messages"]) - 1  # the answer of this turn, as the chat shows it
    failed = bool(work.get("provider_failed"))
    answer = work.get("final_response") or ""
    # the assessment never presses a button of the conversation (R1 of the review of block 2): the calls held for
    # them are not its requests; what it runs is what its chat called, a required step or a proposal approved below""
    run = found(work, chain.confirmed, page.get("data"))
    # V3: the results of the register given again in place of computing them, kept in the register as such
    reused = list(dict.fromkeys(ref for item in work.get("reused") or [] for ref in item["refs"]))
    _reuse(chain, reused)
    issues = hide(work.get("validation_errors", []))
    refused_calls = _refused_calls(work, chain.confirmed)
    limit = work.get("batch_limit")  # the application's limit of five analyses, counted after the expansion
    expansions = list(work.get("process_expansion") or [])
    analysed = bool(work.get("plan") or run or issues or reused)  # the chat called analyses: run, proposed, refused
    started = ([named(step, chain.confirmed) for step in work["plan"].steps]
               if forced is not None and work.get("plan") else [])
    ids = list(work.get("artifact_ids", {}).values())
    page["agent_artifacts"].kept.update(ids)
    _measure_results(chain, page, work)
    reasons = list(dict.fromkeys(" ".join(item["message"].replace("**", "").split())
                                 for item in issues if item.get("message")))
    because = _short(" ".join(reasons), REASON_CHARS)
    chain.because = " ".join(reasons)
    not_run = ([f"not run: {'; '.join(started)}; the application stopped the whole batch because: {because}"]
               if started and reasons and not run else [f"not run: {because}"] if reasons else [])
    new, again = chain.record(run)
    fixed, form, approved = None, None, []
    # the checks repeated at the run of the same calls refuse them again: one item for each analysis (§2.4)
    refused_calls = list({json.dumps([item.get("capability"), item.get("status"), item.get("reason"),
                                      item.get("arguments")], sort_keys=True, default=str): item
                          for item in refused_calls}.values())
    for item in refused_calls:
        item["repeat_of"] = _repeated(chain, item)
    detail = refusal_lines(hide(refused_calls))
    if failed and not run:
        kind, outcome = NO_ANSWER, [SILENT]
    elif run:
        kind = ANALYSES
        outcome = [*([f"new results {', '.join(new)}"] if new else []),
                   *([f"the same results again: {', '.join(again)}"] if again else []),
                   *([f"{REUSED}: {', '.join(reused)} ({reuse_coverage(chain, reused, targets)['text']})"
                      if targets else f"{REUSED}: {', '.join(reused)}"] if reused else []),
                   *not_run, *([SILENT] if failed else [])] or ["no result"]
    elif reused and not reasons:  # every analysis asked is already in the register (V3)
        kind, outcome = ANALYSES, [f"{REUSED}: {', '.join(reused)}"
                                   + (f" ({reuse_coverage(chain, reused, targets)['text']})" if targets else "")]
    elif limit:
        kind = TOO_MANY
        asked = limit.get("asked", limit["requested"])
        outcome = ["too many analyses: " + too_many_text(asked, limit["requested"], limit["limit"])]
        fixed = (say(page, T.PAGE["step_too_many_divided"], n=limit["requested"], asked=asked,
                     k=len(chain.confirmed.streams)) if asked != limit["requested"]
                 else say(page, T.PAGE["step_too_many"], n=limit["requested"]))
    elif reasons:
        kind, outcome = REFUSED, [f"refused by the application: {because}", *detail]
    elif any(item.get("code") == "INVALID_PLAN" for item in refused_calls):
        # the program recorded that the calls made no valid plan (§2.3): blocked before any reading of the answer,
        # with each call not valid and the others blocked by them (R1, R8 of the review of block 2)
        kind, outcome = REFUSED, ["refused by the application: the request is not a valid set of analyses of this "
                                  "step, nothing was run", *detail]
        # the reason kept for a required step refused (`refused`), as for the other refusals of the application
        chain.because = "; ".join(dict.fromkeys(f"{item.get('name') or item.get('capability') or 'the request'}: "
                                                f"{item.get('reason')}" for item in refused_calls
                                                if item.get("status") == "refused"))
    elif analysed:
        kind, outcome = ANALYSES, ["no result"]
    else:
        form = outcome_form(chain, model, message, answer)
        known = {entry["ref"] for entry in chain.results}
        reason = " ".join(str(form.get("reason") or "").split())
        written = re.findall(r"[rR](\d+)", str(form.get("ref") or ""))
        cited = ([ref for ref in dict.fromkeys(f"r{number}" for number in written) if ref in known]
                 if form.get("outcome") == OUTCOME_DONE else [])
        # the preparation reads the request and the proposal in full, with the confirmed Define of the step and the
        # refusals of its earlier requests (§2.3)
        context = {"confirmed_define": confirmed.view,
                   "refusals_of_this_step": refusal_lines(hide(
                       [item for item in chain.refusals if item.get("phase") == chain.phase
                        and item.get("step") == CRITERIA[chain.phase][chain.current]]))[-5:]}
        approved = (prepared_proposal(page, model, tools, chain.confirmed, request=message, proposal=answer,
                                      context=context)
                    if form.get("valid") and form.get("outcome") == OUTCOME_PROCEED and label is None
                    and forced is None else [])
        problems = proposal_problems(chain, page, approved) if approved else []
        given = reused_results(chain, page, approved) if approved and not problems else {}
        if approved and not problems and guided:
            # a «yes» only for analyses pertinent to what the question asked for, or to an open requirement of the step
            # when it named none (R4 of the review of block 2; V1 of the second review): the data each requirement
            # reads, never a reading of words; a result of the register given again computes nothing (V3)
            problems = pertinence_problems(chain, [call for index, call in enumerate(approved) if index not in given],
                                           targets)
        if problems:
            # checked before the «yes», as a click would be: a proposal that cannot run gets no «yes» (10 December 2026)
            approved = []
            because = _short(hide(" ".join(dict.fromkeys(item["message"] for item in problems))), REASON_CHARS)
            refused_calls = _proposal_refusals(chain, problems)
            for item in refused_calls:
                item["repeat_of"] = _repeated(chain, item)
            kind, outcome = REFUSED, [f"refused by the application before the yes: {because}",
                                      *refusal_lines(hide(refused_calls))]
            fixed = say(page, T.PAGE["step_proposal_refused"], reason=because)
        elif approved and len(given) == len(approved):
            # V3: the proposal asks only for results already in the register: they are given again, no «yes», nothing
            # computed again; «already done» only when they satisfy every requirement the question asked for (R6)
            refs = list(dict.fromkeys(ref for value in given.values() for ref in value["refs"]))
            _reuse(chain, refs)
            # «already done» only with the references that satisfy every requirement asked (D of the third review): a
            # requirement satisfied by another result is named with it, never credited to the results given again
            cover = reuse_coverage(chain, refs, targets)
            if cover["complete"]:
                kind = DONE_BEFORE
                outcome = [f"already done: the proposal asked only for results already in the register; {REUSED}: "
                           f"{', '.join(refs)}; {cover['text']}"]
                fixed = say(page, T.PAGE["step_already_done"], refs=", ".join(cover["citing"]))
            else:
                kind = TEXT_ONLY
                outcome = [f"no analysis was run (the proposal asked only for results already in the register; "
                           f"{REUSED}: {', '.join(refs)}; {cover['text']})"]
                fixed = say(page, T.PAGE["step_no_analysis"])
        elif approved:
            # the chat proposed analyses: they are prepared as calls of this step only and the application approves
            # exactly those, once, as the button would (user decision of 9 December 2026); never a «yes» without them
            kind = ASKS_TO_PROCEED
            outcome = ["proposed analyses; the application approved them once: "
                       + ", ".join(call["name"] for call in approved)]
        elif form.get("valid") and form.get("outcome") in (OUTCOME_NOT_POSSIBLE, OUTCOME_INCONCLUSIVE) and (open_asked := [
                box["what"] for box in step_boxes(chain, chain.phase, chain.current)
                if box.get("key") in targets and box["status"] == EMPTY]):
            # a question on requirements of the step still open (correction C2, 16 December 2026; R1, 17 December 2026:
            # both outcomes, «not possible in this step» and «inconclusive»): the application computes them from the
            # confirmed Define and the file, so neither is a fact of the step; nothing ran, and the chat's sentence is
            # recorded nowhere: not for the asker, the judge, the synthesis, the person or the chat's own history
            kind = TEXT_ONLY
            outcome = [f"no analysis was run (the assistant ran no analysis; still open: {'; '.join(hide(open_asked))})"]
            fixed = say(page, T.PAGE["step_no_analysis"])
        elif form.get("valid") and form.get("outcome") == OUTCOME_NOT_POSSIBLE:
            kind, outcome = NOT_POSSIBLE_HERE, [f"not possible in this step: {reason}"]
            fixed = say(page, T.PAGE["step_not_possible"], reason=reason)
        elif form.get("valid") and form.get("outcome") == OUTCOME_DONE and guided:
            # a question of the asker (§2.5, R6 of the review of block 2): «already done» only when the cited results
            # satisfy every requirement it asked for; a part satisfied is named with what is still open; without a
            # key, or without a known reference, nothing can be checked and nothing is «already done»
            boxes = {box.get("key"): box for box in step_boxes(chain, chain.phase, chain.current)}
            covered = [key for key in keys if key in boxes and boxes[key]["status"] == TRUE
                       and set(cited) & set(boxes[key]["refs"])]
            still = [boxes[key]["what"] for key in keys if key in boxes and key not in covered]
            unknown = [ref for ref in dict.fromkeys(f"r{number}" for number in written) if ref not in known]
            later = (f"; not in the register: {', '.join(unknown)}" if unknown else "")
            if covered and not still:
                kind = DONE_BEFORE
                outcome = [f"already done: {', '.join(cited)}{later}"]
                fixed = say(page, T.PAGE["step_already_done"], refs=", ".join(cited))
            else:
                kind = TEXT_ONLY
                why = (f"{NOT_COVERED}: {', '.join(cited) or 'no reference of the register'}" if keys else
                       "the question named no requirement of the step, so a cited result cannot be checked against it"
                       + (f": {', '.join(cited)}" if cited else ""))
                part = ("; already satisfied: " + "; ".join(f"{boxes[key]['what']} ({', '.join(boxes[key]['refs'])})"
                                                           for key in covered) if covered else "")
                outcome = [f"no analysis was run ({why}{part}; still open: "
                           f"{'; '.join(still) or 'the requirements of the step'}{later})"]
                fixed = say(page, T.PAGE["step_no_analysis"])
        elif form.get("valid") and cited:
            # the opening: the reference is information, it never closes a requirement
            kind, outcome = DONE_BEFORE, [f"already done: {', '.join(cited)}"]
            fixed = say(page, T.PAGE["step_already_done"], refs=", ".join(cited))
        elif form.get("valid") and form.get("outcome") == OUTCOME_INCONCLUSIVE:
            # no concrete proposal, no pertinent result, no identified limit (§2.3): nothing approved, nothing closed
            kind = TEXT_ONLY
            outcome = [f"no analysis was run (inconclusive answer: {reason or 'no reason given'})"]
            fixed = say(page, T.PAGE["step_no_analysis"])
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
    for key in keys:
        chain.key_requests.setdefault(key, []).append(label)
    chain.asked_keys = []
    chain.exchanges.append({"phase": chain.phase, "step": CRITERIA[chain.phase][chain.current], "request": label,
                            "outcome": kind, "detail": "; ".join(outcome),
                            **({"process_expansion": expansions} if expansions else {}),
                            **({"batch_limit": limit} if limit else {}),
                            **({"outcome_form": form} if form is not None else {}),
                            **({"refused_analyses": hide(refused_calls)} if refused_calls else {}),
                            **({"covers": keys} if keys else {}),
                            **({"shown_line": fixed} if fixed else {})})
    chain.artifact_ids.extend(ids)
    if proceed:  # the approved analyses run in the same question, through the gates of a click
        return chat(chain, page, say(page, T.PAGE["step_proceed"]), model, ports, heading, forced=approved,
                    label=f"{label.split(' (')[0]} (the proposal approved by the application)")
    return failed and not run


def proposal_problems(chain, page, calls) -> list[dict]:
    """The checks a click runs before any calculation, on the analyses the chat proposed, in the order of the run
    (plan A, B, D, G, block 2, §2.3, `conducted_checks`): the file of the Define, the readable titles, the confirmed
    facts, the division by process, the limit and the menu of the step, the values never given and the confirmed items
    of Define, the direction (never confirmed here), the data and the parameters. Each problem with its analysis, step,
    field and code; empty when it can run."""
    from src.agent.conversation import conducted_checks

    data = page.get("data")
    if data is None:
        return [{"code": "INVALID_PLAN", "field": None, "step_id": None, "capability": None, "arguments": {},
                 "message": "no file is loaded"}]
    return conducted_checks(calls, data, chain.chat_define(), chain.tool_ids, page.get("agent_tables"),
                            page.get("file_name") or "dataset")


def answered_keys(chain, calls: list[dict]) -> dict[int, set[str]]:
    """For each call (by its position), the keys of the requirements of the current step it would answer if it ran:
    those whose own test in `step_boxes` would take its result as satisfying, describing or comparing some of the groups
    (R4 of the review of block 2). The calls are read as the run reads them (`define_calls`: confirmed facts, division
    by process); nothing runs and no model is called: the same tests that judge the results judge the proposal."""
    import copy

    from src.agent.conversation import define_calls

    confirmed = chain.chat_define()
    out = {}
    for index, call in enumerate(calls):
        named_call = {**call, "id": call.get("id") or f"probe{index}", "args": dict(call.get("args") or {})}
        _, expanded, _ = define_calls([named_call], confirmed, current=True,
                                      divide=bool(confirmed.internal_columns()))
        probe = copy.copy(chain)
        fake = [{"ref": f"probe{index}_{n}", "item": {"analysis": ""},
                 "source": {"capability": item.get("name"),
                            "arguments": {key: value for key, value in (item.get("args") or {}).items()
                                          if not key.startswith("_") and key != "columns"},
                            "columns": list((item.get("args") or {}).get("columns") or []),
                            **({"summary_table": True} if (item.get("args") or {}).get("summary_table") else {})}}
                for n, item in enumerate(expanded)]
        probe.results = [*chain.results, *fake]
        refs = {item["ref"] for item in fake}
        out[index] = {box["key"] for box in step_boxes(probe, chain.phase, chain.current)
                      if box.get("key") and refs & {*box["refs"], *(box.get("described") or []),
                                                    *(box.get("narrower") or [])}}
    return out


def _same_analysis(entry: dict, capability: str, arguments: dict, scope) -> bool:
    """A result of the register is the analysis a call asks for (second review of block 2, V3): the same tool, the
    same arguments as the analysis reads them (defaults written or left out, `_normalised`), the same columns read (the
    population of a process is its own column) and the same rows of the file or the same summary table. A different
    pair, level, direction, value that counts or population is another analysis."""
    from src.agent.conversation import get_capability

    source = entry.get("source") or {}
    cap = get_capability(capability) if isinstance(capability, str) else None
    if cap is None or source.get("capability") != capability or "refused_by_the_tool" in entry["item"]:
        return False
    stored = {key: value for key, value in (source.get("arguments") or {}).items()
              if not key.startswith("_") and key != "columns"}
    return (_normalised(capability, stored) == _normalised(capability, arguments)
            and set(source.get("columns") or []) == set(_read_columns(cap, arguments, scope))
            and bool(source.get("summary_table")) == bool(arguments.get("summary_table")))


def reused_results(chain, page, calls: list[dict]) -> dict[int, dict]:
    """For each call (by its position) whose every part is already a result of the register, on the file the person
    confirmed: the references and the results to give the model in place of computing them again (V3). The calls are
    read as the run reads them (`define_calls`: confirmed facts, division by process). Nothing when the file changed."""
    from src.agent.conversation import define_calls

    data = page.get("data")
    if data is None or dataset_fingerprint(data, page.get("file_name") or "dataset") != chain.confirmed.revision:
        return {}
    confirmed, out = chain.chat_define(), {}
    for index, call in enumerate(calls):
        named_call = {**call, "id": call.get("id") or f"probe{index}", "args": dict(call.get("args") or {})}
        _, expanded, _ = define_calls([named_call], confirmed, current=True,
                                      divide=bool(confirmed.internal_columns()))
        hits = []
        for item in expanded:
            args = {key: value for key, value in (item.get("args") or {}).items() if not key.startswith("_")}
            scope = list(args.pop("columns", None) or [])
            hits.append(next((entry for entry in chain.results
                              if _same_analysis(entry, item.get("name"), args, scope)), None))
        if hits and all(hits):
            refs = list(dict.fromkeys(entry["ref"] for entry in hits))
            out[index] = {"refs": refs, "already_done": ", ".join(refs),
                          "result": [entry["item"] for entry in hits] if len(hits) > 1 else hits[0]["item"]}
    return out


def reuse_coverage(chain, refs, targets) -> dict:
    """What results of the register given again answer of the requirements a question asked (D of the third review of
    block 2): each requirement asked is satisfied by these references, satisfied in the register by others (named,
    never these), or still open. Read in the boxes of the step, the same the asker and the judge read."""
    boxes = {box.get("key"): box for box in step_boxes(chain, chain.phase, chain.current) if box.get("key")}
    asked = [boxes[key] for key in targets if key in boxes]
    mine = [box for box in asked if box["status"] == TRUE and set(refs) & set(box["refs"])]
    other = [box for box in asked if box["status"] == TRUE and box not in mine]
    still = [box for box in asked if box["status"] != TRUE]
    citing = [ref for ref in refs if any(ref in box["refs"] for box in mine)]
    narrower = [ref for ref in refs if ref not in citing and any(ref in (box.get("narrower") or ()) for box in asked)]
    described = [ref for ref in refs if ref not in citing + narrower
                 and any(ref in (box.get("described") or ()) for box in asked)]
    beside = [ref for ref in refs if ref not in citing + narrower + described]
    parts = [f"{', '.join(citing)} satisfies: " + "; ".join(box["what"] for box in mine)] if mine else []
    parts += [f"{', '.join(narrower)}: {NARROWER}"] if narrower else []
    parts += [f"{', '.join(described)}: describes without testing"] if described else []
    parts += [f"{', '.join(beside)} answers none of the requirements asked"] if beside else []
    parts += [f"satisfied in the register by {', '.join(box['refs'])}: {box['what']}" for box in other]
    parts += [f"still open: {box['what']}" for box in still]
    text = "; ".join(parts)
    return {"citing": citing, "complete": bool(asked) and not other and not still, "text": text}


def _reuse(chain, refs) -> None:
    """The register keeps that these results were given again in the current step, never computed again (V3)."""
    here = [chain.phase, chain.current]
    for entry in chain.results:
        if entry["ref"] in refs:
            entry["reused"] = entry.get("reused", 0) + 1
            if here not in entry["steps"]:
                entry["steps"].append(here)


def _pertinent(chain, box: dict, capability: str, arguments: dict, scope) -> bool:
    """An analysis is pertinent to a requirement when it reads the data the requirement asks about and nothing else
    (second review of block 2, V1): the measure of its population (the whole file, or the column of its process, or the
    whole measure divided by the column of the processes), every column of its question (the condition compared, the
    conditions read together, the time order of a requirement on time) and, besides them, only the time order and the
    rational subgroups confirmed in Define. These are the data an analysis that satisfies it reads, so a complementary
    analysis of the same data (a test of normality beside the histogram of the shape) is pertinent without satisfying
    it; whether it satisfies the requirement stays the test of `step_boxes`. An analysis of the measure alone is not
    pertinent to a comparison among the groups of a condition. Another measure, another population, a condition the question does not
    name are not pertinent. The confirmed values (the value that counts, the order, the subgroups) and the summary
    tables are checked by the gates of Define and of the run, as for every call."""
    from src.agent.conversation import get_capability

    requirement = box.get("requirement") or {}
    cap = get_capability(capability) if isinstance(capability, str) else None
    if not box.get("key") or not requirement or cap is None:
        return False
    confirmed = chain.confirmed
    measure, stream, process = confirmed.measure, confirmed.stream_col, requirement.get("process")
    read = set(_read_columns(cap, arguments, scope))
    own = _column_of(chain, process) if process is not None else measure
    if own in read:
        read.discard(own)
    elif process is not None and measure in read and stream in read:
        read -= {measure, stream}
    else:
        return False
    # the time order of a requirement is any confirmed order column: the column the person confirmed or a period
    # column the application made from it (third review of block 2: a chart by day is on the confirmed order)
    orders = set(confirmed.order_columns or ())
    question = set(requirement.get("columns") or ())
    needed = question - orders
    if not needed <= read <= {*question, *orders, *(confirmed.subgroups or ())}:
        return False
    if question & orders and not read & orders:
        return False
    return _roles_kept(chain, box, cap, arguments)


def _roles_kept(chain, box: dict, cap, arguments: dict) -> bool:
    """B of the third review of block 2: a method that tells the response from the groups reads the measure of the
    requirement as its response and the other columns as its groups, never the other way round (the share of the
    groups among the units with the event answers another question); a symmetric method, or a method without a
    response, is read in either order."""
    roles = _response_fields().get(cap.id)
    if not roles:
        return True
    process = (box.get("requirement") or {}).get("process")
    measure = chain.confirmed.measure
    own = _column_of(chain, process) if process is not None else measure
    responses = {arguments.get(name) for name in roles if isinstance(arguments.get(name), str)}
    others = set(_read_columns(cap, {key: value for key, value in arguments.items() if key not in roles}, ()))
    measured = own if own in responses else measure if process is not None and measure in responses else None
    return measured is not None and not responses - {measured} and measured not in others


def pertinent_keys(chain, calls: list[dict]) -> dict[int, set[str]]:
    """For each call (by its position), the keys of the requirements of the current step it is pertinent to: those it
    would satisfy, describe or compare in part (`answered_keys`) and those whose data it reads and nothing else
    (`_pertinent`), each part of a call divided by process on its own process."""
    from src.agent.conversation import define_calls, get_capability

    confirmed = chain.chat_define()
    boxes = [box for box in step_boxes(chain, chain.phase, chain.current) if box.get("key")]
    answered, out = answered_keys(chain, calls), {}
    for index, call in enumerate(calls):
        named_call = {**call, "id": call.get("id") or f"probe{index}", "args": dict(call.get("args") or {})}
        _, expanded, _ = define_calls([named_call], confirmed, current=True,
                                      divide=bool(confirmed.internal_columns()))
        cap = get_capability(call.get("name")) if isinstance(call.get("name"), str) else None
        kept, pertinent = set(), set()
        for item in expanded:
            args = {key: value for key, value in (item.get("args") or {}).items() if not key.startswith("_")}
            scope = list(args.pop("columns", None) or [])
            # what a result of it would satisfy or describe counts only with the roles kept (B): a description read
            # with the measure among the groups is not a description of the measure
            kept |= {box["key"] for box in boxes if cap is not None and _roles_kept(chain, box, cap, args)}
            pertinent |= {box["key"] for box in boxes if _pertinent(chain, box, item.get("name"), args, scope)}
        out[index] = (answered.get(index, set()) & kept) | pertinent
    return out


def pertinence_problems(chain, calls: list[dict], targets: list[str]) -> list[dict]:
    """The analyses of a request that are pertinent to none of the requirements the question asked for (`targets`,
    keys), as problems before the «yes» or before a direct run of a question of the asker (R4 of the review of block 2;
    V1, V2 of the second review): the application runs an analysis only for what was asked. Pertinent is not
    sufficient: a complementary analysis of the same data runs without closing the requirement. One analysis not
    pertinent refuses the whole request; the choice among pertinent methods stays the chat's."""
    if not targets or not calls:
        return []
    answers = pertinent_keys(chain, calls)
    steps = [{"step_id": f"s{index + 1}", "capability": call.get("name"),
              "name": call_title(chain.confirmed, call.get("name"), call.get("args")),
              "arguments": dict(call.get("args") or {})} for index, call in enumerate(calls)]
    asked = set(targets)
    return [{"code": "NOT_PERTINENT", "field": None, "step_id": step["step_id"], "capability": step["capability"],
             "arguments": step["arguments"], "name": step["name"], "steps": steps,
             "message": "it reads other data than the requirements the question asked for: " + ", ".join(targets)}
            for index, step in enumerate(steps) if not answers[index] & asked]


def _proposal_refusals(chain, problems: list[dict]) -> list[dict]:
    """The refusals before the «yes» as one item per analysis (§2.4): the analyses with a problem refused, the others
    of the proposal blocked by them; a problem without an analysis kept for the request."""
    out, culprits, groups = [], [], {}
    for item in problems:  # the reasons of one analysis together (R8 of the review of block 2)
        key = item.get("step_id") if item.get("capability") else ("request", len(groups))
        groups.setdefault(key, []).append(item)
    for items in groups.values():
        first, codes = items[0], [item.get("code") for item in items]
        # a limit of the data only when every reason is one: an error of the request can be avoided by another request
        kind = DATA_LIMIT if all(code in DATA_LIMIT_CODES for code in codes) else REQUEST_ERROR
        fields = [item.get("field") for item in items if item.get("field")]
        out.append({"status": "refused", "kind": kind, "code": first.get("code"),
                    **({"codes": list(dict.fromkeys(codes))} if len(set(codes)) > 1 else {}),
                    "field": ", ".join(dict.fromkeys(fields)) or None,
                    "capability": first.get("capability"), "step_id": first.get("step_id"),
                    "arguments": dict(first.get("arguments") or {}),
                    "reason": _reason("; ".join(dict.fromkeys(str(item.get("message")) for item in items))),
                    "blocked_by": [], **({"name": first["name"]} if first.get("name") else {})})
        if first.get("capability"):
            culprits.append(first.get("name") or first["capability"])
    by = list(dict.fromkeys(culprits)) or ["the request as a whole"]
    refused = {item.get("step_id") for item in problems}
    for step in (problems[0].get("steps") or []) if problems else []:
        if step["step_id"] not in refused:
            out.append({"status": "blocked", "kind": BLOCKED, "code": None, "field": None, "blocked_by": by,
                        "capability": step["capability"], "step_id": step["step_id"], "name": step.get("name"),
                        "arguments": dict(step.get("arguments") or {}),
                        "reason": "not run: the application stopped the whole request because of " + ", ".join(by)})
    return out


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
                  levels={name: int(data[name].nunique()) for name in grouped}, ordered=ordered,
                  file_columns=[str(column) for column in data.columns])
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
            _judge(chain, model, current, page.get("agent_artifacts"))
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


def _judge(chain, model, current, artifacts=None) -> None:
    """One call of the judge on the current step. Done: the application checks the references and the next step
    begins; refused, its reason is what the asker reads as missing (on a step without questions, the judge reads it
    and one declaration of the step is used). Missing: the asker is called with that text. When the step has no
    request left, the application closes it as failed. The judge never receives the assistant's text. `artifacts`
    (those of the page) give the lines written by the program the complete tables of the results; never stored."""
    writable = chain.writable
    synthesis = chain.phase == "Analyze" and current == SYNTHESIS_CRITERION
    boxes = [] if synthesis else step_boxes(chain, chain.phase, current)
    if not synthesis and step_status(boxes) == LIMIT:
        # every requirement refused because the data cannot give it (plan A, B, D, G, block 2, §2.6): a documented
        # limit, closed by the application with its reasons; no reading is asked and no result is declared
        chain.log.append({"role": "judge", "phase": chain.phase, "step": CRITERIA[chain.phase][current],
                          "outcome": "closed by the application as a documented limit, without a call"})
        chain.close(current, LIMIT, limit_text(boxes))
        return
    if synthesis:  # the synthesis reads the work step by step, never every result in full (decision of 9 December)
        work = work_summary(chain, artifacts, odds_values=False)  # correction R4: no odds ratio values
        # closed_steps is left out: work gives each step's state, requirements, texts and results (correction C2, 16
        # December 2026); the names of the columns of the file are given instead
        common = {key: value for key, value in _common(chain).items() if key != "closed_steps"}
        payload = {**common, "columns_of_the_file": [column for column in chain.file_columns  # the file's own, never a process's internal column
                                          if column not in chain.confirmed.internal_columns()],
                   "reliability_of_the_measure": reliability_text(chain), "work": work,
                   "where_the_work_stopped": where_stopped(chain, work),
                   **({"priorities": priorities} if (priorities := priority_facts(chain)) else {}),
                   "added_by_the_application": [item["text"] for item in delivery_additions(chain, odds_values=False)],
                   "requests": chain.step_requests(), "requests_left": chain.requests_left}
    else:
        here = [entry["ref"] for entry in chain.results if chain.of_current(entry)]
        payload = {**_common(chain),
                   "boxes": [box_line(chain, box) for box in boxes],
                   "lines_written_by_the_program": program_lines(chain, here, artifacts),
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
    # with every requirement of the step in the register or refused, nothing is left to calculate (§2.6): the judge
    # reads again, never the asker; a declaration of the step is used
    complete = bool(boxes) and not any(box["status"] == EMPTY for box in boxes)
    if decision == "done":
        if chain.judge(turn):
            entry["outcome"] = "done accepted"
            return
        refusal, chain.notice = chain.notice, None
        entry["outcome"] = f"done refused: {refusal}"
        if writable and not complete:
            chain.missing_text, chain.judge_due = refusal, False
        else:
            chain.judge_notice = refusal
            chain.spend(False)  # one declaration of the step: a refused declaration cannot repeat for ever
    elif complete:
        state = step_status(boxes)
        chain.judge_notice = chain.confirmed.conceal(
            f"Your answer «missing» was not used: every requirement of the step is already satisfied by the register"
            f"{' or refused for a limit of the data' if state != ESTABLISHED else ''}, so its "
            f"state is {state} and no new calculation is asked ({'; '.join(box_line(chain, box) for box in boxes)}). "
            f"Declare it done, {state}, with the reading of these results.")
        entry["outcome"] = "missing not used: every requirement of the step is in the register"
        chain.spend(False)
    else:
        chain.missing_text, chain.judge_due = turn.missing.strip(), False
        entry["outcome"] = "missing"
    chain.spent()
    if chain.states[current] is not None:
        entry["outcome"] += f"; the step closed by the application as {chain.code_of(current)}: no request left"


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
    offered = open_requirements(chain)
    payload = {**_common(chain), "missing": chain.missing_text, "open_requirements": offered,
               "results": chain.ask_results(), "requests": chain.step_requests(),
               "requests_left": chain.requests_left}
    if chain.notice:
        payload["notice"] = chain.notice
    chain.notice = None  # a notice is read once
    entry = {"role": "asker", "phase": chain.phase, "step": CRITERIA[chain.phase][current]}
    turn = _answer(chain, model, Question, "asker", current, payload, entry)
    if turn is None:
        return
    entry.update(question=turn.question, columns=list(turn.columns), covers=list(turn.covers),
                 ignored_fields=turn.ignored)
    if why := missing(turn):
        _invalid(chain, entry, why)
        return
    chain.invalid = 0
    # the keys the question covers, checked against those of the step (§2.5): an unknown key is left out and noted; a
    # key already satisfied stays, so that a reference to its result is recognised as covering it, and is noted (R6)
    keys = [item["key"] for item in offered]
    satisfied = [box["key"] for box in step_boxes(chain, chain.phase, current)
                 if box.get("key") and box["status"] != EMPTY]
    written = _named(turn.covers)
    chain.asked_keys = [key for key in written if key in keys or key in satisfied]
    unknown_keys = [key for key in written if key not in keys and key not in satisfied]
    again_keys = [key for key in written if key in satisfied]
    entry["covers_kept"] = list(chain.asked_keys)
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
    chain.asked_keys = []
    notes = []
    if dropped:
        notes.append(f"The columns {', '.join(f'`{c}`' for c in dropped)} of your last question are not in the "
                     "file: they were left out of the message to the assistant.")
    if unknown_keys:
        notes.append(f"The keys {', '.join(unknown_keys)} of your last answer are not among open_requirements: they "
                     "were left out.")
    if again_keys:
        notes.append(f"The keys {', '.join(again_keys)} of your last answer are no longer open: their requirements are "
                     "satisfied or refused, never ask for them again.")
    if notes:
        chain.notice = " ".join(notes)


# --- the final text of the required selection, composed by Python from its result (plan, phase 3, point 7) ----------


def selection_text(chain, odds_values: bool = True) -> str:
    """The chosen model and the reading of every candidate column, from the result of the selection; or the refusal
    with its reason; or why it was not run. With a yes/no measure the logistic selection (phase 3): its McFadden
    pseudo R² and the odds ratios of the chosen model (with `odds_values` False, the paragraph of the odds ratios is
    replaced by one line saying the application gives them itself: only the synthesis reads it so, correction R4).
    English: the page translates it. Empty before Analyze."""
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
    for row in selection["candidates"]:
        reading = row.get("reading")
        what = T.SELECTION[reading].format(
            others=", ".join(f"`{c}`" for c in row.get("not_separable_from") or []), reason=row.get("reason") or "")
        if row.get("reason") and (row.get("blocked_by_vif") or reading == "not_separable"):
            what += T.SELECTION["vif"].format(reason=row["reason"])  # why it cannot be separated, as recorded
        lines.append(f"- `{row['column']}`: {what}{_candidate_numbers(row, metrics, words, logistic)}")
    if logistic and chosen and (odds := odds_text(selection, chosen, measure, event)):
        lines.append(odds if odds_values else T.SELECTION_LOGISTIC["odds_elsewhere"])
    if metrics.get("column_limit_reached"):
        lines.append(words["limit"].format(limit=metrics.get("column_limit")))
    if not logistic and metrics.get("y_two_values"):
        lines.append(T.SELECTION["two_values"].format(y=measure))
    lines.append(T.SELECTION["association"])
    return "\n\n".join(lines)  # one paragraph each: the page translates and checks each on its own


def _alone_words(row: dict, shown: dict) -> str:
    """The test of the candidate alone, said next to a test with other columns: on the same rows as that test, so that
    the change of evidence is read on the same observations. The test alone on all its rows is named as such; when no
    test alone on the same rows exists, the text says that the two cannot be compared (never a loss of significance).
    A result without the row counts gives the p-value alone as before. `shown` holds the p-values as written."""
    from src.agent.dmaic_auto import texts as T

    if row.get("p_value_alone") is None:
        return ""
    n, n_alone = row.get("n_tested"), row.get("n_alone")
    if not isinstance(n, int) or not isinstance(n_alone, int):
        return T.SELECTION["alone_plain"].format(**shown)
    if n == n_alone:
        return T.SELECTION["alone_same"].format(n=n, **shown)
    if row.get("p_value_alone_same_rows") is not None:
        return T.SELECTION["alone_both"].format(n=n, n_alone=n_alone, **shown)
    return T.SELECTION["alone_other_rows"].format(n=n, n_alone=n_alone, **shown)


def _candidate_numbers(row: dict, metrics: dict, words: dict, logistic: bool) -> str:
    """The numbers of one candidate with the test they come from: in the final model, of adding it to the columns named,
    or alone. A result without the columns of the test gives only the p-value alone, never a composition guessed."""
    added = "mcfadden_r2_added" if logistic else "r_squared_added"
    others = ", ".join(f"`{name}`" for name in row.get("tested_with") or [])
    values = {"p": row["p_value_in_model"] if row.get("p_value_in_model") is not None else row.get("p_value_if_added"),
              "p_alone": row.get("p_value_alone"), "p_same": row.get("p_value_alone_same_rows")}
    shown, threshold = _p_and_threshold(values, metrics.get("threshold"))
    fields = {"p_alone": shown["p_alone"], "threshold": threshold, "others": others, "r2": _number(row.get(added)),
              "alone": _alone_words(row, shown)}
    if others and row.get("p_value_in_model") is not None:
        return words["numbers_in_model"].format(p=shown["p"], **fields)
    if row.get("p_value_in_model") is not None and "tested_with" in row:
        return words["numbers_only_column"].format(p=shown["p"], **fields)
    if row.get("p_value_if_added") is not None:
        return words["numbers_if_added"].format(p=shown["p"], **fields)
    if row.get("p_value_alone") is None:
        return ""
    return words["numbers_alone"].format(**fields)


def odds_text(selection: dict, chosen: list, measure: str, event) -> str:
    """The odds ratios of the chosen logistic model with their interval, from its tables `coefficients` and
    `encoding`: one per numeric column (for each unit more), one per group against the reference group. Empty when the
    tables are not there. The level of the intervals is the one they were computed at, 1 - alpha of the selection,
    whose fits all use its alpha; without it no level is written (check of 15 December 2026: «95%» for intervals
    computed at 90% with alpha 0.10)."""
    from src.agent.dmaic_auto import texts as T

    terms = {row.get("term"): row for row in selection.get("coefficients") or []}
    encoding = {row.get("variable"): row for row in selection.get("encoding") or []}
    parts = []

    def interval(row) -> str:
        low, high = row.get("ci_low"), row.get("ci_high")
        if low is None or high is None:
            return T.SELECTION_LOGISTIC["no_interval"]
        return T.SELECTION_LOGISTIC["interval"].format(low=_number(low), high=_number(high))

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
                    interval=interval(row)))
        elif (row := terms.get(column)) is not None:
            parts.append(T.SELECTION_LOGISTIC["odds_numeric"].format(
                col=column, odds=_number(row.get("odds_ratio")), interval=interval(row)))
    if not parts:
        return ""
    model = ", ".join(f"`{name}`" for name in chosen)
    level = interval_level((selection.get("key_metrics") or {}).get("alpha"))
    return (T.SELECTION_LOGISTIC["odds_head"].format(y=measure, event=event, cols=model, level=level) + " "
            + "; ".join(parts) + ".")


def interval_level(alpha) -> str:
    """«90% » for the intervals computed at 1 - alpha = 0.90, with its space; empty without a usable alpha."""
    if isinstance(alpha, (int, float)) and not isinstance(alpha, bool) and 0 < alpha < 1:
        return f"{100 * (1 - alpha):.6g}% "
    return ""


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
    """The person's hypothesis and, apart, what the register says of its column (plan A, B, D, G, block 3, §3.2). The
    hypothesis is quoted as the person's words; the reading of the column in the required selection is the evidence
    on the column as a whole, never a verdict on the specific claim (a group, a direction, a relation): the words alone
    are not read. When the column was not examined, why: Define linked no column to it; the column is not in the file
    (said only when the columns of the file are known and it is not among them); it is not among the possible causes the
    selection examines; the selection was not run, or the tool refused it; it has no reading of the column. English:
    the page translates it. Empty without a hypothesis."""
    from src.agent.dmaic_auto import texts as T

    said = chain.confirmed.view.get("persons_hypothesis")
    if not said:
        return ""
    words, column = said.get("words") or "", said.get("column")
    linked = isinstance(column, str) and column and column != "no column of the file records it"
    if not linked:  # no column: the note quoted as written, not called a hypothesis (review of block 3, D1)
        return (T.HYPOTHESIS["quote_note"].format(words=words) if words else T.HYPOTHESIS["quote_none"]) \
            + T.HYPOTHESIS["no_column"]
    head = T.HYPOTHESIS["quote"].format(words=words) if words else T.HYPOTHESIS["quote_column"].format(col=column)
    if chain.file_columns and column not in chain.file_columns:
        return head + T.HYPOTHESIS["absent"].format(col=column)
    if column not in chain.causes:
        return head + T.HYPOTHESIS["not_candidate"].format(col=column)
    selection = chain.selection or {}
    if selection.get("status") == "refused":
        return head + T.HYPOTHESIS["refused"].format(col=column, ref=selection["ref"])
    if selection.get("status") != "done":
        return head + T.HYPOTHESIS["not_run"].format(col=column)
    row = next((row for row in selection.get("candidates") or [] if row.get("column") == column), None)
    if row is None or row.get("reading") not in T.HYPOTHESIS_READINGS:
        return head + T.HYPOTHESIS["not_examined"].format(col=column, ref=selection["ref"])
    logistic = fitting_selection(chain) == LOGISTIC_SELECTION
    words = T.SELECTION_LOGISTIC if logistic else T.SELECTION
    numbers = ("" if row["reading"] in ("not_estimable", "not_tested") else
               _candidate_numbers(row, selection.get("key_metrics") or {}, words, logistic))
    reason = row.get("reason") or ""
    if reason and (row.get("blocked_by_vif") or row["reading"] == "not_separable"):
        numbers = T.SELECTION["vif"].format(reason=reason) + numbers
    text = head + T.HYPOTHESIS[row["reading"]].format(
        col=column, ref=selection["ref"], reason=reason, numbers=numbers,
        others=", ".join(f"`{c}`" for c in row.get("not_separable_from") or []))
    return text + T.HYPOTHESIS["claim"]
