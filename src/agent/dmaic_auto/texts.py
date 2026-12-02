"""Fixed sentences and suggestions of the delivery, in English, once each (08 §5; 06 §§3-7). They reach the person's
language through `app_texts.localized`. Column names travel between backticks, the person's words between «»."""
from src.agent.conversation import LANGUAGE_POLICY

MODEL_TEST_NAME = {"two_proportion_test_dataset": "z-test for two proportions", "two_sample_ttest": "Welch t-test",
                   "mann_whitney_test": "Mann-Whitney test", "one_way_anova": "one-way ANOVA",
                   "simple_linear_regression": "simple linear regression", "one_sample_ttest": "one-sample t-test",
                   "one_proportion_test_dataset": "z-test for a proportion", "paired_ttest": "paired t-test",
                   "wilcoxon_test": "Wilcoxon signed-rank test"}  # sent to the model only, never translated

HEAD = {"answer": "**Answer to your question**", "level": "**Starting level and target**",
        "results": "**What the data say about the possible causes**", "cause": "**Your explanation**",
        "limits": "**Limits**", "suggestions": "**How to continue**",
        "unused": "**Columns not used and methods not available here**",
        "define": "**Why the work stops before the calculations**"}

TEST_NAME = {"two_proportion_test_dataset": "test comparing the proportions of a pair of groups",
             "two_sample_ttest": "Welch t-test for a pair of independent samples (means)",
             "mann_whitney_test": "Mann-Whitney rank test", "one_way_anova": "analysis of variance by groups (means)",
             "simple_linear_regression": "simple linear regression",
             "one_sample_ttest": "t-test of the mean against the reference",
             "one_proportion_test_dataset": "test of the share against the reference",
             "paired_ttest": "t-test for paired data (mean of the differences)",
             "wilcoxon_test": "Wilcoxon signed-rank test for paired data"}

WHY = {  # 06 §5.2: the delivery always says which test was chosen and why
    "share_two_groups": "share of the event in a pair of groups",
    "mean_asked": "you asked for the mean",
    "median_asked": "you asked for the median",
    "groups_30": "you did not say mean or median and each group has at least 30 values",
    "groups_under_30": "you did not say mean or median and a group has fewer than 30 values",
    "outcomes_30": "each outcome of the measure has at least 30 values",
    "outcomes_under_30": "an outcome of the measure has fewer than 30 values",
    "three_groups": "more than a pair of groups",
    "regression": "numeric column",
    "regression_median": "numeric column; this test works on means, not on the typical value",
    "share_reference": "share of the event against your reference",
    "reference_30": "you did not say mean or median and there are at least 30 values",
    "pairs_30": "you did not say mean or median and there are at least 30 pairs",
    "pairs_under_30": "you did not say mean or median and there are fewer than 30 pairs",
}

OUTCOME = {  # full phrases, so that a translation cannot blur them
    "supported": "difference supported by the data",
    "contradicted": "the data contradict the expectation: the difference goes the other way",
    "not_confirmed": "difference observed, not confirmed by the test (this is not proof that there is no effect)",
}

NOT_POSSIBLE = {  # rules of 06 closed before any calculation
    "too_many_groups": "test not possible: too many groups (more than 10), group them first",
    "share_3_groups": "test not possible: share among more than a pair of groups",
    "median_3_groups": "test not possible: median among more than a pair of groups",
    "ranks_3_groups": "test not possible: a group has fewer than 30 values and you did not say mean or median, so "
                      "ranks would be needed, and ranks among more than a pair of groups are not available here",
    "few_events": "not possible: too few events per sample",
    "median_reference": "test not possible: median against a reference",
    "ranks_reference": "test not possible: fewer than 30 values and you did not say mean or median, so ranks would be "
                       "needed, and a rank test against a reference is not available here",
    "count_groups": "test not possible: comparisons of defect counts between groups are not available here",
    "count_numeric": "test not possible: defect counts against a numeric column are not available here",
    "count_reference": "test not possible: a defect count against a reference is not available here",
    "variability": "test not possible: comparisons of variability are not available here",
    "variability_causes": "test not possible: the tests available compare locations, not variability",
    "pairs_difference": "test not possible: no tool receives the difference between before and after as a column",
    "exposure": "not possible: the c chart needs the same exposure for every unit",
    "rare_counts": "not possible: with so few defects per unit a defect alone is beyond the upper limit by "
                   "construction",
    "stream_ties": "not possible: within a value of the column of the parallel processes the time order repeats an "
                   "instant",
}
_COUNTS = "comparisons of defect counts (between groups, against a column or a reference)"
_VARIANCES = "test comparing a pair of variances (F test)"
MISSING_METHOD = {"share_3_groups": "chi-square test (share among more than a pair of groups)",
                  "median_3_groups": "rank test for several groups", "ranks_3_groups": "rank test for several groups",
                  "median_reference": "sign test (median against a reference)",
                  "ranks_reference": "sign test (median against a reference)", "count_groups": _COUNTS,
                  "count_numeric": _COUNTS, "count_reference": _COUNTS, "variability": _VARIANCES,
                  "variability_causes": _VARIANCES, "rare_counts": "charts for rare events"}

WHAT = {  # the numbers of a test line, before «Test:»
    "share": "share of rows with {event}: {groups}",
    "share_group": "{g} {share} ({x} of {n})",
    "difference": "; difference {diff} percentage points",
    "location_difference": "; difference {diff}",
    "location": "{stat} of `{y}`: {groups}",
    "location_group": "{g} {v} ({n} values)",
    "yes_no_x": "{stat} of `{col}` {a} in the rows with {event}, {b} in the other rows ({na} and {nb} values){diff}; a "
                "test of association between `{col}` and the measure",
    "regression": "slope {slope} of `{y}` per unit of `{col}`{interval}, R² {r2}",
    "reference": "mean of `{y}` {v}{interval} ({n} values), reference {ref}; difference {diff}",
    "share_reference": "share of rows with {event} {share} ({x} of {n}){interval}, reference {ref}; difference {diff} "
                       "percentage points",
    "pairs": "{n} pairs: mean of `{before}` {mb}, of `{after}` {ma}; mean difference after minus before {diff}",
    "interval": ", 95% interval from {lo} to {hi}",  # after the estimate (course 03a §§4.2, 5.4, 7.3; 03b §5.3)
    "no_interval.ranks": "; the rank test gives no interval for this difference",
    "no_interval.few_values": ", 95% interval not computed: fewer than 30 values",
    "no_interval.capability": "The uncertainty of Ppk is not computed: the method is not available here.",
    "no_interval.median": "(95% interval of the median not computed: the method is not available here)",
    "pairs_ranks": "{n} pairs: median difference after minus before {diff}",
    # the residuals of a regression, as the tool reads them (`residual_bend`, `residual_fan`)
    "residuals.bend": "`{col}`, a bend: a straight line does not follow the data",
    "residuals.fan": "`{col}`, a fan: their spread changes along the fitted values",
    "residuals.bend_fan": "`{col}`, a bend and a fan: a straight line does not follow the data and their spread "
                          "changes along the fitted values",
    "residuals.fine": "`{col}`, no bend and no fan",
    "residuals.unread": "`{col}`, not read (fewer than 20 values or fewer than 5 distinct fitted values)",
    "std_group": "{g} standard deviation {v} ({n} values)",
    "spec_lower": "lower limit {v}", "spec_upper": "upper limit {v}", "spec_from": "(from `{col}`)",
    "tukey_pair": "`{b}` minus `{a}` {diff}{interval} (adjusted {p})",
}

LINES = {
    "test": "`{col}`: {what}. Test: {test}, bilateral, because {why}; {p}, threshold {thr}. Outcome: {outcome}.",
    "rank_note": "The rank test compares ranks, not necessarily medians. It comes from the application, not from the "
                 "course material.",
    "no_comparison": "You did not ask for a specific comparison: the results below answer what the data say about the "
                     "possible causes.",
    "level.share": "Starting level: share of rows with {event} = {share} ({x} of {n} rows){interval}.",
    "share_method": "The interval of the share (Wilson method) comes from the application, not from the course "
                    "material.",
    "level.numeric": "Starting level of `{y}`: mean {mean}{interval}; median {median}, standard deviation {std}, {n} "
                     "values.",
    "level.after": "Level after: mean of `{y}` {mean}{interval}; median {median}, standard deviation {std}, {n} "
                   "values.",
    "target":"Target: «{target}».",
    "target.none": "Target: to be agreed.",
    "threshold": "Threshold for the possible causes: 5% divided by the {k} tests run on them = {thr} (Bonferroni "
                 "correction). Your comparison is read at 5% because it was decided before looking at the data.",
    "threshold.between": "{cols}: p-value below 5% but above {thr}: with {k} tests a value like this can come from "
                         "chance, so the difference is observed, not confirmed.",
    "app_method": "The test for paired data comes from the application, not from the course material.",
    "tukey": "`{col}`, pairs of groups that differ at the threshold {thr} in the pairwise comparisons of the same "
             "analysis of variance (Tukey method): {pairs}.",
    "tukey.none": "`{col}`: no pair of groups differs at the threshold {thr} in the pairwise comparisons (Tukey "
                  "method).",
    "tukey_note": "The pairwise comparisons (Tukey method) come from the application, not from the course material.",
    "toward_value": "Your goal is to stay at a value: the test says that the groups of `{col}` differ, not which group "
                    "is further from the value. To know whether `{group}` is worse, compare the values of the groups "
                    "above with the value you want to reach.",
    "direction_unsaid": "You did not say whether a higher or a lower value is better: the test says that the groups "
                        "of `{col}` differ, not whether `{group}` is worse. To know it, read the values of the groups "
                        "above with the direction that matters to you.",
    "ranks_direction": "The rank test finds a difference on `{col}`, but the medians written above do not show which "
                       "way it goes: the outcome does not say whether your expectation is confirmed or contradicted.",
    "pairs.discarded": "Pairs: {n} complete; {k} rows with a value missing left out of level, exploration and test.",
    "pairs.scatter": "In the scatter plot `{before}` is on the horizontal axis and `{after}` on the vertical axis: "
                     "points below the diagonal are elements whose value went down. The diagonal of no change is not "
                     "drawn; the line drawn is a trend line.",
    "pairs.causes": "The possible causes are explored on `{col}` of the complete pairs and not tested on the "
                    "difference: no tool receives the difference as a column.",
    "not_possible": "`{col}`: {reason}.",
    "refused": "`{col}`: not possible, the application refused the calculation: {reason}",
    "share_limit": "More events in a group does not mean more risk unless you know how many units that group "
                   "produced: the shares above always come with their number of units.",
    "pareto": "Order of attention by `{col}` (only rows with the event): {top}. It is an order of attention, not a "
              "verified cause.",
    "pareto.defects": "Order of attention by `{col}` (defects only, without the rows that record no defect): {top}. "
                      "It is an order of attention, not a verified cause.",
    "cause.status": "Your explanation «{text}», test on `{col}`: {status}.",
    "cause.not_possible": "Your explanation «{text}»: the test on `{col}` was not possible: {reason}.",
    "cause.untestable": "Your explanation «{text}»: not testable with these data; it would need a column that records "
                        "it together with the measure.",
    "solution": "You proposed a solution («{text}»): an improvement project starts from the problem, described as an "
                "effect that can be measured, not from the solution.",
    "solution.define": "Go back to the effect and to the need that the solution should serve.",
    "solution.verify": "The solution stays a proposal to be verified with data: the cause it should remove is verified "
                       "first; then, in Improve, the solution is tried on a small scale, with the same measure, before "
                       "it is adopted.",
    "fixed_cause": "From data collected without an experiment, a supported difference says that the column is "
                   "associated with the effect; it does not prove that it is the cause, because several "
                   "conditions can change between the groups.",
    "unverified": "The measurement system has not been verified: the comparisons rest on a measure whose reliability "
                  "is unknown.",
    "no_order": "No time order was confirmed: the level is a description and nothing can be said about stability.",
    "order_unconfirmed": "The time order is not confirmed: {cols} hold dates, but you did not confirm that they give "
                         "the true order of the rows; the level is a description and nothing can be said about "
                         "stability.",
    "pchart": "Control chart (p chart): samples = {label} of `{order}` ({n} samples, on average {ev} events per "
              "sample); {viol} samples outside the limits.",
    "pchart.discarded": "Samples by {label} (`{col}`) discarded: on average {ev} events per sample and {n} samples "
                        "(at least 5 events per sample and 20 samples are needed).",
    "pchart.mix": "Each sample combines {mix}: a point outside the limits can also come from a change in this mix, "
                  "not only from the process.",
    "pchart.none": "Control chart not possible: too few events per sample with every sample tried.",
    "time_refused": "Chart over time of `{col}` not possible: {reason}",
    "chart.np": "Chart over time of `{col}`: {reason}.",
    "imr": "Individuals chart of `{col}` ({n} values): {viol} signals (points beyond the limits or patterns).",
    "xbar": "Subgroup chart (X-bar R) of `{col}` ({n} subgroups): {viol} signals (points beyond the limits or "
            "patterns).",
    "cchart": "c chart of `{col}` ({n} units): centre line {c} defects per unit; {k} points beyond the limits.",
    "cchart.runs": "Runs on the same side of the centre line are not read: with few defects the counts do not fall "
                   "above and below the centre with the same chance.",
    "capability": "Capability against the specification limits ({limits}): Ppk {ppk}, computed with the overall "
                  "standard deviation of the values; {out} of {n} values outside the limits.",
    "normal.yes": "Normality check (Anderson-Darling, 5%): the distribution is compatible with the normal model.",
    "normal.no": "Normality check (Anderson-Darling, 5%): the distribution is not compatible with the normal model: "
                 "the capability index is indicative.",
    # stability next to the capability (02 §2: stability and capability are separate questions), from the charts
    "stability.no_order": "Stability not verified: without a confirmed time order there is no chart over time, so the "
                          "capability index describes these values, not a process known to be stable.",
    "stability.no_chart": "Stability not verified: the chart over time was not possible (the reason is above), so the "
                          "capability index describes these values, not a process known to be stable.",
    "stability.signals": "Stability: the charts over time above show signals, so the process was not stable in the "
                         "period of the data: the capability index describes these values and does not forecast the "
                         "process.",
    "stability.none": "Stability: the charts over time show no signal, so the process looks stable in the period of "
                      "the data and the capability index describes it.",
    "stability.partial": "Stability verified only in part: the charts over time that were possible show no signal; the "
                         "others were not possible (the reasons are above).",
    "change": "Change during the period of the data, in your words: «{text}».",
    "unused": "Columns of the file not used: {k} ({cols}).",
    "unused.none": "Every column of the file was used.",
    "methods": "Methods that would have served and the application does not have: {methods}.",
    "interaction": "Analyses of several columns together are not in this version: an average by a column can hide "
                   "an effect of another column.",
    "stop.no_values": "The measure `{y}` takes the same value in every row: the share cannot be computed (no denominator). The work "
                      "stops in Measure.",
    "stop.inadequate": "You judged the measure inadequate: numbers you consider unreliable are not delivered. The work "
                       "stops in Measure, after the data profile.",
    "stop.pairs_rows": "You said that before and after are on different rows: the pairs cannot be formed on the same "
                       "row. The work stops in Measure, after the data profile.",
}

SUGGEST = {  # tables «Fine del lavoro» of 06 §§3-5 and 6.2
    "vague_effect": "The effect is vague, or the measure is missing: describe it with what, who, where, when, how much, "
                    "how often, and what does not happen in similar conditions.",
    "missing_population": "Who or what the rows are, and the period, are missing in your words: describe the process, "
                          "the units and the period.",
    "how_to_measure": "How to measure the effect is not known: go from the need to the requirement to the measure, and "
                      "distinguish the measure of the result from the measures of the activities.",
    "no_values": "The measure does not represent the need, or the denominator is missing: go back to the definition of "
                 "the problem and of the measure, and record also the units without the event.",
    "unverified": "The measure is inadequate or not verified: verify the measurement system before trusting the "
                  "comparisons; the study is not available here and must be done elsewhere.",
    "inadequate": "The measure is inadequate: verify the measurement system; if the problem concerns a part, exclude "
                  "or correct that part and start a new assessment.",
    "order_unconfirmed": "The time order is not confirmed: if {cols} give the order of production or of measurement, "
                         "start a new assessment and give that column the role of time order; otherwise record the "
                         "true order.",
    "no_order": "The time order is missing: record the order of production or of measurement; without it the level is "
                "a description and nothing can be said about stability.",
    "target_unknown": "The target is not known: agree it on the same measure and unit as the starting level; if a "
                      "better performance has already been shown, use it as a reference.",
    "few_events": "Too few events per sample for the p chart: collect more units per period or a longer period; charts "
                  "for rare events are not developed here.",
    "no_causes": "No possible cause column: record, together with the measure, the conditions that could distinguish "
                 "it, then resume from the exploration.",
    "not_possible": "Difference described, test not possible ({cols}): what the test lacks is written above; the "
                    "difference remains an observation.",
    "supported": "Difference supported, cause not proven ({cols}): say what is associated with what, which other "
                 "condition could explain the same evidence and which observation would distinguish them. Confirm the "
                 "difference on new data.",
    "not_confirmed": "Difference observed, not confirmed ({cols}): absence of evidence is not a null effect; look at the "
                     "width of the uncertainty and at the conditions not represented in the data, and collect more data "
                     "on these columns.",
    "contradicted": "Your comparison is contradicted: keep the result and resume the search from the other columns or "
                    "from another hypothesis.",
    "regression": "Relation with a numeric column ({cols}): do not use the model outside the observed range or on "
                  "another population; judge the practical use of the slope before deciding. What the residuals "
                  "show: {residuals}.",
    "pareto": "Priority only (Pareto): it is an order of attention, not a verified cause; check first the category at "
              "the top.",
    "confounding": "{cols}: also associated with the measure; if the groups of your comparison differ in these "
                   "columns, they can explain part of the difference.",
    "trial": "Small trial for `{col}` (a column you can change), as a precise experimental question for Improve: "
             "(1) why it could work: the association found above, which is not a proven cause; (2) where to try it "
             "and in which conditions: a decision of the team; (3) the comparison: same measure, same unit, same "
             "definition as the starting level; (4) the external conditions to record during the trial; (5) the "
             "unwanted effects to watch; (6) what would lead to extend, change or repeat the trial: thresholds to be "
             "agreed by the team.",
    "pairs_rows": "Pairs on different rows: arrange the data with a row per element, a column for before and a "
                  "column for after, "
                  "and start a new assessment.",
    "inadequate_part": "The measure is inadequate for a part («{text}»): exclude or correct that part and start a new "
                       "assessment.",
    "nonnormal": "The distribution is not compatible with normal capability: declare the limit; the path with a data "
                 "transformation is not available here.",
    "change": "A change happened during the period of the data: record its date and keep separate the observations "
              "before and after.",
    "rare_counts": "Too few defects per unit for the c chart: count the defects on larger units or longer periods; "
                   "charts for rare events are not developed here.",
}

METHOD = {
    "attribute_agreement": "attribute agreement study (measurement system for a yes/no measure)",
    "gage_rr": "measurement system study (Gage R&R)",
    "logistic": "logistic regression (a yes/no measure and several conditions together)",
    "rare_events": "charts for rare events",
    "runs": "runs test on the chart over time",
    "transformation": "capability with a data transformation",
}

MODEL_INSTRUCTION = (
    "You write two parts of the delivery of an improvement project. The next message gives the person's messages and "
    "a table of the results computed by the application, one row per item, in separate fields: column, tool, groups "
    "with their numbers, p-value, threshold, whether the test confirms the difference; every value is a number, true "
    "or false, a name from the file or the person's words. Return `answer`: two to four sentences that answer the "
    "person's question with the numbers of the table only; if the table has no result for the question, say why the "
    "work could not answer it. Return `hypotheses`: one for every row where the test confirms the difference, from the "
    "smallest p-value, each with `column` (the column of that row, exactly), `mechanism` (what could produce the "
    "difference), `alternative` (what else could produce the same evidence) and `observation` (which observation "
    "would distinguish them); each field is one full sentence. Never say that a column is the proven cause. If a row "
    "says that which group is worse is not read by the test, do not write whether the group the person expected to be "
    "worse is better or worse: write only that the groups differ, with their numbers. Write about the results in "
    "words, without copying the names of the table's fields; when a test is not possible, the application writes the "
    "reason below your answer. Compare a value with the person's target only through its interval in the table: when "
    "the target lies inside the interval, say that the data do not tell whether the target is reached; when a value "
    "has no interval, report the value without saying whether it is above or below the target.\n\n"
    + LANGUAGE_POLICY
)

# --- the interview (09 §§3-4): the instructions of its calls, and the reasons of the roles Python proposes ----------
ROLE_REASON = {"identifier": "A different value in every row: proposed by the application as an identifier.",
               "not_used": "The same value in every row: proposed by the application as not to be used.",
               "missing": "No valid role was proposed: not to be used until you choose a role."}

ROLES_MEANING = (
    "Roles of the columns: `measure` (the column that represents the effect), `cause` (a condition that could explain "
    "the problem), `part_of_measure` (a column the measure is computed from, or that follows from it), `defect_type` "
    "(a category of what went wrong), `order` (the true sequence of the observations), `subgroup` (it groups "
    "observations taken together), `identifier`, `not_used`.")

INTERVIEW_ASK = (
    "You open the interview of an improvement project on the person's data file. The next message gives, as JSON, the "
    "person's first message (`message`), the profile of the file (`profile`) and the columns of the file with type, "
    "distinct values and missing values (`columns`).\n\n"
    "The project sheet has these items: the effect observed (in the person's words, without cause or solution); the "
    "process, the units concerned and the period; the measure (the column that represents the effect: numeric, "
    "yes/no with the value that counts, or a number of defects per unit; and whether higher or lower is better, or a "
    "value to reach); the magnitude that matters (mean, median, share or variability; “I do not know” is accepted "
    "between mean and median); the numeric target, if known; the comparison the person wants, if any (the column, a "
    "pair of groups or all its groups, which group they expect to be worse; or a reference value; or the same "
    "elements measured before and after). Ask also the facts that only the person can give: whether a "
    "column gives the true time order of the rows; subgroups of units taken together; whether the exposure is "
    "constant; how the measure is taken and whether the measurement system was ever verified, for all the data or "
    "for a part; the value of a defect type column that means no defect, if there is such a column; specification "
    "limits, only for a numeric measure; for elements measured before and after, whether before and after are "
    "columns of the same row or on different rows; whether something changed in the process during the period of "
    "the data.\n\n"
    "Return `language` (the BCP 47 tag of the language of the first message; column names, data values and quotes do "
    "not count); `questions`: the list of the questions, at most 15, each shown to the person in its own box: a "
    "question per item, on a topic of its own, without numbering, written directly in the person's language, asking only "
    "what the first message does not already say; `roles`: for every column, `column`, `role`, `reason` (a short "
    "line), `modifiable` (whether the person could change this condition in the process) and `reading` (`groups` or "
    "`numeric` for a numeric possible cause with at most 10 distinct values, otherwise empty).\n\n"
    + ROLES_MEANING + "\n\n"
    "Situations, as examples of judgement (they are not sentences to copy):\n"
    "- the first message already gives the column, the direction and the target: do not ask for them again; ask "
    "only what is missing;\n"
    "- an invoice file with the total amount and the amount of each line item: when the total is the measure, the "
    "line items are `part_of_measure`, not possible causes;\n"
    "- a column with the date and time of each record: `order`, as a proposal the person confirms;\n"
    "- a batch code shared by the units sampled together: `subgroup`, never a possible cause;\n"
    "- the supplier, the machine or the room temperature recorded with each unit: `cause`;\n"
    "- a column naming the kind of customer complaint: `defect_type`.\n"
    "Propose `measure` only for a column the person names or describes as what counts: the measure is the person's "
    "choice, never yours. For the same reason, in the questions never suggest a column as the measure: ask which "
    "column represents the effect.\n\n"
    + LANGUAGE_POLICY
)

INTERVIEW_FILL = (
    "You fill the sheet of an improvement project from the person's answers. The next message gives, as JSON, the "
    "person's first message (`message`), each question that was asked with the person's answer in its box "
    "(`answers`; an answer can be empty), the person's free note (`note`; it can answer any question) and the columns "
    "with the proposed roles (`columns`).\n\n"
    "Every field that holds the person's words is a passage copied exactly from the first message, from an answer or "
    "from the note, without changing, translating or completing it; never from a question, and never joining the "
    "answers of different boxes. A fact the person gives in the answer to another question or in the note belongs to its field all the "
    "same. When the person did not say it, leave the field empty. The application checks every passage and empties a "
    "field whose words are not in the person's first message, answers or note, together with the fields that depend "
    "on it.\n"
    "- `effect`, `population`: the person's words for the effect and for the process, units and period.\n"
    "- `measure_col` with `measure_quote` (the words that name or describe that column): only a column the person "
    "indicates, never your choice; `measure_type` (`count` for a number of defects per unit) with `exposure_quote` "
    "(the words saying that every unit has the same exposure: same size, same surface, same period; or empty); "
    "`event` (for a yes/no measure, the value that counts, written as in the column); `direction` (`lower`, `higher` "
    "or `toward` a value to reach; `unsaid` when the person does not say which is better) with `direction_quote` (the "
    "words from which the direction follows; the words of the effect count when they say it); `magnitude` (`share` for a yes/no measure; `variability` when the person asks how "
    "much the measure varies; `unsaid` when the person leaves it open) with `magnitude_quote` (the words that ask for "
    "the mean, the median or the variability).\n"
    "- `target`: the person's words with the target, or empty.\n"
    "- `comparison_col`, `worse_group`, `other_group` (values written as in the column) and `comparison_quote`: only "
    "when the person asks for a comparison; for all the groups of a column leave `other_group` empty, and "
    "`worse_group` too when no group is expected to be worse.\n"
    "- `reference_value` with `reference_quote`: a number the person wrote as the value to compare the measure with, "
    "and their words that hold that number; "
    "`expected_side`: `above` or `below`, where the person expects the measure to be against it, otherwise empty.\n"
    "- `spec_lower`, `spec_upper`: limits the person wrote as numbers; when the person says that the limits are in "
    "the file, `spec_lower_col`, `spec_upper_col`: columns with the same numeric value in every row; `spec_quote`: "
    "their words, which hold the numbers they wrote. "
    "Only for a numeric measure.\n"
    "- `no_defect_col`, `no_defect_value`, `no_defect_quote`: the value of a defect type column that means no "
    "defect, written as in the column.\n"
    "- `long_pairs`: the person's words saying that before and after are on different rows; `inadequate_part`: the "
    "person's words saying that the measure is wrong only for a part of the data; `change`: the person's words on a "
    "change in the process during the period of the data, only when it is not the comparison they ask for.\n"
    "- `stream_col` with `stream_reason` (a short line): the column whose values are processes running side by side "
    "(lines, machines, people), when the rows of the time order belong to them; each date or numeric column carries "
    "how many rows share their value with another row. Empty when all the rows form a process.\n"
    "- `order_col` with `order_quote`: only when the person says that this column is the true order.\n"
    "- `reliability` with `reliability_quote`. `not_verified` is the usual value: the person says nothing about how "
    "the measure is taken, does not know, says that it was never checked, or the data simply come from a system; then "
    "leave `reliability_quote` empty or copy those words. `adequate` only when the person says that the measure was "
    "checked or that it is reliable. `inadequate` only when the person says that this measure is wrong or that they do "
    "not trust it: it stops the whole work, so a measure that was never checked is `not_verified`, not "
    "`inadequate`.\n"
    "- `cause_text`: the explanation the person gives, in their words; `cause_col`: the column of the file that "
    "records the condition the explanation blames, or empty when no column records it.\n"
    "- `solution`: the solution the person proposes, in their words, if any.\n"
    "- `paired_columns` with `paired_quote`: the before column and then the after column, when each row is the same "
    "element measured before and after.\n"
    "- `roles`: every column, with the role that follows from what the person said.\n"
    "`cause_text`, `solution`, `change`, `inadequate_part` and `long_pairs` hold statements of the person, never their "
    "questions or requests; an expectation about which group is worse belongs to the comparison, not to "
    "`cause_text`; a value missing for a part of the data is not a wrong measure.\n\n"
    + ROLES_MEANING + "\n\n"
    "Situations, as examples of judgement (they are not sentences to copy):\n"
    "- the person blames an old printer for the misprints and the file has a printer column: `cause_text` holds their "
    "words and `cause_col` is that column;\n"
    "- the person blames the new glue and no column records the glue: `cause_text` holds their words and `cause_col` "
    "is empty;\n"
    "- the rows are sorted by customer name: no `order_col`;\n"
    "- the gauge readings were never compared with a reference: `not_verified`, with those words; the readings are "
    "exported from the plant system and nobody knows how they are collected: `not_verified`; the sensor is "
    "calibrated every week: `adequate`; the person says that the counter skips readings and its totals cannot be "
    "trusted: `inadequate`.\n\n"
    + LANGUAGE_POLICY
)

# --- the page (10): readable item names, the partial delivery, the texts of the roles screen and of the chat --------
# Translated together, once per session and language (file 13, row 6); a name in backticks or in «» travels as a slot
# and comes back as it is (row 10). The progress line and the buttons stay in English, like the page.
ITEM = {"profile": "data profile", "level": "starting level of `{col}`", "level_after": "level after of `{col}`",
        "shape": "histogram of `{col}`",
        "p_chart": "p chart of `{col}`", "imr_chart": "individuals chart of `{col}`", "explore": "exploration of `{col}`",
        "pareto": "Pareto analysis of `{col}`", "time_line": "line over time of `{col}`",
        "comparison": "your comparison on `{col}`", "cause": "test on `{col}`", "boxplot_chart": "box plot of `{col}`",
        "scatter_chart": "scatter plot of `{col}`", "xbar_r_chart": "subgroup chart of `{col}`",
        "c_chart": "c chart of `{col}`", "normality": "normality check of `{col}`",
        "capability": "capability of `{col}`"}

PARTIAL = {
    "head": "**Work stopped by you**",
    "intro": "You stopped the work: it is finished for good and it does not resume. Below, what was done and what "
             "was not done.",
    "done.head": "**Items done**",
    "done": "{name}: done.",
    "not_possible": "{name}: {reason}.",
    "refused": "{name}: not possible, the application refused the calculation: {reason}.",
    "cause_test": "`{col}`: {test}, {p}.",
    "tests_not_read": "The tests on the possible causes are shown with their p-value and without an outcome: their "
                      "threshold depends on how many tests are run, and the work stopped first.",
    "not_done.head": "**Items not done**",
    "reset": "To start a new work, press «Reset assessment»: it starts again from the interview.",
}

ROLE_LABEL = {"measure": "Measure", "cause": "Possible cause", "part_of_measure": "Part of the measure",
              "defect_type": "Defect type", "order": "Time order", "subgroup": "Subgroup", "identifier": "Identifier",
              "not_used": "Not to be used"}
READING_LABEL = {"groups": "By groups", "numeric": "Numeric"}
TYPE_LABEL = {"numeric": "Number", "text": "Text", "date": "Date"}
HEADER = {"column": "Column", "type": "Type", "distinct": "Distinct values", "missing": "Missing values",
          "role": "Role", "modifiable": "Can be changed", "reading": "Reading", "reason": "Reason"}
CHOICE = {"measure_col": "Measure", "event": "Value that counts", "measure_type": "Type of measure",
          "exposure_constant": "Same exposure for every unit", "direction": "Direction of improvement",
          "magnitude": "Magnitude that matters", "reliability": "Reliability of the measure",
          "worse_group": "Group you expect to be worse", "other_group": "Group to compare it with",
          "expected_side": "Where you expect the measure against the reference",
          "no_defect": "Value that means no defect", "stream_col": "Column of the processes running side by side",
          "cause_col": "Column that records your explanation", "comparison_col": "Column of your comparison",
          "pair_before": "Column before (the same element measured again)", "pair_after": "Column after"}
OPTION = {True: "Yes", False: "No", "lower": "Lower is better", "higher": "Higher is better",
          "toward": "Toward a value",
          "mean": "Mean", "median": "Median", "unsaid": "Not said", "variability": "Variability",
          "numeric": "Measure", "count": "Number of defects per unit", "above": "Above the reference",
          "below": "Below the reference", "adequate": "Adequate", "not_verified": "Not verified",
          "inadequate": "Inadequate", None: "No column", "keep": "Keep", "remove": "Remove"}
KEEP = {"long_pairs": "Before and after on different rows", "inadequate_part": "Measure inadequate for a part",
        "change": "Change during the period of the data", "cause_text": "Your explanation",
        "solution": "Proposed solution"}  # the person's words the model put in the sheet: kept or removed in the box
WRITE = {"effect": "Effect, in your words",
         "population": "Process and units, in your words",  # the items the interview left empty: written in the box
         # the items the interview read and did not keep (correction 2 of file 15): written in the box
         "target": "Target, in your words", "cause_text": "Your explanation, in your words",
         "solution": "Proposed solution, in your words",
         "change": "Change during the period of the data, in your words",
         "long_pairs": "Before and after on different rows, in your words",
         "inadequate_part": "Part of the data where the measure is wrong, in your words",
         "reference": "Reference value: write the number", "spec_lower": "Lower specification limit: write the number",
         "spec_upper": "Upper specification limit: write the number"}
NOT_READ = {  # correction 2 of file 15: what the interview read in the model's proposal and did not keep
    "measure_col": "Measure", "direction": "Direction of improvement", "magnitude": "Magnitude that matters",
    "target": "Target", "comparison": "Your comparison", "pairs": "Before and after columns",
    "reference": "Reference value", "specs": "Specification limits", "order_col": "Time order column",
    "stream_col": "Column of the processes running side by side", "no_defect": "Value that means no defect",
    "reliability": "Reliability of the measure", "cause_text": "Your explanation",
    "cause_col": "Column that records your explanation", "solution": "Proposed solution",
    "change": "Change during the period of the data", "long_pairs": "Before and after on different rows",
    "inadequate_part": "Measure inadequate for a part"}

PAGE = {
    "questions": "Answer in the form below: a box for each question and a free note at the end, all optional, then "
                 "press «Submit answers». Under the form, the role proposed for each column: you can change it after "
                 "your answers.",
    "note": "Free note: anything else you want to add",
    "roles": "Check below what I understood and the role of each column, then press «Confirm columns».",
    "added": "I added to your table the columns {cols}, computed from `{order}`.",
    "numbered": "I added to your table the column `{col}`, which numbers the subgroups of `{source}` in time order.",
    "stopped": "You stopped the assessment before the work started: no calculation was made. To start again from the "
               "interview, press «Reset assessment».",
    "data_changed": "The data of the session changed before the delivery: the assessment is closed and nothing more is "
                    "computed. To start again from the interview, press «Reset assessment».",
    "box": "**What I understood**",
    "effect": "Effect: «{text}».",
    "effect.none": "Effect: not found in your words.",
    "population": "Process and units: «{text}».",
    "population.none": "Process and units: not found in your words.",
    "proposed": "Proposed, not found in your words: «{text}»",
    "not_chosen": "Not chosen yet",
    "not_read": "{label}: proposed «{text}», not read, because it is not in your words or not valid for this file.",
    "number": "Write a number in «{label}», or leave it empty: «Confirm columns» stays off until then.",
    "limits_order": "The lower limit must be below the upper limit: «Confirm columns» stays off until then.",
    "pairs_both": "Choose different columns for before and after, or neither: «Confirm columns» stays off until then.",
    "pairs_measure": "With before and after columns the measure is the before column: choose it as the measure, or "
                     "leave before and after empty: «Confirm columns» stays off until then.",
    "groups_worse": "Choose also the group you expect to be worse, or leave the other group empty to compare all the "
                    "groups: «Confirm columns» stays off until then.",
    "share": "Magnitude: the share of rows with the value that counts.",
    "comparison": "Your comparison: «{text}», on `{col}`.",
    "comparison.none": "You did not ask for a specific comparison.",
    "comparison.reference": "The comparison I read is with the reference value; the groups of `{col}` are read as a "
                            "possible cause, like the other columns, with the threshold of the causes.",
    "comparison.pairs": "The comparison I read is between before and after; the groups of `{col}` are read as a "
                        "possible cause, like the other columns, with the threshold of the causes.",
    "explanation": "Your explanation: «{text}».",
    "explanation.none": "You gave no explanation of your own.",
    "solution": "Proposed solution: «{text}».",
    "counter": "Possible causes: {k} (at most 30).",
    "over": "More than 30 possible causes: «Confirm columns» stays off until some columns change role.",
    "locked": "`{col}` keeps its role: the measure is chosen above and the column of your comparison is fixed by the "
              "interview.",
    "measure.fixed": "`{col}` cannot become the measure in the table: choose the measure above.",
    "measure.comparison": "`{col}` is the column of your comparison, so it cannot also be the measure: «Confirm "
                          "columns» stays off until you choose another measure.",
    "event": "Choose the value that counts for `{col}`: «Confirm columns» stays off until then.",
    "one_order": "Only a column can give the time order: «Confirm columns» stays off until the others change role.",
    "reading": "Choose how to read `{col}`, by groups or numeric: «Confirm columns» stays off until then.",
    "outside": "The columns could not be confirmed as they are: check the roles and the choices above, or press «Stop» "
               "to close the assessment.",
    "same_groups": "Choose different groups for your comparison: «Confirm columns» stays off until then.",
    "paired": "I added to your table the column `{col}`: the values of `{source}` only in the rows where `{other}` has "
              "a value, the complete pairs.",
    "defect": "I added to your table the column `{col}`: 1 where `{source}` records a defect, 0 otherwise.",
    "event_flag": "I added to your table the column `{col}`: 1 where `{source}` has the value that counts ({event}), 0 "
                  "where it has another value, empty where it has no value. The starting level is the share of 1 in "
                  "this column.",
    "stream": "I added to your table the columns {cols}: the values of `{source}` for each value of `{stream}`, empty "
              "elsewhere.",
    "pairs": "Paired measure on the same row: before `{before}`, after `{after}`.",
    "long_pairs": "Before and after on different rows: «{text}».",
    "reference": "Reference value: {v}.",
    "specs": "Specification limits: {limits}.",
    "inadequate_part": "Measure inadequate for a part: «{text}».",
    "change": "Change during the period of the data: «{text}».",
    "charts": "Charts over time: {k}, a chart for each value of `{col}`.",
    "stream_reason": "Why this column: {reason}",
    "stream.same": "The column of the processes running side by side cannot be the measure or the time order: "
                   "«Confirm columns» stays off until you choose another column.",
    "no_value": "No value",
    "all_rows": "No column: all the rows form a process",
    "shared": "In the time order column `{col}`, {k} rows of {n} share their value with another row.",
    # the line before «Confirm columns» when the work would stop (screen.stop_line): where, then a sentence per reason
    "stops.define": "If you confirm now, the work stops in Define, before any calculation.",
    "stops.measure": "If you confirm now, the work stops in Measure, after the data profile.",
    "why.vague_effect": "The effect is not found in your words, or the measure is missing: choose the measure above; "
                        "to describe the effect, press «Stop», then «Reset assessment».",
    "why.missing_population": "Who or what the rows are, and the period, are missing in your words: to describe "
                              "them, press «Stop», then «Reset assessment».",
    # the same reasons when the box shows the field to write the item in (screen.WRITES)
    "why.vague_effect.write": "The effect is not found in your words, or the measure is missing: choose the measure "
                              "above; describe the effect in «{label}».",
    "why.missing_population.write": "Who or what the rows are, and the period, are missing in your words: describe "
                                    "them in «{label}».",
    "why.how_to_measure": "The measure is missing: choose it above.",
    "why.no_values": "The measure takes the same value in every row: choose another measure above.",
    "why.pairs_rows": "You said that before and after are on different rows («{text}»): if they are on the same row, "
                      "choose «{remove}» in «{label}».",
    "why.inadequate": "You judged the measure inadequate: if it can be trusted, choose another value in «{label}».",
    "why.inadequate_part": "You said that the measure is inadequate for a part («{text}»): if that part must not stop "
                           "the work, choose «{remove}» in «{label}».",
}
PROGRESS = "Step {k} of {n} · {stage} · {name}"  # under the chat, in English like the buttons and the spinner
