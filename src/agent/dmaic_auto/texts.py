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
    # the lines written from the register (file 17, step B)
    "exploratory": "Exploratory: chosen after a result on the same column and the measure, it is a finding to confirm "
                   "on new data.",
    "no_interval.groups": "No interval is computed here for the values of separate groups.",
    "no_interval.changes": "No interval is computed here for these means: the method is not available here.",
    "missing": "`{col}` {n}", "missing.none": "none", "distinct": ", {k} distinct values",
    "change": "{where}at {at}: mean {before} before, {after} after, difference {diff} ({nb} and {na} points)",
    "change.group": "in `{g}` ", "point": "point {at}",
    "period.group": " in `{g}`",
    "method.full": "the full model",
    "method.forward": "forward selection (a column enters when its partial F test is below the threshold and every "
                      "VIF of the model stays below 5 with it)",
    "coefficient": "; coefficient {c}{interval}",
    "against": "; groups against `{ref}`: {groups}",
    "against_group": "`{g}` {c}{interval}",
    "in_model": ", {p} in the model",
    "p.none": "not computed",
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
    "threshold": "Threshold for the possible causes: 5% divided by the {k} tests run on columns, pairs of groups and "
                 "pairs of periods = {thr} (Bonferroni correction). Your comparison is read at 5% because it was "
                 "decided before looking at the data.",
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
    "interaction": "Interactions between columns are not examined in this version: an average by a column can hide "
                   "an effect of another column.",
    "stop.no_values": "The measure `{y}` takes the same value in every row: the share cannot be computed (no denominator). The work "
                      "stops in Measure.",
    "stop.inadequate": "You judged the measure inadequate: numbers you consider unreliable are not delivered. The work "
                       "stops in Measure, after the data profile.",
    "stop.pairs_rows": "You said that before and after are on different rows: the pairs cannot be formed on the same "
                       "row. The work stops in Measure, after the data profile.",
    # the lines written from the register (file 17, step B)
    "compare.open": "Your comparison was not done: the work ended before it.",
    "level.none": "Starting level: not estimated, the work ended before it.",
    "profile": "Data profile: {rows} rows, {cols} columns, {dup} duplicate rows; missing values: {missing}.",
    "usability": "Data check of `{col}`: {n} values, {missing} missing{distinct}.",
    "shape": "Histogram of `{col}` ({n} values): {peaks} peaks; {low} values below and {high} values above the "
             "outlier fences.",
    "explore.mean": "Exploration of `{col}`, mean of `{y}` by group: {groups}.",
    "explore.std": "Exploration of `{col}`, standard deviation of `{y}` by group: {groups}.",
    "explore.share": "Exploration of `{col}`, share of rows with {event} by group: {groups}.",
    "explore.outcomes": "Exploration of `{col}`, mean of `{col}` by value of `{y}`: {groups}.",
    "explore.correlation": "Exploration of `{col}`: correlation with `{y}` {r} ({n} values), a description of a "
                           "straight-line association; the test of the column gives the slope with its interval.",
    "time_line": "Line over time of `{y}` along `{x}` ({n} points).",
    "changes": "Changes of the mean in the {name}: {changes}.",
    "chart": "Chart drawn: {name}; it is shown with the results.",
    "action.refused": "{name}: not possible, the application refused the calculation: {reason}.",
    "period.split": "`{col}`: the rows of `{order}` before and after {at}{group}, split where a chart over time found "
                    "a change of the mean.",
    "multiple": "Analysis of several columns together (multiple linear regression) on {cols}, with {method}: each "
                "column is read with the partial F test of its terms at its own threshold {thr}, 5% divided by the "
                "candidate columns. The criterion is provisional and comes from the application, not from the course "
                "material; this analysis does not count among the tests that divide the threshold of the possible "
                "causes.",
    "multiple.holds": "`{col}`: holds in the model ({pa} alone, {pm} in the model){coef}.",
    "multiple.not_separable": "`{col}`: not separable from {others} ({pa} alone): its contribution cannot be isolated "
                              "from theirs in these data{reason}{coef}.",
    "multiple.no_additional_evidence": "`{col}`: no additional evidence demonstrated beyond the columns it was tested "
                                       "with: it passes alone ({pa}), its contribution beyond them is not "
                                       "demonstrated{reason}{coef}.",
    "multiple.not_tested": "`{col}`: not tested: the test was not run{reason}.",
    "multiple.does_not_hold": "`{col}`: does not hold, evidence insufficient at this threshold ({pa} alone{pm}){coef}; "
                              "this is not proof that it has no effect.",
    "multiple.not_estimable": "`{col}`: not estimable: the multiple regression refused it alone ({reason}).",
    "multiple.limit_full": "The full model was not fitted: the multiple regression fits at most {limit} columns per "
                           "model and there are {k} candidates.",
    "multiple.limit_stopped": "The selection stopped at {limit} columns, the most the multiple regression fits per "
                              "model: {cols} were not tested further.",
    "multiple.limits": "Limits of the method: a column left out of the model may still have an effect (these data do "
                       "not show that it has none); columns "
                       "that matter only together can stay out; each model uses the rows complete for its columns.",
    "diagnostics": "Diagnostics of the {name}: {parts}.",
    "not_examined": "Possible causes not examined: {cols}. The work did not look at them, so the data say nothing here "
                    "about their effect: not examined does not mean no effect.",
    "cause.not_examined": "Your explanation «{text}»: `{col}`, the column that records it, was not examined in this "
                          "work, so the data say nothing on it here.",
    "cause.examined": "Your explanation «{text}»: `{col}` was examined without a test of its own; what the data say "
                      "on it is in the results above.",
    # the partial delivery (file 18, part 3): the work ended before the column of the explanation was examined
    "cause.stopped": "Your explanation «{text}»: the work stopped before `{col}`, the column that records it, was "
                     "examined, so the data say nothing on it here.",
    "cause.measure_stops": "Your explanation «{text}»: not verified, because the measure stops the work (the reason is "
                           "above).",
}

DIAG = {  # the parts of a line of «Examine the diagnostics», from the tool's own reading (file 17, decision 7 of §4)
    "residuals.bend": "the residuals show a bend: a straight line does not follow the data",
    "residuals.fan": "the residuals fan out: their spread changes along the fitted values",
    "residuals.bend_fan": "the residuals show a bend and fan out: a straight line does not follow the data and their "
                          "spread changes along the fitted values",
    "residuals.fine": "the residuals show no bend and no fan",
    "residuals.unread": "the residuals are not read (fewer than 20 values or fewer than 5 distinct fitted values)",
    "far": "{n2} residuals beyond 2 residual standard deviations, {n3} beyond 3",
    "vif": "VIF, an index of how much the columns overlap (not an estimate of an effect): {terms}",
    "groups": "standard deviations of the groups: {groups} (no interval is computed here for these standard "
              "deviations)",
    "ratio": "the largest standard deviation is {ratio} times the smallest",
    "levene.yes": "the spreads differ at 5% (Levene test of the tool, {p})",
    "levene.no": "the spreads do not differ at 5% (Levene test of the tool, {p})",
}

PATH = {  # «How the work went» (file 17, step B): a line per choice of the model, then how the work ended
    "head": "**How the work went**",
    "choice": "Choice {k}, {stage}: {what}.",
    "run": "actions: {items}",
    "item": "{name} ({state})",
    "state.done": "done", "state.not_possible": "closed without a calculation",
    "state.refused": "refused by the application's checks", "state.not_run": "not run",
    "decision.advance": "advance to the next stage", "decision.close": "close the work",
    "decision.deliver": "deliver the conclusions",
    "refused": "refused by the application, because {reason}",
    "unreadable": "the answer could not be read",
    "ending.delivered": "The work ended with the delivery of the conclusions.",
    "ending.closed": "The work was closed in {stage} by the choice of the model; its reason, when given, is written "
                     "under its choice above.",
    "ending.define": "The work was closed in Define by the application: the effect, the units or the measure are "
                     "missing in your words, so no calculation was made.",
    "ending.technical": "The work stopped at a technical limit: the {budget} choices the application allows were used "
                        "before the conclusion.",
    "ending.stopped": "You stopped the work.",
    "ending.refusals": "The work stopped because the application refused the choices of the model several times in a "
                       "row.",
    "ending.unavailable": "The work stopped because the model did not answer, or its answer could not be read.",
    "counts": "Choices made: {used} of {budget}; actions done: {actions}; calculations: {calculations}.",
}
PATH_REFUSED = {  # why the application refused a choice, as the person reads it (`REFUSED` is for the model)
    "count": "the number of actions was outside what a choice admits",
    "form": "an action had no name, or a field had a form the application does not admit",
    "decision": "a decision must be chosen alone and without actions",
    "not_in_menu": "an action was not available at that stage",
    "parameters": "an action had parameters the application does not admit",
    "done": "an action had already been done on the same data",
    "covered": "an action was already covered by another action",
    "ambiguous": "an action matched more than an option of the menu",
    "repeated": "the same calculation was chosen again in the same choice",
    "last": "the last choice admits only a decision",
    "comparison_open": "your comparison could still be done",
    "no_run": "a calculation was asked when none was available",
    "texts": "an action was missing its question or its motive",
    "reason": "a decision was missing its reason",
    "reason_with_run": "a choice of actions also carried a reason, which it does not admit",
    "unreadable": "the answer could not be read",
    "unavailable": "the model did not answer"}
MODEL_ENDING = {"delivered": "delivered", "closed": "closed by the choice of the model",
                "define": "closed in Define by the application", "technical": "technical stop",
                "stopped": "stopped by the person", "refusals": "stopped after refused choices",
                "unavailable": "stopped: model not available"}  # the model's table only, never translated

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
    "technical": "The work reached the limit of choices the application allows before its conclusion: what is still "
                 "open is written above; to address it, start a new assessment with a narrower question.",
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
    "has no interval, report the value without saying whether it is above or below the target. A row marked "
    "exploratory was chosen after a result on the same column and measure: present it as a finding to confirm on new "
    "data. A column read as not separable from another: say that these data do not separate their effects. When the "
    "person's comparison was not done, possible causes were not examined, or the work ended before its conclusion, say "
    "so plainly and answer only what the table shows.\n\n"
    + LANGUAGE_POLICY
)

# --- the interview (09 §§3-4): the instructions of its calls, and the reasons of the roles Python proposes ----------
ROLE_REASON = {"identifier": "A different value in every row: proposed by the application as an identifier.",
               "not_used": "The same value in every row: proposed by the application as not to be used.",
               "missing": "No valid role was proposed: not to be used until you choose a role."}

ROLES_MEANING = (
    "Roles of the columns: `measure` (the column that represents the effect), `cause` (a condition to examine: a "
    "condition recorded with each row that could go with the problem, such as a line, a shift, a supplier, an operator, "
    "a temperature), `part_of_measure` (a column the measure is computed from, or that follows from it), `defect_type` "
    "(a category of what went wrong), `order` (the true sequence of the observations), `subgroup` (a rational "
    "subgroup only: a code shared by the few samples taken together at the same moment, such as a sample number, for a "
    "chart of the means of small groups; a line, a shift or a supplier is a condition to examine, never a subgroup), "
    "`identifier`, `not_used`.")

INTERVIEW_ASK = (
    "You are opening a Statistical Assessment. Read the person’s entire `message` together with the dataset "
    "`profile` and `columns` before drafting any questions.\n\n"
    "**Establish what is already clear.** Identify the observed problem, who or what it affects, the process and "
    "units in scope, the outcome that matters and how it is represented in the data. Identify any applicable "
    "requirement and what the person wants to learn, decide or improve. Use these elements to understand the "
    "request. An item left unspecified calls for a question only when it matters to this assessment.\n\n"
    "**Use the evidence already available.** When the person describes an outcome in everyday language and a "
    "column clearly matches, propose that column as the measure. When the file suggests a requirement or a "
    "process meaning, you may state what you found and ask for confirmation if a different interpretation would "
    "change the assessment. Quote values only when they are visible in the inputs. Keep a nominal value, a "
    "specification limit and an improvement target distinct.\n\n"
    "**Ask only for missing facts the person can supply.** Ask when the answer would change the definition of the "
    "problem, the measure, the scope, the applicable requirement or what can reasonably be concluded. You may ask "
    "in advance how observations were selected, what a code or timestamp means, how measurements were taken or "
    "checked, or whether a known process change occurred, when that fact matters here. An unknown fact may remain "
    "open.\n\n"
    "**Leave analytical questions to Kachi.** For each proposed interview question, ask yourself: *Could someone "
    "who knows the process answer this from their experience or documentation? Would the answer change how I "
    "proceed?* Include it only if both answers are yes. Questions about what the data show — how large a "
    "deviation is, which group performs worse, which factors are associated with the outcome — are for Kachi to "
    "investigate. Keep them out of the interview form. Never ask which conditions or causes could explain the "
    "problem: Kachi examines every condition recorded in the file. Preserve any comparison the person explicitly "
    "requests and treat any explanation they offer as a hypothesis to verify.\n\n"
    "**These items are proposed, not asked, when you understand them.** The measure (the column to measure), the "
    "requirement (for a measure in numbers a target value and specification limits; for a measure by categories the "
    "desired value), the column of the time order of the rows, and the column of processes running side by side. The "
    "next step proposes them from the message and the data, and the person confirms them in a box: ask about an item "
    "only when neither the message nor the data let you understand it and the answer would change the "
    "assessment.\n\n"
    "**Return the existing structured response.** Write `questions` in the person’s language, with a clear "
    "purpose for each question and at most 15 items. If the message and file suffice, return `questions: []`. "
    "Always return `language` and a proposed `role` for every column in `roles`, including when `questions` is "
    "empty. Use the supplied role definitions and response language policy.\n\n"
    + ROLES_MEANING + "\n\n"
    + LANGUAGE_POLICY
)

INTERVIEW_FILL = (
    "You fill the Statistical Assessment sheet from the person's first message and answers. The next message gives, as JSON, the "
    "person's first message (`message`), each question that was asked with the person's answer in its numbered box "
    "(`answers`; an answer can be empty), the person's free note (`note`; it can answer any question) and the columns "
    "with the proposed roles (`columns`).\n\n"
    "When changed_boxes and note_changed are present, interpret only the changed answers or note. Use the other "
    "answers and previous Define as context for keeping the choices that still apply.\n\n"
    "Optionally propose project_question in the person's language. Make it a neutral question about the observable "
    "effect and how to measure it. Keep the interpretation of an unknown column open. Treat a suggested solution "
    "or cause as a hypothesis. Leave this field empty when there is no useful reformulation.\n\n"
    "Read each answer with its question to interpret a short reply. The question identifies what the reply refers to. "
    "It supplies no evidence of its own. Keep the person's whole purpose in view when interpreting each reply. "
    "Every field that holds the person's words is a passage copied exactly from the first message, from an answer or "
    "from the note, without changing, translating or completing it; never from a question, and never joining the "
    "answers of different boxes. A fact the person gives in the answer to another question or in the note belongs to its field all the "
    "same. When the person did not say it, leave the field empty. The application checks every passage and empties a "
    "field whose words are not in the person's first message, answers or note, together with the fields that depend "
    "on it.\n"
    "- `effect`, `population`: the person's words for what they observed and for the process, units and period. "
    "Keep a desired improvement, suspected explanation or requested analysis distinct from the observed effect.\n"
    "- `measure_col`: the column that represents the effect the person describes. Propose it when you understand it "
    "from the message, the answers and the columns, also when the person did not name the column; the person confirms "
    "it. `measure_quote`: the person's words it comes from, or empty; `measure_type` (`count` for a number of defects per unit) with `exposure_quote` "
    "(the words saying that every unit has the same exposure: same size, same surface, same period; or empty); "
    "`event` (for a yes/no measure, the value that counts, written as in the column); `direction` (`lower`, `higher` "
    "or `toward` a value to reach; `unsaid` when the person does not say which is better) with `direction_quote` (the "
    "words from which the direction follows; the words of the effect count when they say it); `magnitude` (`share` for a yes/no measure; `variability` when the person asks how "
    "much the measure varies; `unsaid` when the person leaves it open) with `magnitude_quote` (the words that ask for "
    "the mean, the median or the variability).\n"
    "- `target`: copy the target the person gives. Leave it empty when unknown, undecided or unstated.\n"
    "- `comparison_col`, `worse_group`, `other_group` (values written as in the column) and `comparison_quote`: only "
    "when the person explicitly asks for a comparison. Keep it even when prompted by a suspicion. For all the "
    "groups of a column leave `other_group` empty, and `worse_group` too when no group is expected to be worse. "
    "Delegating the choice of comparison or method leaves the practical question in place and supplies no specific "
    "comparison to record.\n"
    "- `reference_value` with `reference_quote`: the target value of the measure, a number the person wrote (a "
    "nominal value, a value to reach or to compare the measure with), and their words that hold it; "
    "`expected_side`: `above` or `below`, where the person expects the measure to be against it, otherwise empty.\n"
    "- `spec_lower`, `spec_upper`: specification limits the person wrote as numbers; when the file holds them, "
    "`spec_lower_col`, `spec_upper_col`: columns with the same numeric value in every row; `spec_quote`: the passage "
    "holding a limit the person wrote, or their words on the limit columns. Only for a measure in numbers.\n"
    "- `desired_value`: for a measure by categories (yes/no values, or text), the value the person wants, written as in "
    "the column (for a column of defective pieces, the value of a good piece); empty when unknown. The value that "
    "counts follows from it.\n"
    "- `no_defect_col`, `no_defect_value`, `no_defect_quote`: the value of a defect type column that means no "
    "defect, written as in the column.\n"
    "- `long_pairs`: the person's words saying that before and after are on different rows; `inadequate_part`: the "
    "person's words saying that the measure is wrong only for a part of the data; `change`: the person's words on a "
    "change in the process during the period of the data, only when it is not the comparison they ask for.\n"
    "- `stream_col` with `stream_reason` (a short line): the column whose values are processes running side by side "
    "(lines, machines, people), when the rows of the time order belong to them; each date or numeric column carries "
    "how many rows share their value with another row. Empty when all the rows form a process.\n"
    "- `order_col` with `order_quote`: the date or numeric column that gives the true order in which the observations "
    "were produced or measured, when the person says it or the columns make it clear; `order_quote` holds the person's "
    "words on it, or is empty. `order_rows`: true only when the person says that the rows are already in time order. "
    "Leave them empty when the order is not known.\n"
    "- `period` with `period_quote`: for a yes/no measure with a date `order_col`, the unit of time in which the person "
    "follows the results, when they say it: `date` (day), `week_start` (week) or `month_start` (month); `period_quote` "
    "holds their words. Empty when they do not say it: the person chooses it in the box.\n"
    "- `reliability` with `reliability_quote`. `not_verified` is the usual value: the person says nothing about how "
    "the measure is taken, does not know, says that it was never checked, or the data simply come from a system; then "
    "leave `reliability_quote` empty or copy those words. An assumption of reliability alone remains `not_verified`. "
    "`adequate` only when the person says that the measure was "
    "checked or that it is reliable. `inadequate` only when the person says that this measure is wrong or that they do "
    "not trust it: it stops the whole work, so a measure that was never checked is `not_verified`, not "
    "`inadequate`.\n"
    "- `hypothesis_status`, decided before the two fields below: `precise` when the person names a cause or a factor "
    "they suspect is behind the effect, also next to a request to examine everything; `none` when they say that they "
    "have no hypothesis or do not know the cause, or ask to examine every condition without naming one; `not_said` "
    "when they do not speak about it. The two fields below are read only with `precise`.\n"
    "- `cause_text`: the explanation the person offers as a hypothesis, in their words: a condition, a group, a "
    "change or an event they suspect is behind the effect, also when no column records it; `cause_col`: the column "
    "that records the condition the explanation blames, or empty when no column records it.\n"
    "- `solution`: the solution the person proposes, in their words, if any.\n"
    "- `paired_columns` with `paired_quote`: the before column and then the after column, when each row is the same "
    "element measured before and after.\n"
    "- `roles`: every column, with the role that follows from what the person said.\n"
    "- `links`: a link for each box with an answer (`box`, its number in `answers`) and a link for the note (`box` 0) "
    "when there is a note: `topics`, the items the answer is about (at least an item among `effect`, `population`, `period`, "
    "`measure`, `event`, `exposure`, `direction`, `magnitude`, `target`, `comparison`, `reference`, "
    "`specification_limits`, `order`, `subgroups`, `parallel_streams`, `pairs`, `reliability`, `defect_types`, "
    "`explanation`, `solution`, `change`, `possible_causes`; `other` when none fits); `columns`, the columns of the "
    "file it is about, written as in `columns`, or none; `status`: `does_not_know` when the person says they do not "
    "know, `says_there_is_none` when the person says there is none or that it does not happen, otherwise "
    "`gives_information`, including when the person delegates the choice. A link only says what an answer is about: "
    "it never fills a field.\n"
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
    "- the share of rejected parts is in the weekly quality report: `period` is `week_start`, with those words; the "
    "scrap is reviewed at the end of each month: `month_start`; nothing is said on how often the results are looked at: "
    "no `period`;\n"
    "- the person asks why too many invoices are paid late, and the file has a 0/1 column `late`: `measure_col` is "
    "`late`, `desired_value` is `0`;\n"
    "- the file has `filled_at`, the moment each bottle was weighed, and `filler` with several fillers working at the "
    "same time: `order_col` is `filled_at`, `stream_col` is `filler`;\n"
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
        "capability": "capability of `{col}`", "usability": "data check of `{col}`",
        "multiple": "analysis of several columns together: {col}", "period": "comparison of the periods of `{col}`",
        "diagnostics": "diagnostics of a result", "pair": "test on `{col}` between a pair of its groups",
        "time_chart": "chart over time of `{col}`"}  # the last: a chart closed by a rule before its tool is chosen

PARTIAL = {  # 06 §6.1 as changed by decision 4 of file 17 §4: the tests read at the threshold of the tests run
    "head.stopped": "**Work stopped by you**",
    "intro.stopped": "You stopped the work: it is finished for good and it does not resume. Below, what was done and "
                     "what was not done.",
    "head.refusals": "**Work stopped by the application**",
    "intro.refusals": "The application refused the choices of the model several times in a row, so the work stopped: "
                      "it is finished and it does not resume. Below, what was done and what was not done.",
    "head.unavailable": "**Work stopped: the model did not answer**",
    "intro.unavailable": "The model did not answer, or its answer could not be read, so the work stopped: it is "
                         "finished and it does not resume. Below, what was done and what was not done.",
    "done.head": "**Items done**",
    "done": "{name}: done.",
    "not_done.head": "**Items not done**",
    "reset": "To start a new work, press «Reset assessment»: it starts again from the interview.",
}

ROLE_LABEL = {"measure": "Measure", "cause": "Condition to examine", "part_of_measure": "Part of the measure",
              "defect_type": "Defect type", "order": "Time order", "subgroup": "Rational subgroup",
              "identifier": "Identifier", "not_used": "Not to be used"}
READING_LABEL = {"groups": "By groups", "numeric": "Numeric"}
TYPE_LABEL = {"numeric": "Number", "text": "Text", "date": "Date"}
HEADER = {"column": "Column", "type": "Type", "distinct": "Distinct values", "missing": "Missing values",
          "role": "Role", "modifiable": "Can be changed", "reading": "Reading", "reason": "Reason for original suggestion"}
CHOICE = {"measure_col": "Measure", "event": "Value that counts", "measure_type": "Type of measure",
          "exposure_constant": "Same exposure for every unit", "direction": "Direction of improvement",
          "magnitude": "Magnitude that matters", "reliability": "Reliability of the measure",
          "worse_group": "Group you expect to be worse", "other_group": "Group to compare it with",
          "expected_side": "Where you expect the measure against the reference",
          "no_defect": "Value that means no defect", "stream_col": "Column of the processes running side by side",
          "cause_col": "Column that records your explanation", "comparison_col": "Column of your comparison",
          "pair_before": "Column before (the same element measured again)", "pair_after": "Column after",
          "order_col": "Time order", "desired": "Desired value",
          "period": "Reference period of the charts over time (optional)"}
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
         "reference": "Target value: write the number, or leave it empty",
         "spec_lower": "Lower specification limit: write the number",
         "spec_upper": "Upper specification limit: write the number"}
NOT_READ = {  # correction 2 of file 15: what the interview read in the model's proposal and did not keep
    "measure_col": "Measure", "direction": "Direction of improvement", "magnitude": "Magnitude that matters",
    "target": "Target", "comparison": "Your comparison", "pairs": "Before and after columns",
    "reference": "Reference value", "specs": "Specification limits", "order_col": "Time order column",
    "stream_col": "Column of the processes running side by side", "no_defect": "Value that means no defect",
    "reliability": "Reliability of the measure", "cause_text": "Your explanation",
    "cause_col": "Column that records your explanation", "solution": "Proposed solution",
    "change": "Change during the period of the data", "long_pairs": "Before and after on different rows",
    "inadequate_part": "Measure inadequate for a part", "desired": "Desired value", "period": "Reference period"}
# PIANO_PERIODO_DI_RIFERIMENTO: the units of the box's menu of the reference period (`worklist.PERIOD_PARTS`)
PERIOD_UNIT = {"date": "Day", "week_start": "Week", "month_start": "Month"}

PAGE = {
    "define_original": "Original question",
    "define_question": "Project question",
    "define_question_required": "Enter a project question before confirming.",
    "define_update": "Update the draft",
    "define_update_pending": "Update the draft to review your clarifications before confirming.",
    "define_confirm": "Confirm columns",
    "define_update_failed": "The draft could not be updated. Your clarifications and current choices are still here.",
    "assessment_message": "Message written by the Statistical Assessment.",
    "assessment_stopped": "You stopped the Statistical Assessment.",
    "assessment_error": "The Statistical Assessment stopped because of an error of the application.",
    "required_selection": "Step required in Analyze: the multiple linear regression with selection of the columns, "
                          "`{y}` against every possible cause ({cols}).",
    "required_selection_logistic": "Step required in Analyze: the logistic regression with selection of the columns, "
                                   "`{y}` = {event} against every possible cause ({cols}).",
    # what came of a question of the Statistical Assessment, in place of the chat's text (PROMPT_GIUDICE_E_DOMANDE.md,
    # second version): the analyses run and those refused by the application are shown as in the chat
    "step_too_many": "Not run: the question asked for {n} analyses, at most five.",
    "step_too_many_divided": "Not run: the question asked for {asked} analyses; each chart over time and each "
                             "capability on the measure runs once for each of the {k} processes, so they became {n}, "
                             "at most five.",
    "step_not_possible": "Not run: not part of this step. Reason: {reason}",
    "step_already_done": "Already done: {refs}",
    "step_no_analysis": "No analysis was run for this question.",
    "step_proposal_refused": "Not run: the application refused the analyses proposed. Reason: {reason}",
    "step_proceed": "Yes, go ahead with the analyses you proposed.",
    "no_summary": "The assessment ended without a phase summary.",
    "questions": "Answer in the form below: a box for each question and a free note at the end, all optional, then "
                 "press «Submit answers». Under the form, the role proposed for each column: you can change it after "
                 "your answers.",
    "note": "Free note: anything else you want to add",
    "roles": "Check below what I understood and the role of each column, then press «Confirm columns».",
    "added": "I added to your table the columns {cols}, computed from `{order}`.",
    "added.one": "I added to your table the column {cols}, computed from `{order}`.",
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
    "comparison.pairs": "The comparison I read is between before and after; the groups of `{col}` are read as a "
                        "possible cause, like the other columns, with the threshold of the causes.",
    "explanation": "Your explanation: «{text}».",
    "explanation.none": "You gave no explanation of your own.",
    "solution": "Proposed solution: «{text}».",
    "counter": "Conditions to examine: {k} (at most 30).",
    "over": "More than 30 conditions to examine: «Confirm columns» stays off until some columns change role.",
    "locked": "`{col}` keeps its role: the measure, the time order and the column of the processes running side by side "
              "are chosen above, and the column of your comparison is fixed by the interview.",
    "order.fixed": "`{col}` cannot become the time order in the table: choose the time order above.",
    "order.same": "`{col}` is the measure, so it cannot also be the time order: «Confirm columns» stays off until you "
                  "choose another time order.",
    "requirement": "Requirement, if there is any (each part can stay empty):",
    "from_words": "From your words: «{text}».",
    "no_desired": "No desired value",
    "desired.counts": "Value that counts: {v} of `{col}`, the value that is not the desired value; fewer is better.",
    "limits.type": "The specification limits {limits} suit a measure in numbers, not `{col}`: remove them or choose "
                   "another measure. «Confirm columns» stays off until then.",
    "desired.type": "The desired value «{v}» suits a measure by categories, not `{col}`: choose «No desired value» or "
                    "another measure. «Confirm columns» stays off until then.",
    "desired.value": "The desired value «{v}» is not a value of `{col}`: choose among its values, or «No desired "
                     "value». «Confirm columns» stays off until then.",
    "desired.needed": "`{col}` has more values than a yes/no column: choose the desired value, and the application measures the "
                      "rows with a different value. «Confirm columns» stays off until then.",
    "no_order": "No time order",
    "row_order": "The rows are already in time order",
    "desired_flag": "I added to your table the column `{col}`: 1 where `{source}` has a value other than the desired "
                    "value ({v}), 0 where it has the desired value, empty where it has no value. It is the measure of the "
                    "assessment.",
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
    "charts": "Processes running side by side: {k}, the values of `{col}`. At the confirmation the application adds a "
              "column of `{y}` for each of them, and the charts over time are made on those columns.",
    "stream_reason": "Why this column: {reason}",
    "stream.same": "The column of the processes running side by side cannot be the measure or the time order: "
                   "«Confirm columns» stays off until you choose another column.",
    "no_value": "No value",
    "all_rows": "No column: all the rows form a process",
    "shared": "In the time order column `{col}`, {k} rows of {n} share their value with another row.",
    # PIANO_PERIODO_DI_RIFERIMENTO: the menu of the reference period, its options with the samples Python counted
    # (`conductor.sample_sizes`) and the line of the theory (the content of `conductor.SAMPLES_NOTE`)
    "no_period": "Not indicated: the day",
    # correction of 11 December 2026: under the menu, always while it is shown, what an empty menu means
    "period.default": "If you do not indicate a period, the control charts will use the day.",
    "period.option": "{unit}: {samples} samples, {rows} rows each, on average {counted} rows with the value that counts "
                     "per sample",
    "period.option.streams": "{unit}: {samples} samples for each value of `{stream}`, {rows} rows each, on average "
                             "{counted} rows with the value that counts per sample",
    "period.option.no_event": "{unit}: {samples} samples, {rows} rows each",
    "period.option.streams.no_event": "{unit}: {samples} samples for each value of `{stream}`, {rows} rows each",
    "period.note": "The chart of a share puts a point for each period: a period fits when it gives about 20-25 samples "
                   "or more, to estimate the limits, and samples large enough that most of them contain rows with the "
                   "value that counts, so that each sample can show a change.",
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
FACTS = {  # the counts Python computed at the confirmation (PIANO_COLLOQUIO_CONFERME §3): translated at the end
    "whole": "On the whole file",
    "process": "On the process `{stream}` = `{value}`",
    "limits": "{where}, counted by the application on `{col}`: {outside} of {n} values outside the confirmed limits "
              "({pct}%): {sides}. Values not counted, empty or infinite: {empty}.",
    "below": "{count} below the lower limit of {limit}",
    "above": "{count} above the upper limit of {limit}",
    "share": "{where}, counted by the application on `{col}`: {k} of {n} rows have the value that counts, `{value}` "
             "({pct}%). Empty values not counted: {empty}.",
}
LIMITS = {  # the comparisons with the confirmed limits or target, signs computed by Python (PIANO_ACCORTEZZE.md, step D)
    "head": "{where}, compared by the application ({ref}): the {what} of `{col}` is {value}:",
    "mean": "mean",
    "level": "level",
    # the direction said once, by the sign between the two numbers, never also in words that a translation could turn
    # the other way (interventi conclusivi del Blocco 3, 16/12: before, «above the lower limit of 495 (498.844 > 495)»)
    "lower>": "compared with the lower limit, {value} > {limit}",
    "lower<": "compared with the lower limit, {value} < {limit}",
    "lower=": "compared with the lower limit, {value} = {limit}",
    "upper<": "compared with the upper limit, {value} < {limit}",
    "upper>": "compared with the upper limit, {value} > {limit}",
    "upper=": "compared with the upper limit, {value} = {limit}",
    "target>": "compared with the target, {value} > {limit}",
    "target<": "compared with the target, {value} < {limit}",
    "target=": "compared with the target, {value} = {limit}",
    # block 3, §3.1: a target confirmed in Define and no test of it in the register
    "target_missing": "Comparison of `{col}` with the target of {limit} confirmed in Define: no test against the target "
                      "is in the register, so whether the target is reached is not established by a test. Any count "
                      "or description of `{col}` in this answer describes the data; it is not that test.",
}
# correction of 11 December 2026: the menu of the reference period left empty in Define, so Python used the day
PERIOD_DEFAULT = "The period was not indicated in Define: the control charts were made by day."
RELIABILITY = {  # the reliability of the measure as confirmed in Define (PIANO_ACCORTEZZE.md, step D)
    "not_verified": "Reliability of the measure `{col}`: not verified. Nobody confirmed in Define that the measure can be "
                    "trusted, so every result rests on a measure whose reliability is unknown.",
    "adequate": "Reliability of the measure `{col}`: confirmed as adequate by you in Define.",
}
WHERE = {  # where to look first, in the order computed from the selection (PIANO_ACCORTEZZE.md, decision 5)
    "head": "Where to look first, in the order of the share of the variability of `{y}` each condition adds in the "
            "selection of the columns ({ref}):",
    "item": "`{col}` (R² added {r2})",
    "association": "It is an order of association in these data, not of cause.",
}
WHERE_LOGISTIC = {  # the same for a yes/no measure: the logistic selection (PIANO_CHI_QUADRO_E_LOGISTICA.md, phase 3)
    "head": "Where to look first, in the order of how much each condition improves the fit of the model of `{y}` "
            "(McFadden R² added) in the selection of the columns ({ref}):",
    "item": "`{col}` (McFadden R² added {r2})",
    "association": WHERE["association"],
}
# the internal names of the analyses out of the texts for the person (interventi conclusivi del Blocco 3, 16/12)
FOR_PERSON = {"invalid": "A value given to the analysis is not valid."}
FLAGGED = ("Check of the application: this sentence of the answer above contradicts a result of the assessment, and is "
           "kept here as a limit:")
FLAGGED_LINE = "The result it contradicts: {line}"
HYPOTHESIS = {  # the person's hypothesis, quoted, and apart what the register says of its column (plan A, B, D, G,
    # block 3, §3.2): translated at the end
    "quote": "Your hypothesis, in your words: «{words}».",
    "quote_column": "Your hypothesis on `{col}`.",
    "quote_none": "Your hypothesis.",
    # no column linked in Define: the words are quoted as what the person wrote, without calling them a hypothesis
    # (review of block 3, D1): the note may say that there is none
    "quote_note": "What you wrote in Define about the causes: «{words}».",
    "no_column": " Define linked it to no column of the file, so these data were not used to examine it.",
    "absent": " The column it was linked to, `{col}`, is not in the file, so these data cannot examine it.",
    "not_candidate": " `{col}` is not among the possible causes the selection of the columns examines, so the selection "
                     "did not examine it.",
    "not_run": " The selection of the columns, which would examine `{col}`, was not run: `{col}` was not examined.",
    "refused": " The selection of the columns, which would examine `{col}`, was refused by the tool ({ref}): `{col}` was "
               "not examined.",
    "not_examined": " The selection of the columns ({ref}) gives no reading of `{col}`: `{col}` was not examined.",
    "holds": " The selection of the columns examined `{col}` ({ref}): `{col}` holds{numbers}. It is an association of "
             "the column as a whole in these data, not a proof of cause.",
    "does_not_hold": " The selection of the columns examined `{col}` ({ref}): `{col}` does not hold, the evidence is "
                     "insufficient at the threshold of the selection{numbers}. This does not show that it has no "
                     "effect.",
    "no_additional_evidence": " The selection of the columns examined `{col}` ({ref}): its additional contribution "
                              "beyond the columns it was tested with is not demonstrated{numbers}. This does not show "
                              "that it cannot be separated from them or that it has no effect.",
    "not_tested": " The selection of the columns ({ref}) did not test `{col}`: {reason}.",
    "not_separable": " The selection of the columns examined `{col}` ({ref}): the criterion adopted excluded it as not "
                     "separable from {others}: its contribution cannot be isolated from theirs in these data{numbers}. "
                     "This does not show that it has no effect.",
    "not_estimable": " The selection of the columns ({ref}) could not estimate `{col}`: {reason}.",
    "claim": " This result is about the column as a whole: alone it does not establish the specific claim of your "
             "hypothesis, which stays a hypothesis to verify.",
}
STEP_FOR_PERSON = {  # a step closed without a text of the model, for the person (review of block 3, D1); the detail
    # stays in the register. Translated at the end.
    "interpretation_missing": "{step}: {state} on the results {refs}. The calculation is complete, but no reading of it "
                              "was accepted, so none is written for you here.",
    "calculation_missing": "{step}: incomplete. Available: {available}. Missing: {missing}. The requests of this step "
                           "ended before the missing results were obtained.",
    "failed": "{step}: not done. Missing: {missing}. The requests of this step ended without obtaining it.",
    # the same when an analysis of what is missing was refused because the data cannot give it (intervento 4, 16/12)
    "calculation_missing_limited": "{step}: incomplete. Available: {available}. Missing: {missing}. The analyses "
                                   "marked as refused cannot be obtained from these data, and the requests of this "
                                   "step ended before any other result was obtained for what is missing.",
    "failed_limited": "{step}: not done. Missing: {missing}. The analyses marked as refused cannot be obtained from "
                      "these data, and the requests of this step ended before any other result was obtained for it.",
    "limited": " (an analysis that answers it was refused because these data cannot give it: {reason})",
    "ended": "{step}: {state}. The requests of this step ended without a result accepted for it.",
    "synthesis_refused": "{step}: not written. The answer was written {n} times and not accepted, because {reason}. The "
                         "steps above and the paragraphs below stay valid.",
    "unknown": " Not established: {what}.",
    "described": " (only described by {refs}, not compared)",
    # a requirement of «by groups together» met only by a description of the combinations of the groups (the interaction
    # is not said as read), with the refusal of the test when the data cannot give it
    "together_described": "`{measure}` described on `{first}` and `{second}` together, by combination of their groups "
                          "({refs}); the interaction was not verified with a test",
    "together_refused": ": the test was refused because these data cannot give it ({reason})",
    "declined": " The readings proposed for it were not accepted ({n}).",
    "state": {"established": "established", "partial": "partly established", "incomplete": "incomplete",
              "failed": "not done"},
    "application": "of the application",
    "by_application": " (counted by the application)",
    "none": "none",
    "reasons": {"no_reference": "it cited no result given to it as evidence",
                "unknown": "it cited results that are not in the register",
                "refusal": "it cited the refusal of a tool as if it were a result",
                "not_given": "it cited results that were not given to it as evidence",
                "state": "it did not agree with the state of the work"},
}
HYPOTHESIS_READINGS = ("holds", "does_not_hold", "no_additional_evidence", "not_separable", "not_estimable",
                       "not_tested")
SELECTION = {  # the final text of the required selection (plan «registro e metodo», phase 3, point 7): translated at the end
    "head": "Multiple linear regression with selection of the columns ({ref}), required in Analyze: `{y}` against its {k} "
            "possible causes.",
    "model": "Chosen model: {cols}, by {method}; R² {r2}, on {n} of the {rows} rows.",
    "full": "the full model with every candidate",
    "forward": "forward selection, in their order of entry (a column enters when its partial F test is below the "
               "threshold and every VIF of the model stays below 5 with it)",
    "no_model": "No column passes the threshold of the selection: there is no chosen model. This does not show that the "
                "columns have no effect.",
    "holds": "holds: association confirmed in the model",
    "does_not_hold": "does not hold: evidence insufficient at the threshold of the selection",
    "not_separable": "not separable from {others}: its contribution cannot be isolated from theirs in these data",
    "no_additional_evidence": "no additional evidence demonstrated beyond the columns it was tested with: it passes "
                              "alone, its contribution beyond them is not demonstrated",
    "not_tested": "not tested ({reason})",
    "vif": " ({reason})",
    "not_estimable": "not estimable ({reason})",
    "numbers_in_model": " (partial F test in the final model with {others}: p-value {p}, threshold {threshold}, R² added "
                        "{r2}; {alone})",
    "numbers_only_column": " (partial F test in the final model, the only column: p-value {p}, threshold {threshold}, R² "
                           "added {r2})",
    "numbers_if_added": " (partial F test of adding it to {others}: p-value {p}, threshold {threshold}; {alone})",
    "numbers_alone": " (partial F test of the column alone: p-value {p_alone}, threshold {threshold})",
    # the test of the column alone next to a test with other columns: on the same rows, so that the two can be
    # compared; the test alone on all its rows only named as such (block 1, check of 15 December 2026)
    "alone_same": "alone on the same {n} rows: p-value {p_alone}",
    "alone_both": "alone on the same {n} rows: p-value {p_same}; alone on all its {n_alone} rows, a different set of "
                  "rows: p-value {p_alone}",
    "alone_other_rows": "alone on all its {n_alone} rows, not the {n} rows of this test: p-value {p_alone}; no test "
                        "alone on the same rows is available, so the two p-values cannot be compared",
    "alone_plain": "alone {p_alone}",
    "limit": "The limit of {limit} columns of the multiple regression stopped part of the selection.",
    "two_values": "`{y}` has two values but was not confirmed in Define as a measure of good and bad units: every model "
                  "is a linear regression on 0/1, which is not a method for a yes/no response; confirmed as such, the "
                  "application uses the logistic regression.",
    "association": "These are associations in these data, not causes: a column left out of the chosen model may still "
                   "have an effect, because these data do not show that it has none.",
    "refused": "Multiple linear regression with selection of the columns ({ref}), required in Analyze: not possible on "
               "`{y}` with these data. The tool refused it: {reason}",
    "not_run": "Multiple linear regression with selection of the columns, required in Analyze: not run on `{y}` ({reason}).",
    "stopped": "you stopped the assessment before it was run",
}
# the same final text for a yes/no measure (PIANO_CHI_QUADRO_E_LOGISTICA.md, phase 3); the readings of the candidates,
# the association and «stopped» are those of SELECTION
SELECTION_LOGISTIC = {
    "head": "Logistic regression with selection of the columns ({ref}), required in Analyze: `{y}` = `{event}` against "
            "its {k} possible causes.",
    "model": "Chosen model: {cols}, by {method}; McFadden pseudo R² {r2}, on {n} of the {rows} rows, {events} of them "
             "with `{y}` = `{event}`.",
    "forward": "forward selection, in their order of entry (a column enters when its likelihood-ratio test is below "
               "the threshold and every VIF of the model stays below 5 with it)",
    "no_model": "No column passes the threshold of the selection: there is no chosen model. This does not show that the "
                "columns have no effect.",
    "numbers_in_model": " (likelihood-ratio test in the final model with {others}: p-value {p}, threshold {threshold}, "
                        "McFadden R² added {r2}; {alone})",
    "numbers_only_column": " (likelihood-ratio test in the final model, the only column: p-value {p}, threshold "
                           "{threshold}, McFadden R² added {r2})",
    "numbers_if_added": " (likelihood-ratio test of adding it to {others}: p-value {p}, threshold {threshold}; "
                        "{alone})",
    "numbers_alone": " (likelihood-ratio test of the column alone: p-value {p_alone}, threshold {threshold})",
    "odds_head": "Odds ratios of the chosen model ({cols}), with their {level}interval: how many times the odds of `{y}` = "
                 "`{event}` multiply, the other columns of the model held fixed (odds, not probabilities):",
    "odds_elsewhere": "The application gives the odds ratios of the chosen model, with their intervals, in its own paragraph after the synthesis.",
    "odds_numeric": "`{col}` {odds} ({interval}) for each unit more of `{col}`",
    "odds_group": "`{col}` = `{group}` against `{reference}` {odds} ({interval})",
    "interval": "{low} to {high}",
    "no_interval": "interval not available",
    "limit": "The limit of {limit} columns of the logistic regression stopped part of the selection.",
    "refused": "Logistic regression with selection of the columns ({ref}), required in Analyze: not possible on "
               "`{y}` = `{event}` with these data. The tool refused it: {reason}",
    "not_run": "Logistic regression with selection of the columns, required in Analyze: not run on `{y}` = `{event}` "
               "({reason}).",
}
PROGRESS = {  # under the chat, in English like the buttons and the spinner; the steps of the cycle are not known ahead
    "chain": "{stage} · {criterion} · Exchanges left: {left}",
    "item": "{stage} · {name}",
    "choice": "{stage} · choosing the next actions (choice {k} of at most {n})",
    "delivery": "{stage} · preparing the delivery"}

# --- the menu (file 17, steps A and B; file 16 §5.1): sent to the model, never translated -------------------------
FAMILY = {
    "usability": "Check whether the data are usable", "level": "Estimate the starting level",
    "distribution": "Examine distribution and variability", "time": "Examine the trend over time",
    "capability": "Assess the performance against the specification limits",
    "comparison": "Check the comparison the person asked for",
    "localize": "Locate the problem by group, category or period", "groups": "Compare the groups of a column",
    "hypothesis": "Check a hypothesis on a numeric column", "distinguish": "Distinguish competing explanations",
    "periods": "Compare a pair of periods", "diagnostics": "Examine the diagnostics of a result already computed",
    "advance": "Advance to the next stage", "close": "Close with a reason", "deliver": "Deliver the conclusions"}
REFUSED = {  # why a whole group of actions is refused (file 16 §5.1, §2): nothing of it runs; for the register
    "count": "A choice holds from one to five actions.",
    "form": "Every action needs its name, and every field its form.",
    "decision": "A decision (advance, close, deliver) is chosen alone and without actions.",
    "not_in_menu": "An action is not in the menu of this stage.",
    "parameters": "An action has parameters the menu does not admit.",
    "done": "An action was already done on the same data.",
    "covered": "An action is already covered by another action.",
    "ambiguous": "The values of an action match more than one option of the menu.",
    "repeated": "The same calculation is chosen more than once.",
    "last": "This is the last choice of the budget: only a decision is admitted.",
    "comparison_open": "The comparison the person asked for can still be done: choose it before closing or delivering.",
    "no_run": "No calculation was available, and a calculation was chosen.",
    "texts": "An action had no question or no motive.",
    "reason": "A decision had no reason.",
    "reason_with_run": "A choice of actions carried a reason.",
    "unreadable": "The answer could not be read.",
    "unavailable": "The model did not answer."}  # the last two only for the register
PROBLEM = {  # the detailed notice of a refused choice (file 18, part 3, point 11): sent to the model, never translated
    "nothing ran": "Nothing of your previous choice ran: correct the actions listed and choose again.",
    "not_in_menu": "not in the menu of this stage",
    "parameters": "a parameter is not admitted for this action",
    "no_parameters": "this action has no parameters: write it with `action`, `question` and `motive` only",
    "done": "already done on the same data: its result is in `results`",
    "covered": "covered by another action: the same calculation",
    "ambiguous": "the values written match more than one option: write them as the option shows them",
    "repeated": "the same calculation as another action of the same choice",
    "decision": "a decision is written with `decision` and `reason` only: no `actions`, not even an empty list",
    "texts": "every action needs a `question` and a `motive`, each with its text",
    "reason": "a decision needs a `reason` with its text",
    "reason_with_run": "`run` is written with `decision` and `actions` only: the question and the motive go in each "
                       "action",
    "count": "a choice holds from one to five actions",
    "form": "a field is missing or has a form that is not admitted",
    "last": "this is the last choice of the budget: only a decision is admitted",
    "comparison_open": "the comparison the person asked for can still be done: choose it before closing or delivering",
    "no_run": "Nothing ran. No calculation is available in {stage}. Choose {options}.",
    "no_run.advance": "advance and state the question for {next}",
    "no_run.close": "close and explain the conclusion or limitation",
    "no_run.deliver": "deliver and give the answer with its size, uncertainty and limits"}
MENU_TEXT = {  # what the menu and the results say of an operation (file 18, part 1): sent to the model, never translated
    "no_parameters": "This action has no parameters: write it with `action`, `question` and `motive` only.",
    "no_grouping": "none: a single result over all these rows, not a result per group",
    "event_mean": "The mean of this column is the share of the rows with the value that counts.",
    "no_role": "Columns without a role in the sheet are not offered.",
    "usability.measure": "Only the measure and its time order are offered here; the other columns with a role in "
                         "the sheet can be checked in Analyze; columns without a role are not offered.",
    "brief": "the other columns of the sheet, by name and role: they are examined in Analyze",
    "advance.define": "In Measure the measure is described as a whole; comparisons and relationships with other columns "
                      "open in Analyze.",
    "advance.measure": "In Analyze the person's comparison and the relationships between the measure and other columns "
                       "can be examined.",
    "comparison.not_asked": "not asked",
    "comparison.open": "to be done with the action `comparison` in Analyze",
    "comparison.done": "done",
    "comparison.closed": "closed without a calculation",
    "comparison.stopped": "not possible: the measure stops the work (see `measure stops the work`)",
    "distinguish": "the candidate columns you choose, together in a model",
    "does": "Runs `{tool}` on {observations}, {grouping}{settings}. Gives {gives}.",
    "does.values": "the values of {cols}",
    "does.table": "every column of the table",
    "does.grouped": "grouped by {cols}",
    "does.whole": "as one result over all those rows",
    "does.diagnostics": "Reads again the result `{result}` of `{tool}`: no new calculation. Gives {gives}.",
    "closes": "the action is recorded as not possible, with this reason, and the delivery says why",
    "configuration": "a name between braces stands for the value of that parameter in the option you choose",
    "parameter.column": "one column, as an option writes it",
    "parameter.groups": "a pair of groups of the column, as an option writes them",
    "parameter.columns": "at least two of the candidate columns",
    "parameter.at": "the order value where the second period starts, as an option writes it",
    "parameter.group": "the group the periods belong to, as an option writes it",
    "parameter.result": "the key of a result already computed, as an option writes it",
    "added": "added by the application: {why}",
    "date_part": "the {part} of each date of `{source}`, added by the application at the confirmation",
    "profiled": "the person's file together with the columns the application added (see `columns`)",
    "uncertain": "mentioned in the person's answers; its meaning is not confirmed",
    "passed": "the reason you wrote when you advanced: what was established and which question passes to this stage",
}
STATUS_TEXT = {"gives_information": "gives information", "does_not_know": "the person does not know",
               "says_there_is_none": "the person says there is none", "": "not classified",
               "empty": "left empty"}  # how an answer of the interview stands (file 20 §1), for the model only
ROLE_TEXT = {"measure": "measure", "cause": "possible cause", "part_of_measure": "part of the measure",
             "defect_type": "defect type", "order": "time order", "subgroup": "subgroup", "identifier": "identifier",
             "not_used": "not used"}  # the roles of the sheet, for the model only
GIVES = {  # what an operation gives in its configuration, in words (file 20 §2), keyed as `delivery.OUTPUTS`
    ("profile", "data_quality_profile", None): "the number of rows and columns of the table, its duplicate rows and "
                                               "the missing values of each column",
    ("usability", "numeric_summary", None): "the number of values and of missing values of the column",
    ("usability", "categorical_summary", None): "the number of values, of missing values and of distinct values of "
                                                "the column",
    ("level", "numeric_summary", None): "one result over all the rows read: the number of values, the mean with its "
                                        "95% interval, the median and the standard deviation",
    ("level", "numeric_summary", "share"): "one result over all the rows read: the share of the rows with the value "
                                           "that counts (the mean of the 0/1 column) with its 95% interval, and the "
                                           "number of rows",
    ("shape", "histogram_chart", None): "the shape of the values: their number, the peaks, the values beyond the "
                                        "outlier fences, the standard deviation and the quartiles; no interval",
    ("time_chart", "imr_chart", None): "the points in time order, the signals of instability and the changes of the "
                                       "mean, each with the order value where it starts",
    ("time_chart", "xbar_r_chart", None): "the subgroups in time order, their signals and the changes of the mean; "
                                          "the checks refuse it when the subgroups do not all have the same size",
    ("time_chart", "p_chart", None): "the share of each sample over time and the samples outside the control limits",
    ("time_chart", "c_chart", None): "the defects per unit over time, the centre line and the points beyond the "
                                     "limits",
    ("normality", "normality_anderson", None): "whether a normal distribution is rejected at 5%",
    ("capability", "normal_capability", None): "the Ppk index computed with the overall standard deviation, the "
                                               "values outside the confirmed specification limits and the number of "
                                               "values; no interval",
    ("explore", "grouped_numeric_summary", None): "one row per group: the number of values and the mean of the "
                                                  "group; no interval per group",
    ("explore", "grouped_numeric_summary", "variability"): "one row per group: the number of values and the standard "
                                                           "deviation of the group; no interval per group",
    ("explore", "grouped_numeric_summary", "label"): "one row per group: the rows with a value, the rows with the "
                                                     "value that counts and their share in the group; no interval "
                                                     "per group",
    ("explore", "correlation_matrix", None): "the correlation between the measure and the column, with the number of "
                                             "rows used",
    ("pareto", "pareto_analysis", None): "the categories ordered by count, with count and percentage",
    ("time_line", "line_chart", None): "the measure along the order column and the changes of the mean, each with "
                                       "the order value where it starts",
    ("test", "two_proportion_test_dataset", None): "the share of each of the two groups with its events and rows, "
                                                   "the difference of the shares with its 95% interval and the "
                                                   "p-value",
    ("test", "two_sample_ttest", None): "the mean and the number of values of each of the two groups, the difference "
                                        "of the means with its 95% interval and the p-value",
    ("test", "mann_whitney_test", None): "the median and the number of values of each of the two groups and the "
                                         "p-value; no interval",
    ("test", "one_way_anova", None): "the number of values and the mean of each group, the p-value of the groups "
                                     "together and, for each pair of groups (Tukey), the difference with its "
                                     "adjusted interval",
    ("test", "one_sample_ttest", None): "the mean and the number of values, the difference from the reference with "
                                        "its 95% interval and the p-value",
    ("test", "one_proportion_test_dataset", None): "the observed share with its events and rows, the difference from "
                                                   "the reference share with its 95% interval and the p-value",
    ("test", "paired_ttest", None): "the number of pairs, the means before and after, the mean difference with its "
                                    "95% interval and the p-value",
    ("test", "wilcoxon_test", None): "the number of pairs, the median difference and the p-value; no interval",
    ("test", "simple_linear_regression", None): "the slope with its 95% interval and p-value, R squared, and whether "
                                                "the residuals bend or fan out",
    ("multiple", "multiple_linear_regression", None): "the columns kept by forward selection with every VIF below 5, "
                                                      "their coefficients with 95% intervals, R squared and whether "
                                                      "the residuals bend or fan out; a column the regression refused "
                                                      "alone is read as not estimable, and the column limit of the "
                                                      "regression is stated when it stops the method",
    ("chart", "boxplot_chart", None): "a box plot for the delivery; no values to read",
    ("chart", "scatter_chart", None): "a scatter plot for the delivery; no values to read",
    ("diagnostics", "simple_linear_regression", None): "the residual checks already computed: bend, fan and "
                                                       "standardized residuals beyond 2 and 3",
    ("diagnostics", "multiple_linear_regression", None): "the residual checks already computed (bend, fan, "
                                                         "standardized residuals beyond 2 and 3) and the variance "
                                                         "inflation of each column",
    ("diagnostics", "one_way_anova", None): "the residual checks already computed and the spread of each group",
    ("diagnostics", "two_sample_ttest", None): "the spread of each group, their ratio and the test of equal variances",
    ("diagnostics", "mann_whitney_test", None): "the spread of each group and their ratio"}
ROLE_NAME = {"group": "groups", "sequence": "order of the points", "chart_order": "time order of the chart",
             "chart_subgroup": "subgroups of the chart"}  # the roles of `calendar_parts.ROLES`, for the model
SETTING = {"group_a": "groups compared", "group_b": "groups compared", "target": "reference",
           "target_prop": "reference", "success_value": "value that counts", "counted_label": "value that counts",
           "lsl": "lower limit", "usl": "upper limit"}  # fixed arguments of a tool shown with an operation
CHOICE_HEAD = (  # the choice call of file 20 §3: sent to the model, never translated
    "You lead the analysis of a Statistical Assessment: the Define, Measure and Analyze stages of DMAIC on the "
    "person's data file. The application runs every calculation with its registered tools and checks it; you decide, "
    "at each step, which of the options it admits is useful now and when to move on. The next message is JSON, in "
    "this order: what the person asked and told (`first message`, the confirmed `sheet`, the person's answers that "
    "concern this stage, further context and the changes made in the box, and the `columns` these name); the stage "
    "and the question your previous stage passed to it; every result obtained so far (`results`, the newest listed in "
    "`new since your last choice`) and your previous choices (`register`); what you can choose now (`decisions "
    "available` and `menu`); how many choices are left, this one included; the notice of a refused choice, if any; "
    "and what each registered tool can return (`returns`). An item the person did not say is marked as such and is "
    "never an answer.")
CHOICE_COMMON = (
    "Method: read what the person wants to know and what Kachi has already established: the sheet, the person's "
    "answers and the results. Each option of the menu says what it gives in its configuration (its outputs are "
    "described in words and named in `returns`). A name in `returns` says what a tool can give; as evidence, count "
    "only the values in `results`.")
CHOICE_STAGE = {
    "define": "Define: advance when you can state faithfully the effect, the units or population and the measure. "
              "Close when an essential element is missing. A target still to be agreed allows the observed level to "
              "be measured.",
    "measure": "Measure: establish the baseline of the measure the person confirmed, and only of it: the column in "
               "`sheet` → `measure` (or its pair of columns), before any search for causes. The other columns are not "
               "described in this stage. The baseline says whether the values of this column and their time order can "
               "be read; its level and its variability; the shape of its distribution; its behaviour over time, each "
               "process running side by side on its own; and its performance against the specification limits, only "
               "when they are confirmed. These descriptions do not depend on each other: choose together, in one "
               "choice, those the menu offers. Then read their results. When they give a readable baseline, advance: "
               "the reason sums up the numbers of the baseline and says which difference between groups or periods, or "
               "which relationship with another column, remains to be checked in Analyze. Choose again in Measure only "
               "when the results show that the baseline cannot be read yet. Close when the measure is inadequate for "
               "the purpose of the person's question.",
    "analyze": "Analyze: read the latest results together with the earlier ones and name the doubt that is still "
               "open for the person's original question, starting from the question passed from Measure. Choose the "
               "action whose result can settle that doubt or change the answer; if none can, deliver. Put actions in "
               "the same choice only when you would choose each of them whatever the results of the others; an action "
               "that depends on a result is chosen after reading that result. To know how much a column of groups "
               "matters, examine it as a whole before its single pairs. Deliver explaining size, uncertainty, limits "
               "and open questions. The readings of the tests are provisional until the final threshold of the "
               "project."}
CHOICE_RULES = (
    "How to answer (choose only among `decisions available`):\n"
    "- To run actions: `decision` `run` and `actions`, a list of one to five actions, and nothing else. Each action "
    "has `action`, `question` (what it clarifies), `motive` (the finding or confirmed fact that justifies it) and only "
    "the parameters of the option you choose, written as the option writes them; an action without parameters has "
    "only those three fields.\n"
    "- To advance, close or deliver: `decision` and `reason`, and nothing else: no `actions`, not even an empty list. "
    "With `advance`, what is established and which question passes to the next stage; with `close` or `deliver`, the "
    "answer reached, or why the data and the tools do not allow going further.\n"
    "- A test chosen after a result that already put its column together with the measure is exploratory: it is read "
    "as a finding to confirm on new data.\n"
    "- Write numbers only as they appear in this message, and between backticks only columns of the file or values of "
    "the file that appear in this message.\n"
    "- Never say that a column is the proven cause.\n"
    "- `question`, `motive` and `reason` are short, a sentence or two each, in the person's language: they are shown "
    "to the person in the delivery.")


def choice_instruction(stage: str) -> str:
    """The instruction of the choice call (file 18, part 2): the keys of the JSON, the common text, only the paragraph
    of the current stage, the rules of the answer, and last the language policy (file 13, row 1)."""
    return "\n\n".join((CHOICE_HEAD, CHOICE_COMMON, CHOICE_STAGE[stage], CHOICE_RULES, LANGUAGE_POLICY))


PAGE_MENU = {  # chat lines of the columns an action adds; translated with the page's texts (`screen.page_texts`)
    "period": "I added to your table the column `{col}`: `before` in the rows of `{source}` before {at}, `after` from "
              "{at} on.",
    "groups": "I added to your table the column `{col}`: the values of `{source}` written as groups, for the analysis "
              "of several columns together."}
MODEL_CHART_NAME = {"imr_chart": "individuals chart (I-MR)", "xbar_r_chart": "subgroup chart (X-bar R)",
                    "p_chart": "p chart", "c_chart": "c chart", "boxplot_chart": "box plot",
                    "scatter_chart": "scatter plot"}  # sent to the model only, never translated
MODEL_STABILITY = {"no_order": "no time order", "no_chart": "no chart", "signals": "signals", "none": "no signal",
                   "partial": "partial"}  # the stability next to the capability (02 §2), for the model only
