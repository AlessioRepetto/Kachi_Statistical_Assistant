# Control — maintaining the result and reacting to changes

## 1. Purpose, input and responsibilities

Control integrates the improvement into daily work. The sources require monitoring, standardisation, procedures, reaction plan, training of staff, handover to the process owner and closure of the project activities. The aim is not only to show that the result has improved once, but to make its maintenance possible and to quickly recognise a degradation.

The input comes from Improve: verified solution, operating conditions to be maintained, before/after data and residual risks. Control returns a new baseline, an applicable control system and accepted operational responsibilities. It does not impose a specific chart on every project: risk management, mistake proofing and SPC are different mechanisms that can be combined.

**Methodological synthesis:** controlling the critical X helps maintain the conditions that produce the result; observing the Y as well verifies that the result is still achieved, because causes other than those already controlled may intervene. The services variant formulates this caution explicitly.

The indications that follow distinguish documented procedures, synthesis and controversies. The conflicting definitions of the sources are not silently harmonised.

## 2. Standardising without freezing the process

The standard is the best current method, shared and approved, for carrying out an activity. The source states that there is a single standard in force for the same activity; when a better method is identified and verified, it replaces the previous one. It is not a prohibition on improving.

The absence of standards makes the way of working variable, increases the need for supervision and hides the relation between operating modes and results. The sources also recognise an excess of standardisation, which hinders learning and initiative. The aim is a reference useful for execution and improvement, not an indiscriminate multiplication of constraints.

The visual part specifies that the standard must be codified, for example with SOP or one-point lesson, communicated, understood and shared through continuing training. A procedure that is filed but not known to the operators does not fulfil this function.

**Operational synthesis:** the standard must make recognisable the approved configuration, the ways of execution and the controls needed; the revisions must be linked to the changes actually verified. The source does not provide a universal system of document coding: none is invented.

## 3. Control plan and reaction plan

### 3.1 What to understand

The control plan is the written description of how to maintain the performance of parts and processes along the relevant steps, including receiving, processing and output. It does not replace the detailed instructions. It is a living document: it reflects the control method and the measurement system actually in use and adapts to process changes.

The output variables of a step can become inputs of the next. The plan concentrates on the critical X and Y; the services variant recalls to include also other important operating parameters which, being kept constant, may not have emerged as variables in the optimisation. This does not mean measuring indiscriminately every parameter available.

The model documented contains:

| Field | Practical function |
|---|---|
| Process step and indicator | Locate the point and the characteristic controlled. |
| Type of indicator | Distinguish continuous, count, proportion or classification. |
| Requirement/specification | Make the required result explicit. |
| Data source | Make the recording reproducible. |
| Control method | Define how to observe and assess the process. |
| Out-of-control signals | Establish what triggers the reaction. |
| Actions and owner | Make the response to the signal executable. |

The industrial example adds measurement technique, sample size and frequency, references to the characteristics and reaction plan. It alternates inspections, first-piece checks, set-up verifications and charts for different characteristics. The plan is therefore broader than a single chart. The quantities and frequencies of the table are choices of the example.

### 3.2 Self-control: responsibility accompanied by the means

The operator is in self-control, according to the criteria attributed to Juran in the sources, if they know what they must do, know the actual performance and have the means to intervene. It is not enough to attribute to them responsibility for the result if they have no information or possibility of adjustment.

The five questions of the services variant connect the system: what to control; how to recognise changes; how to ensure continuity; what to do when the process changes; whether the customer is satisfied even when the process appears under control. The last prevents confusing internal stability and adequacy of the service.

### 3.3 Risk, mistake proofing and SPC

Risk management estimates probability and impact of the events linked to the change and assigns actions of reduction/elimination, owners and times. Mistake proofing prevents wrong configurations of the X or prevents their consequences. SPC observes changes in the X and Y through the behaviour of the data over time. They are complementary approaches, to be chosen according to the mechanism to maintain or the risk to intercept.

## 4. Stability, capability and specifications: three distinct questions

SPC is presented as verification of stability over time and detection of jumps, drifts and oscillations. Common causes belong to the current functioning of the system; to reduce their variability the sources recall a change of process/product. Special causes generate recognisable changes and require investigation and action on the specific cause. The formulations "internal/external" and "knowable/unknowable link" are teaching simplifications of the sources, not sufficient criteria for classifying every event causally.

The charts detect special variability, not necessarily nonconformity. The control limits derive from the behaviour of the process and from the statistics observed; the specification limits express the request of the customer. A point can be conforming but signal a change; stable data may nonetheless fail to satisfy the customer. Capability is developed in Measure.

**Contradiction to preserve:** three sources (slide 33, slide 31 and slide 28 respectively) define the process in control adding that the mean is on target; the third (slide 31) even requires Cpk≥1 as a prerequisite of the chart. Other parts of the same sources distinguish capability and control, describe the chart as a tool for analysing stability and build the limits around the mean. The before/after case also shows charts of a process that was initially not centred. These conditions of centring/capability are therefore not adopted here as universal prerequisites for studying statistical control. They remain contextual or conflicting statements to be verified.

**Second ambiguity:** one source (slide 50) says to use the target as the centre line of the I-MR, while the formulas report the mean. Another source speaks of target in slide 35 and of mean in slide 36. In what follows the procedure based on the mean is reconstructed, supported by the formulas and by the examples; a chart set on a reference value would require a separate justification, not provided consistently here.

## 5. Designing the chart before using it

The services source distinguishes construction for analysis and use for control: define problem and purpose, choose the data and the chart, analyse a period, investigate the anomalies and intervene, then continue to collect data using the reference established. If methods or significant factors change, reconsider the limits in the new situation.

**Operational synthesis:** maintain the time order, justify the aggregation, distinguish the data used to estimate the limits from the subsequent monitored data, record known changes and do not recompute the limits merely to make an alarm disappear. The example with doubled variability explicitly freezes the initial limits to make the change detectable.

The baseline for the I-MR in the services variant is a period short enough to presume homogeneous conditions and long enough to provide adequate sequential data: the source indicates at least 25–30 units. For Xbar-R it indicates about 100 data and 20–25 subgroups of 2–10 units. These are indications of the procedure illustrated, not universal guarantees of adequacy nor numbers to be used independently of frequency and risk.

### 5.1 General Shewhart scheme

For the statistic W represented:

\[
CL=\mu_W,\qquad UCL=\mu_W+3\sigma_W,\qquad LCL=\mu_W-3\sigma_W.
\]

The sigma is that of the statistic plotted: for a sample mean it does not coincide with the standard deviation of the individual observations. The reference 0.27% of points beyond ±3 sigma comes from the normal model presented in the sources; it is not automatically the overall probability of false alarm of a system with many tests, nor an exact value for every discrete distribution.

### 5.2 Rational subgroups

The size and frequency of the sample depend on the objective. The snapshot mode groups units produced very close in time to intercept shifts between samples. Sampling distributed over the interval looks for representativeness of the units produced since the last sampling; the source links it to decisions on that set. It does not, however, provide a complete procedure of acceptance inspection, which must not be derived from the chart alone.

The subgroup is not merely a number of measurements in the same row: it must reflect the source of variability that is to be used as reference. The example of the spatial measurements on the wafer, discussed later, shows the concrete risk of getting this choice wrong.

## 6. Charts for continuous measures

| Documented situation | Chart | What to observe |
|---|---|---|
| Individual measurements in time order | I-MR | Level of the single observations and successive differences. |
| Small rational subgroups | Xbar-R | Means between subgroups and internal ranges. |
| Larger subgroups | Xbar-S | Means and internal standard deviations. |
| Different spatial and temporal components | I-MR-R in the example | Means of the units, their moving range and internal range. |

The threshold between R and S is not uniform: one source (slide 47) uses 6, while two others (slides 57 and 55) prefer S for n>10. The sources agree that the effectiveness of the range decreases with larger samples; they do not allow imposing a single universal threshold.

### 6.1 Xbar-R: construction and formulas

With k subgroups of equal size n:

\[
\bar x_i=\frac1n\sum_{j=1}^{n}x_{ij},\quad
R_i=\max_j x_{ij}-\min_j x_{ij},\quad
\bar{\bar x}=\frac1k\sum_i\bar x_i,\quad
\bar R=\frac1k\sum_i R_i.
\]

The estimate of the natural standard deviation used is \(\widehat\sigma=\bar R/d_2(n)\). The limits are:

\[
\begin{aligned}
CL_{\bar X}&=\bar{\bar x},& UCL_{\bar X}&=\bar{\bar x}+A_2\bar R,& LCL_{\bar X}&=\bar{\bar x}-A_2\bar R,\\
CL_R&=\bar R,& UCL_R&=D_4\bar R,& LCL_R&=D_3\bar R,
\end{aligned}
\]

with \(A_2=3/[d_2(n)\sqrt n]\) and coefficients tabulated for n. The tables of the sources report zero when the lower limit of the range would otherwise be negative; a negative range is not used.

Procedure: build the consistent subgroups, compute means and ranges, obtain the two overall means, choose the coefficients for n, plot the two series over time and interpret them together. The formula reported here presumes constant n; it is not extended without justification to different groups.

In the manual example with n=5, \(\bar{\bar x}=3.0\), \(\bar R=2.7\), A₂=0.577 and D₄=2.115, the limits of the mean are about 1.4 and 4.6; those of the range 0 and 5.7. The coefficients derive from the size of the subgroup, not from the total number of observations.

### 6.2 Why both charts are needed

The simulation contains first 100 measurements with mean 100 and sigma 2, then 100 with the same mean and sigma 4. The limits built on the first 100 are kept for the following ones. The R chart signals the increase of dispersion; anomalies also appear in the means even without an intentional shift of the process mean. Concluding "the mean has changed" from the upper chart alone would lose the cause of the behaviour.

Another example groups 100 measurements into 25 groups of four: the chart shows overall mean about 301.20, limits 295.44–306.96 and mean range about 7.91. They are limits for means of four units, not individual specifications and not limits to be transferred to a different process. The dataset cited in the presentation is not available as a standalone file in the corpus.

### 6.3 Xbar-S

It replaces the range with the standard deviation sᵢ of the subgroup. At constant size, with \(\bar s\) the mean of the standard deviations:

\[
\widehat\sigma=\frac{\bar s}{c_4(n)},\qquad
CL_{\bar X}=\bar{\bar x},\qquad UCL/LCL_{\bar X}=\bar{\bar x}\pm A_3\bar s,
\]

\[
CL_S=\bar s,\qquad UCL_S=B_4\bar s,\qquad LCL_S=B_3\bar s,
\]

\[
A_3=\frac{3}{c_4\sqrt n},\qquad
B_{4,3}=1\pm\frac{3\sqrt{1-c_4^2}}{c_4},
\]

with non-negative lower limit as in the tables. It is an alternative chart to the Xbar-R for observing location and dispersion, preferred by the source when the subgroups are large enough.

The screws example alternates samples of 8 and 10: the limits move with the size. The chart demonstrates that a constant band must not be used ignoring the change of n. The presentation does not develop all the details of aggregate estimation for different sizes: the constant-n formulas are not presented here as a complete algorithm for that case.

### 6.4 I-MR

It is presented for individual measurements, infrequent collection or the need to observe every unit. The moving range of span two is:

\[
MR_i=|x_i-x_{i-1}|,\qquad \widehat\sigma=\frac{\overline{MR}}{1.128}.
\]

The absolute value bars are present in the visual formula: the plain text extraction loses them. A mean of signed differences that cancel out must not be computed.

\[
CL_I=\bar x,\qquad UCL/LCL_I=\bar x\pm3\frac{\overline{MR}}{1.128};
\]

\[
CL_{MR}=\overline{MR},\qquad UCL_{MR}=3.267\overline{MR},\qquad LCL_{MR}=0.
\]

The subgroup of the individual observations is one; the d₂=1.128 instead concerns the range of two consecutive observations.

The lead time example builds the limits on the first sequence and then shows increased values: the individual series signals the change of level, while the moving range helps locate the transition and the dispersion. The numerical formula of one source (slide 53) alternates MR rounded 2.2 and MR=2.229: the limits are not exactly reproducible using only the rounded value. Use the formula and the data with consistent precision, without copying those numbers as general constants.

**Limit:** the sources do not develop a complete procedure for autocorrelation, strongly non-normal series or choice of alternative charts for rare events. The formulas do not by themselves demonstrate applicability to any time series.

### 6.5 I-MR-R: separating spatial and temporal variation

For 25 wafers five positions are measured: centre and cardinal points. The mean of each wafer describes a characteristic of the unit over time; the range of the five positions describes the internal spatial non-uniformity. They are different physical phenomena.

The solution illustrated applies I-MR to the sequential means and an R chart to the spatial ranges. The visual rendering shows three panels. An Xbar-R that estimated the time variation of the means from the spatial dispersion alone would produce frequent alarms, since it would use the wrong phenomenon as reference. This is the main lesson of the example: choose the subgroups according to the physical process, not because the file presents five columns.

## 7. Recognising patterns: Nelson tests

The sources divide each half-band into zones of one sigma: C close to the centre line, B between one and two, A between two and three. The logic is to look for sequences that are improbable under the model of natural behaviour. The interpretations of the pattern are diagnostic clues: they do not automatically identify the material cause.

| Test | Documented signal | Reading proposed by the sources |
|---|---|---|
| 1 | One point beyond 3 sigma | Anomalous event to investigate. |
| 2 | Nine consecutive points on the same side | Possible shift of the mean. |
| 3 | Six consecutive points all increasing or all decreasing | Possible drift. |
| 4 | Fourteen points alternately increasing and decreasing | Possible alternating mechanisms. |
| 5 | Two points out of three beyond 2 sigma on the same side | Signal of shift. |
| 6 | Four points out of five beyond 1 sigma on the same side | Signal of possible shift. |
| 7 | Fifteen points within 1 sigma, distributed on both sides | Dispersion smaller than the reference; re-examine chart and process. |
| 8 | Eight consecutive points beyond 1 sigma, on both sides | Possible mixture of behaviours. |

The concise caption of test 6 in some versions omits "on the same side"; the full wording is explicit in slide 39 of one source. Do not extend the criterion to any four points far from the mean alternating sides.

The sources recommend choosing the suitable tests, avoiding activating them all as a routine: too many signals can generate unacceptable false alarms, especially when the process is already stable. The violation observed generally arrives after the onset of the cause. The chart therefore does not guarantee preventing every defect before it occurs. The printed probabilities of the single patterns are not equivalent to the overall frequency of the overlapping alarms over a long series. This last point is a **deduction** from the logic of the tests and from the explicit caution of the source.

## 8. OCAP: what to do after the signal

The Out-of-Control Action Plan accompanies the chart and includes three elements: signals, probable causes with criteria to associate them with the signal, actions to take. The actions depend on the risk of the change: checks, adjustments or stopping are examples, not identical responses for all the signals.

The sequence documented is to monitor, assess the signal, continue if there is no anomaly and apply the OCAP if one appears. If the cause-signal criterion is not sufficient, investigate the event, identify the specific cause, define the action and update the plan. The OCAP must not turn a probable cause into a certain cause without verification.

The plan is dynamic, specific, detailed and available near the workplace. It preserves the knowledge of the process and makes the operator more autonomous. A reaction without an owner or without the means available is inconsistent with the self-control described by the sources.

**Relevant graphical error:** the OCAP diagram of one source (slide 44) calls USL/LSL the "control limits", while another (slide 80) uses UCL/LCL and the first (slide 54) correctly distinguishes control and specification. In the plan the two concepts must be kept separate; that ambiguous label is not reused.

In the derivation appendices there is also a typo: the lower limit of the R chart starts from a mean s in slide 114 of two sources and slide 116 of another, while centre, upper limit and final formulation use the mean range. The coherent formula of the summary slides is kept here, making the discrepancy explicit.

## 9. Attribute charts: first distinguish defects and defective units

A defect is a nonconforming characteristic; a defective unit contains one or more defects. Counting three defects on a document does not mean counting three defective documents. The c/u charts concern counts of defects or events per exposure; p/np concern units classified with a binary outcome.

| What is observed | Constant exposure/size | Variable |
|---|---|---|
| Number of defects/events | c | u |
| Number or fraction of defective units | np for the number | p for the fraction |

Continuous measures generally contain more information than the conforming/nonconforming classification alone, but the sources recognise the usefulness of attribute charts. The absolute statements according to which they would be ineffective in PPM are not accompanied by thresholds and procedures for rare events: they are not generalised as a universal prohibition.

### 9.1 Statistical basis and prerequisites

For c/u the sources use the Poisson model: independent counts, consistent intensity over the exposure considered, mean and variance of the count equal in the model. For p/np they use the binomial: two outcomes per unit, independence and constant probability p in the reference. If these conditions do not represent the process, the derived limits are not automatically reliable. The corpus does not provide a complete procedure for overdispersion or dependence.

The quality of the classification and the definition of the exposure are informational prerequisites. **Synthesis:** a variation in the volume inspected must not be mistaken for a variation in the rate; a change in the definition of defect requires re-examining comparability.

### 9.2 c chart

With constant exposure, for example identical length of material inspected, cᵢ is plotted. With \(\bar c\) the mean of the counts:

\[
CL=\bar c,\qquad UCL=\bar c+3\sqrt{\bar c},\qquad LCL=\bar c-3\sqrt{\bar c}.
\]

The lower limit must respect the non-negative nature of the count; the screens of the charts for counts show zero where necessary. The algebraic formula of the slide does not always make this limitation explicit.

The case of print defects on a fixed length shows counts beyond UCL, to be linked to the search for causes. The lists of examples include arrivals, calls and files per interval: the mere fact of being a count per day does not verify constant intensity nor the absence of variations in the exposure. If defective units are counted among a known number of units, the binomial logic should be considered instead of choosing c from the name of the indicator alone.

### 9.3 u chart

When the exposure nᵢ changes, for example the number of pages examined in each set:

\[
u_i=\frac{c_i}{n_i},\qquad \bar u=\frac{\sum_i c_i}{\sum_i n_i},\qquad
UCL_i/LCL_i=\bar u\pm3\sqrt{\frac{\bar u}{n_i}}.
\]

The mean is the ratio between totals, not the simple mean of the rates when the exposures differ. The lower limit is non-negative. The screen of the typographical errors shows variable bands: one page and many pages do not provide the same precision.

### 9.4 p chart

With dᵢ defective units among nᵢ units inspected:

\[
p_i=\frac{d_i}{n_i},\qquad \bar p=\frac{\sum_i d_i}{\sum_i n_i},\qquad
UCL_i/LCL_i=\bar p\pm3\sqrt{\frac{\bar p(1-\bar p)}{n_i}}.
\]

The source accepts variable sizes. The case of unanswered calls requires both the number of unanswered calls and the total incoming for each day. The screen shows CL about 0.0957 and slightly variable limits. An isolated count of the missed answers would lose the denominator. The limits of a proportion must stay in the domain 0–1: it is a **mathematical constraint** of the quantity; the presentation does not develop alternative exact limits in the extreme cases.

### 9.5 np chart

At constant n, the number dᵢ of defective units is plotted:

\[
CL=n\bar p,\qquad UCL/LCL=n\bar p\pm3\sqrt{n\bar p(1-\bar p)}.
\]

It is the p chart multiplied by n. In the example 500 units are inspected every hour; the chart shows an anomalous count with respect to the reference. Some translations of the slide call it the "nonconformities" chart, but definition, example and derivation concern defective units, not the total number of defects. Here too the count lies between 0 and n.

## 10. Final verification: data, capability and benefits

Control consolidates the comparison with the initial baseline. The services source requires a new baseline of the Y and of the critical X for the handover and to interpret future changes. This does not impose the calculation of a capability index in every situation: the indicator must be chosen according to type of data, specifications and conditions of applicability.

In the dimensional case with specification 300±20 nm, the reports compare 100 observations before and 100 after: mean about 290.80→301.20, overall sigma about 4.87→3.78, Ppk 0.74→1.66 and Cpk 0.75→1.60. The improvement combines centring and reduction of the dispersion; it cannot be attributed entirely to one of the two.

**Caution on the same example:** the diagnostic report shows highlighted points on the moving ranges, although the normality tests do not reject normality (p about 0.977 and 0.298). Normality does not demonstrate stability. The capability comparison must be read together with the anomalies of the chart; the process cannot be declared stable on the basis of the histograms or the normality p-values alone.

In the case of service times, the source describes stability before/after and a mean reduced from 5.76 to 4.76, standard deviation from 2.14 to 1.72, with Cpk from 0.896 to 0.92. It also flags, however, a reduction of the SLA. It is an important example: if the reference specification changes, the comparison of the indices does not isolate the improvement of the distribution. Preserve the distributions and specifications used in the two periods.

The economic benefits must be linked to volumes avoided and cost assumptions, keeping the distinction between realised and potential saving already described in Improve. The example shows inspections and trips avoided, cost of labour and vehicles and an estimated environmental benefit. Those figures are not transported to new processes: what matters is the chain of calculation and the assumptions.

## 11. Visual management and daily upkeep

Visual management makes available at the workplace the information needed for operational management. Examples are boards on volumes, times and quality, work waiting, assignments, containers and folders distinguished by type. The criterion is to make visible what requires coordination or intervention.

The maintenance example shows days and time bands, locations, activity codes, colours of the workers and unavailability. The methodological value is the sharing of the rules and of the state of the work; the monthly planning date belongs to that context. A dashboard that shows a deviation must be linked to responsibility and reaction, otherwise it informs without controlling. This last point is a **synthesis** between visual management and control plan.

## 12. Handover, closure and new opportunities

The involvement of the process owner and of the operating team grows toward Control. The handover must make known all the mechanisms activated and allow the owner to accept the role, train the staff and adapt or develop further controls. The Belt role is cited here only for the passage of responsibility from the project to the management of the process.

The important issues must be resolved or left with an explicit owner and action. Closure includes improvements described, benefits assessed, operational controls, handover carried out, monitoring of performance and of residual actions, documentation and lessons learned. The periodic checks belong to the handover model illustrated: frequency and form depend on the context.

As a **decision synthesis**, the phase can be considered completed when the improved process has an understandable performance reference, known operating modes, relevant controls, executable responses and an owner able to maintain them. Closing the project does not close the monitoring. If new causes, unresolved instability or insufficient performance emerge, it is necessary to go back to the analysis or start a new cycle with a delimited problem, instead of turning every alarm into an automatic adjustment.

## 13. Limits and controversies affecting reuse

The sources develop Xbar-R, Xbar-S, I-MR, the I-MR-R case and c/u/p/np. They do not provide a complete operational treatment of EWMA, CUSUM, charts for rare events, autocorrelated series, overdispersion or acceptance procedures. These gaps are not filled with unauthorised external knowledge.

The following remain to be kept visible: definitions that confuse stability and centring, minimum Cpk presented as a prerequisite, centre line sometimes called target, diverging R/S thresholds, improper use of USL/LSL in the OCAP diagram, inconsistent precision of the I-MR case and visible anomalies in the before/after reports. The procedures reconstructed are based on the coherent steps and on the explicit formulas, preserving the conflict.
