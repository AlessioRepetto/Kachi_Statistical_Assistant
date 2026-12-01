# Measure: building reliable data and characterising the process

## 1. Purpose, prerequisites and outputs

Measure confirms the CTQ, establishes its baseline, verifies the adequacy of the measurement system and records the process to be improved. The link to Define is concrete: the customer's need must become an observable quantity, the boundary of the project must become a boundary of data collection and the map must show where Y and possible X are generated.

The outputs are not exhausted by a statistical table. They include shared operational definitions, data plan and traceability, assessment of the measurement, description of the distribution and of the behaviour over time, baseline relevant to the specification and limits of inference. For a Lean problem they include the map of the current state with times, waiting, WIP, quality and resources.

**Decision synthesis:** proceed to Analyze when the data make it possible to distinguish the phenomenon from the distortions of the measurement and to link each observation to the relevant conditions. If this condition is missing, a more sophisticated model does not solve the defect of the information base.

This chapter mainly consolidates the Measure parts of the sources. The PDF version of the MSA material has 65 pages against the 66 slides of the PPTX: slide 21 is hidden in the PPTX and is excluded from the original PDF. A second inventory index exists for the same file.

## 2. Variability: understanding what is being described

The corpus distinguishes common causes, associated with the current system, and special causes, associated with particular conditions. The strategy for common variability is to change the system; for special variability it is to recognise the change and investigate its origin. Time charts help distinguish stable behaviour from anomalous signals.

Stability concerns the behaviour of the process over time. Capability concerns the relation with the specifications. A process can be stable but have a dispersion or a position incompatible with the requirement; it can also produce few defects in the observed period while showing instability. The sources explicitly illustrate these combinations.

Do not treat every oscillation as a special problem nor ignore a special condition as normal noise. The expressions of the slides that equate common causes with "unknowable" causes and special causes with "external" ones are not sufficient criteria for classifying an event. The distinction must be linked to the evidence over time and to the functioning of the process.

The material also recalls a systems view: judge each component with respect to the overall aim, develop and verify theories and consider the behaviour of people. The baseline must not reward a department for a local result that worsens the overall process. This last indication is a synthesis of the systems principle.

## 3. Designing the data collection

### 3.1 Unit, variable and type of data

The observed unit must be distinguished from the characteristic measured: invoice, order line, order, part and request are not interchangeable denominators. Before collection, define elements, variables, period, location and detail of the defect by type and position.

The sources distinguish:

| Type | What it represents | Consequence for the analysis |
|---|---|---|
| Categorical | Membership of a category, including conformity/nonconformity | Frequencies and proportions; numerical coding does not create a quantitative measure |
| Discrete | Count or integer values | Preserve the meaning of the count; continuous treatment is presented with caution |
| Continuous | Quantity measured with a degree of precision | Preserves distance from the specification and details of the distribution |

Turning a time into "late/not late" makes it possible to estimate a share, but loses information on the size of the delays. For this reason the corpus recommends, when possible, keeping the numerical variable. This does not mean that every problem requires a continuous measure: a category can be the natural representation of the requirement.

**Ambiguity to avoid:** the design of the five-day example shows defects for X>5 and non-defects for X<5, but does not make explicit the handling of X=5. In the operational definition it is necessary to decide how to treat the value on the limit; do not let two operators use different rules.

### 3.2 Operational definition

The operational definition specifies what to measure and how, who performs the measurement, where, when and how much. The aim is for different people to attribute the same meaning to the quantity and apply the same procedure. It must specify inclusions and exclusions.

The example of the voltage on a board with 80 components chooses five defined positions, measures in mV and takes as the result of the board the mean of the five measurements. The lesson is that unit, selection of positions, frequency and summary rule are part of the measurement. The mean of five positions describes a quantity different from the local maximum or from the voltage of a single component: do not change it between baseline and verification.

### 3.3 Data plan and 5W+H

The sequence proposed is to identify the measures, develop their operational definition, plan, collect, visualise and assess. The 5W+H links variable, purpose, person responsible, place, time, method and frequency.

A usable plan must associate with each measure at least:

- The question it answers and the link to the CTQ or process variable.
- Unit of observation, unit of measurement and defect criterion.
- Method of extraction or recording and recording system.
- Period, location, sample size or planned coverage and frequency.
- Person responsible for the measure and conditions to be recorded for stratifications.

The structure consolidates the explicit format of the sources.

In the invoicing case some measures derive from the whole annual archive, others from sampled weeks, others from estimates and worksheets. The sources do not treat these bases as identical: the plan exposes the origin and coverage of each indicator. Do not generalise a sample of weeks to the whole year without discussing its representativeness.

### 3.4 Performance data and data on possible causes

The Y data describe the results and establish the initial reference. The X data describe potentially explanatory conditions. The sources invite collecting the performance measures first and linking the information on conditions afterwards. This does not mean that the X should be deleted from the initial plan: if the links between the single Y and the process conditions are missing, they cannot always be reconstructed afterwards.

### 3.5 Traceability and stratification

Traceability consists in associating with each observation the variables that make it possible to trace the conditions that produced it. Stratification divides or re-aggregates the data into homogeneous groups defined by categorical factors. The corpus lists period, shift, operator, machine, method, step, product, material, supplier and measurement system.

The procedure is to record the factor together with the datum, represent the groups and compare position, dispersion, shape and relevant frequencies. A difference between groups is a clue to be verified, not a demonstration of cause: within the same group several conditions can change. In the move to Analyze this limit guides the comparisons and the experiments.

## 4. Sampling: population, method of selection and precision

### 4.1 Which set one wants to know

Sampling saves resources, but entails uncertainty in transferring results to the population. The sources distinguish extraction from a defined set of units and observation of a dynamic process flow. An archive at time t and the future requests of a service are not automatically the same population.

Representativeness concerns the way of choosing the elements; what the sources call "significance of the sample" concerns the size, precision and reliability of the material. This use of the word must be distinguished from the significance of a hypothesis test. Increasing n does not eliminate errors of recording, coding or selection.

### 4.2 Documented selection schemes

| Scheme | Essential procedure in the corpus | Decision caution |
|---|---|---|
| Simple random | Draw units from a list with random selection, with or without replacement | The list must identify the units of the population |
| Systematic | Choose the start at random and then apply a step of position or time | Representativeness with respect to the process must be assessed; the source does not develop all the conditions of validity |
| Stratified | Divide into strata and sample within each, typically in proportion to size | Preserve membership and size of the strata |
| Cluster | Randomly select groups and include all their elements | The source recalls the limited dispersion between clusters; it does not provide general formulas of precision for the design |
| Two-stage | Select groups, then units within the selected groups | Distinguish the two levels of the design |
| Purposive / quota | Non-random selection according to criteria of the researcher | Guarantees for unknown aspects may be insufficient; do not automatically attribute the precision of the random formulas |

The initial requirement of "equal probability" is formulated in the slides on simple sampling. The subsequent general definition of probability sampling speaks instead of known and non-zero probability. Do not extend the first sentence indiscriminately to all designs.

### 4.3 Sample size for estimating a mean

For a desired precision ±Δ and 95% confidence, the slides propose, under the normal approximation:

\[
n_0=\left(\frac{1.96s}{\Delta}\right)^2,
\]

where s is a preliminary estimate of the individual standard deviation, and Δ has the same unit. The example with s=8 days and Δ=2 days produces 61.47, to be raised to 62 units. It is not a formula for choosing a valid sample for every question: it concerns the estimation of the mean and the precision indicated.

One source specifies that, for small samples, the coefficient must come from the t distribution, instead of automatically using 1.96. The criterion n≥30 is a simplification of the course; it does not by itself demonstrate all the conditions of the sampling or of the distribution. The initial estimate s≈range/4 is presented as a heuristic: it must not be treated as an identity.

The iterative diagram proposes an initial sample, estimate of mean and s, recalculation of the sample size and supplementing if the required size exceeds the available one. The outcome always depends on the assumptions of the formula: the procedure does not certify representativeness or stability merely by reaching n.

### 4.4 Sample size for a proportion

The approximate formula proposed is:

\[
n_0=\left(\frac{1.96}{\Delta}\right)^2p(1-p).
\]

Use consistent proportions: ±5 percentage points corresponds to Δ=0.05. With p=0.25 the calculation produces 288.12, rounded to 289. The slides observe that p(1−p) is maximum at p=0.5. If there is no credible estimate, this value gives the largest sample size within the formula. This last conclusion is an algebraic deduction of the maximum indicated.

One source recalls as a practical rule of approximation np(1−p)>9. In the example n=40 and p=0.3 do not satisfy the rule. The slide indicates 43 as the required sample size: 43×0.21=9.03 exceeds 9. The rule is that of the course and must not be confused with a universal criterion for every binomial procedure.

**Unresolved mismatch:** for the same scenario 25%, margin 5%, confidence 95%, the source shows 289 with the formula and 335 in the software output. The source does not explain the difference in method. Keep both pieces of evidence and verify the procedure actually chosen before sizing a survey; do not silently replace one number with the other.

### 4.5 Finite population

When the sampled fraction exceeds 0.05, the source proposes the correction:

\[
n_{fin}=\frac{n_0}{(N-1)/N+n_0/N}
       =\frac{n_0N}{N-1+n_0}.
\]

N is the size of the finite population. The second form is an algebraic simplification of the formula verified visually. Apply the correction to the finite-population context described, without treating it as an automatic reduction for an unbounded future flow.

## 5. Visualising before compressing the data into indices

### 5.1 Time sequence and run chart

Representing the data in the order of production or recording makes it possible to see changes that the aggregate histogram hides. The combination of time chart and distribution is explicitly recommended.

One source documents run tests with respect to the median and tests of increasing/decreasing runs. More or fewer runs than expected may indicate mixtures, clustering, oscillations or trends. In the case of measurements repeated twice a day for 20 days, the clustering test is significant while the trend test is not. The conclusion must refer to the pattern examined: the absence of a significant trend does not mean the absence of any structure nor demonstrated stability.

### 5.2 Building a histogram

The procedure includes data collection, range max−min, choice of classes, width, counting and representation of frequencies. The corpus proposes different heuristics: square root of the number of observations, square root plus one in the software example and 1+3.3log10(N). They are representation choices, to be checked against readability.

In the example N=100, min=3.30 and max=3.68 give a range of 0.38. Ten classes would give a width of 0.038; rounding the width to 0.05 gives about eight classes. This modification is declared: do not present the final number as an exact application of the first heuristic.

One source assigns the values on the boundary to the lower class, another illustrates assignment to the upper one. Both are declared conventions. What matters for the reconstruction is to use a consistent rule and not count the boundary twice.

### 5.3 Interpreting shapes and anomalies

Observe centre, dispersion, symmetry, regularity, islands and modes. An asymmetric tail does not demonstrate a particular cause. An island suggests checking the few separated data; a comb shape recalls class or rounding; a cliff recalls full scale, selection or exclusions; bimodality invites checking the overlap of groups. These are diagnostic leads to be confirmed.

The comparison with LSL and USL describes position and width of the distribution relative to the requirement. The specification limits come from the requirement, not from the shape of the data. Do not confuse them with the control limits that describe the behaviour of the process.

### 5.4 From frequencies to densities

For a class with frequency fi out of N observations, fi/N is the relative frequency. In a normalised histogram of width W, the height is fi/(NW): the area of the bar is fi/N and the total area is one. For a continuous distribution, probability concerns an interval and is read as area. Do not interpret the height of the density as the probability of a single value.

## 6. Descriptive statistics: location, dispersion and shape

### 6.1 Location

The arithmetic mean is \(\bar{x}=\sum x_i/n\); the median is the central position of the ordered data; the mode concerns the most frequent value or neighbourhood. The mean uses all the quantities and is affected by extreme observations; the median is less sensitive to the effect of an outlier on position. The sources show this explicitly.

**Terminological contradiction:** a slide defines the mean as "more accurate and robust" and immediately afterwards recognises greater robustness of the median with respect to outliers. The second distinction is supported by the example; the first cannot be used as a universal superiority of the mean. Do not eliminate extreme values to make an index more pleasing: first understand their origin and whether they belong to the population of interest. This last point is a synthesis of the search for anomalies and traceability.

### 6.2 Dispersion

The range is max−min. The slides show variance and standard deviation of a distribution described with denominator N:

\[
\sigma^2=\frac{1}{N}\sum_{i=1}^{N}(x_i-\mu)^2,
\qquad \sigma=\sqrt{\sigma^2}.
\]

Elsewhere the corpus uses, for the estimate from a sample, the denominator n−1:

\[
s^2=\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar{x})^2.
\]

The two formulas have different contexts. State whether the observed set is being described or the variability of the population is being estimated. The notation of the presentations is not always uniform.

Some sources propose the range for small groups up to six; others cite ten, with some inequalities that leave the boundary undefined. Do not derive from this a mathematical prohibition on calculating s with few data. The common practical point is that the range depends only on the extremes and the estimate of dispersion must be consistent with use and sample size. The adjective "robust" attributed to the variance remains ambiguous and is not translated into insensitivity to outliers.

The coefficient of variation is the ratio σ/μ expressed as a percentage and is proposed for comparing the dispersion of the same characteristic across products or processes. The corpus does not explore the conditions for zero means, means close to zero or scales without a meaningful zero: avoid applying it automatically to any numerical data.

### 6.3 Quartiles and boxplot

Q1 and Q3 delimit the 25th and 75th percentile respectively. IQR=Q3−Q1. In the convention illustrated, the limits for identifying potentially anomalous values are Q1−1.5IQR and Q3+1.5IQR; the whiskers reach the most extreme observations still within those limits, not necessarily the absolute extremes. Points beyond the whiskers are shown separately.

The boxplot compares concisely the centre, interquartile range and extreme values of several groups. A point flagged as an outlier is a graphical classification according to that rule, not proof of a measurement error or of an already identified special cause.

### 6.4 Skewness and kurtosis

The formulas of the corpus, referring to the distribution, are:

\[
\gamma_1=\frac{\sum(x_i-\mu)^3}{N\sigma^3},
\qquad
\gamma_2=\frac{\sum(x_i-\mu)^4}{N\sigma^4}-3.
\]

The first expresses skewness, with positive sign for a right tail and negative for a left tail in the language of the sources. The second is the excess kurtosis, with zero as the reference for the normal. Do not use them alone to establish stability over time. The source reports a simplified wording of "flattening": it does not develop all the properties of the tails.

## 7. Distributions and conditions of use

### 7.1 Normal and standardisation

The normal is described by μ and σ, symmetry, maximum at μ and inflection points at μ±σ. The function reported is:

\[
f(x)=\frac{1}{\sigma\sqrt{2\pi}}
\exp\left[-\frac12\left(\frac{x-\mu}{\sigma}\right)^2\right].
\]

The percentages 68.3%, 95.4% and 99.73% in the intervals μ±σ, μ±2σ and μ±3σ hold in the normal model. They are not guaranteed percentages for any distribution.

The transformation is \(z=(x-\mu)/\sigma\). For normal data it allows use of the standard normal. In the example μ=70 and σ=5, the limit 80 corresponds to z=2 and the probability below the limit is 0.97725. The probability between 60 and 80 is 0.9545. The tables of the corpus report areas **to the right** of the z value: distinguish tail, cumulative and interval before reading a number.

One source says that the Z transformation applies "only" to the normal. The caution relevant to the procedure described is that subtracting the mean and dividing by the standard deviation does not make a non-normal distribution normal. Do not use the areas of the normal table for it without a justified model. This clarification is a deduction from the transformation and from the following section on non-normal data.

### 7.2 Verifying the normal approximation

The normal probability plot arranges the observations on a scale of normal percentiles: a configuration close to the line is compatible with the model, systematic curvatures suggest deviations. One source also presents bands and the result of the Anderson–Darling test. The corpus does not authorise concluding that a visually symmetric histogram demonstrates normality.

**Controversial point:** the phrases "about 95% of points within the limits" and "all within the limits, therefore normal" are formulated as conclusive criteria in the slides. They are kept here as indications of the material, without converting them into general proof. In particular, do not treat a lack of evidence of deviation as certainty of the model. The later treatment of inference makes the meaning of failure to reject explicit.

### 7.3 Binomial and Poisson

The binomial answers a question about the number of units with a dichotomous characteristic in n trials. The corpus introduces it through draws with replacement, constant p and two outcomes. The formula represented is:

\[
P(X=x)=\binom nx p^x(1-p)^{n-x},
\quad E(X)=np,\quad Var(X)=np(1-p).
\]

In the toss of three coins with p=0.5, the probabilities of 0, 1, 2 and 3 successes are 1/8, 3/8, 3/8 and 1/8. Use for defectives concerns the count of units with the attribute, not the unlimited number of defects on each unit.

The Poisson is presented for the number of defects on a defined unit of space or time, with mean λ and variance λ. The exercise indicates 0.05 defects/cm² on a panel of 9 cm². The definition of the unit is therefore an essential part of the parameter: the mean value per panel refers to a different exposure than that per cm². The corpus does not develop in this section a complete procedure for verifying the conditions of a Poisson process; do not assume that any count follows it.

### 7.4 Distribution of sample means

The sources distinguish variability of individual data and variability of the means of repeated samples. One source introduces the central limit theorem and the behaviour of the sample mean. **Critical issue:** the threshold n≥4 is presented as a sufficient sample size for any distribution. The material read does not justify this universality; do not use it as a general authorisation for normality of the mean. The sizing must keep distribution, design and approximation explicit.

## 8. Measurement system: separating the phenomenon from the way it is observed

### 8.1 The system includes people and procedures

The measurement system includes operations, procedures, instruments, software and personnel. The model of the source is X=V+Err, with a true component and an error component. The quality of the measurement influences judgements of conformity, variability, stability, improvement and relations between causes and effects. Do not assume that all the observed dispersion belongs to the physical process.

The true value is distinguished from the accepted reference value of an artefact. The first is described as not directly knowable; the second allows a practical comparison. Calibration and the presence of a reference do not exhaust the verification of variability under real conditions of use. This last point is a synthesis of the different characteristics listed by the source.

### 8.2 Characteristics to distinguish

| Characteristic | Meaning in the material | Diagnostic question |
|---|---|---|
| Resolution/discrimination | Smallest readable variation, expressed in the unit of measurement | Can variations useful for the decision be distinguished? |
| Accuracy | Closeness to the true value or the reference; the source recalls both position and dispersion | Is the measurement adequate for the reference and the use? |
| Bias | Difference between the mean of the measurements and the reference | Is there a systematic deviation? |
| Stability | Change of bias over time | Does the relation with the reference change? |
| Linearity | Change of bias across the operating range | Does the behaviour vary as the quantity varies? |
| Precision | Closeness between repeated readings | How dispersed are the repetitions? |
| Repeatability, EV | Variation under the same conditions on the same part | How much does the repeated measurement contribute? |
| Reproducibility, AV | Variation between operators or measurement conditions | Does the result depend on who or how it is measured? |
| Sensitivity | Smallest input that produces a detectable signal | Does the system respond to the variation? |
| Consistency | Change of repeatability over time | Does the dispersion of the measurement remain comparable? |
| Uniformity | Change of repeatability across the range | Is the precision homogeneous across the range? |

A precise measurement can be systematically offset; a mean on the reference can come with very dispersed readings. The target representation separates these dimensions. A low Gage R&R, which concerns dispersion, does not by itself demonstrate absence of bias or adequate linearity.

### 8.3 Criteria with respect to use

The source requires a statistically controlled system and variability small with respect to the variability of the process in order to study or control it, and with respect to the tolerance in order to judge the product. These references answer different questions. A system may turn out to be more suitable for a wide tolerance than for distinguishing small differences between parts.

The material distinguishes false alarms, when a conforming item is classified as nonconforming, and missed detections, when a nonconforming item is classified as conforming. The references to Type I and II errors belong to this classification decision: do not transfer the names without redefining event and hypotheses. The source cites a sum as an error rate but does not explore the denominators; keep the two types of risk separate if the reference frequencies are not known.

The visual table proposes criteria for the appraiser:

| Source judgement | Effectiveness | False alarms | Missed detections |
|---|---|---|---|
| Acceptable | ≥90% | ≤5% | ≤2% |
| Marginal, possible improvement | ≥80% and <90% | >5% and ≤10% | >2% and ≤5% |
| Not acceptable | <80% | >10% | >5% |

These are thresholds of the material, not universal criteria applicable without defining risk, reference and denominators. The slide does not fully clarify how to decide when the three indicators fall in different bands, nor does it develop a complete attribute agreement study. The table does not replace that procedure.

## 9. Crossed Gage R&R: design, calculation and interpretation

### 9.1 Question, data and conditions

The Gage R&R estimates the variability of the measurement and the contributions of repeatability and reproducibility. In the crossed design each operator measures the same parts several times. The sample of parts must represent the typical variability of production, the operators must be relevant to the use and the repetitions must be performed in random order without reading others' results. Two or three repetitions are indicated as typical, not as a universal guarantee of adequacy.

Planning must make operator, part and replicate identifiable. The example uses three operators, ten parts and three replicates. The number of measurements is therefore 90, by deduction from the design. It is not a sample of 90 different parts.

The design illustrated presupposes the possibility of repeating the measurement of the same part under the required conditions. In the sources examined a protocol for destructive measurements or nested designs is not developed: do not apply the crossed procedure without verifying that the repetitions are feasible and comparable.

### 9.2 Model of the variability

The slides express the decomposition through **variances**:

\[
\sigma^2_{observed}=\sigma^2_{parts}+\sigma^2_{measurement},
\qquad
\sigma^2_{measurement}=\sigma^2_{repeatability}+\sigma^2_{reproducibility}.
\]

The GRR is the standard deviation of the measurement:

\[
GRR=\sqrt{EV^2+AV^2}.
\]

Do not add the standard deviations directly. The source presents the additive model without exploring the conditions of covariance or independence that allow its use; the design and the adequacy of the model must therefore remain explicit.

The source indicates ANOVA as an alternative to the mean–range method and specifies that it can also distinguish the operator–part interaction within the reproducibility effect. The mean–range method does not allow this separation. **Limit:** in the material actually available a complete ANOVA calculation procedure for the Gage R&R is not developed. The mention of ANOVA is not equated with the availability of the procedure.

### 9.3 Mean–range procedure

The slides and visual formulas allow the following reconstruction:

1. For each operator–part cell compute the range of the replicates.
2. Compute the mean of these ranges, denoted here by R̄.
3. Compute the mean of the measurements for each operator and the range of the means, X̄DIFF.
4. Compute the mean for each part and the range Rp of the part means.
5. Estimate EV, AV and PV using the coefficients relevant to the design.
6. Combine the components and compare them with the declared decision reference.

To avoid the non-uniform notation of the slides, let m be the parts and r the replicates:

\[
EV=\bar R K_1,
\]

\[
AV=\sqrt{(\bar X_{DIFF}K_2)^2-\frac{EV^2}{mr}},
\]

\[
PV=R_pK_3,
\qquad TV=\sqrt{GRR^2+PV^2}.
\]

The AV formula is read from the figure of the source; the source uses n for the number of parts in that formula, having earlier used n for the operators. The renaming here serves to avoid an implementation error.

K1 depends on the replicates, K2 on the operators and K3 on the parts. The table shows K1=0.8862 for two replicates and 0.5908 for three, K2=0.7071 for two operators and 0.5231 for three. Do not extrapolate missing coefficients. The handling of a possible negative radicand in AV is not explained in the slides: do not invent its convention.

### 9.4 Denominators and thresholds

Three percentages are presented:

\[
\%GRR_{study}=100\frac{GRR}{\sigma_{study}},
\qquad
\%GRR_{process}=100\frac{GRR}{\sigma_{process}},
\]

\[
\%P/T=100\frac{6GRR}{USL-LSL}.
\]

The first compares the measurement with the variability of the parts included in the study; the second with a historical variability of the process; the third with the tolerance. In the context of assessing the impact on the process, the source indicates the second parameter as more meaningful than the first. Do not ignore that the selection of parts changes the denominator of the first percentage.

The guidelines reported are <10% acceptable, 10–30% acceptability to be assessed according to impact and costs, >30% generally not acceptable. They are criteria of the MSA material, not an automatic proof of suitability of every system. For the **variance components**, the source instead indicates <1%, 1–9%, >9%: these are percentages on variances, different from percentages on standard deviations.

The number of distinct categories is:

\[
ndc=1.41\frac{PV}{GRR}.
\]

The source reports as reference ndc≥5 and represents a single category as not adequate and 2–4 as marginal. This index of statistical discrimination is not the same thing as the minimum readable unit of the instrument. The rounding convention of the index is not explored in the text.

### 9.5 Example and reading of the charts

The output of the study with three operators, ten parts and three replicates reports for the GRR variance 0.09350 and contribution to the total variance 7.12%; standard deviation 0.30578; Study Var percentage 26.68%; percentage of tolerance 30.58%, with tolerance equal to 6; ndc=5. The material explicitly distinguishes the columns.

The assessment changes with the question: 26.68% falls in the conditional zone of the guidelines on the study, while the 30.58% of the tolerance exceeds the general threshold of 30%. The 7.12% must not be compared with 10–30: it is a contribution to the **variance**. The example teaches to declare objective and denominator before judging. It does not contain sufficient justification to approve the system indiscriminately for every use.

The graphical report compares components, range by operator, means by operator, measurements by part and operator–part profiles. The range chart concerns the variability of the repetitions; the comparison by part relates differences between parts to measurement error; the profile may suggest an interaction to be explored. The mean–range method does not estimate its component separately. A comparison of the operators' means does not by itself measure absolute bias without a reference.

### 9.6 If the system is not adequate

If repeatability dominates, the sources suggest checking the instrument, maintenance, design or position of the device and possible hidden variability within the part. If reproducibility dominates, they suggest training, clearer reading instructions and fixtures that make the operation consistent. These are leads to be verified, not automatic diagnoses.

The material defines bias, stability and linearity but does not provide in the source a complete protocol to assess them. The index of another source also announces a type 1 study and Attribute Agreement Analysis without developing them in the body of the 315 available slides. These topics are not completed with external procedures.

## 10. Capability and performance with respect to the specifications

### 10.1 Question and preliminary conditions

Capability concerns meeting the specifications. For continuous data, the normal path compares position and dispersion of the distribution with LSL and USL. Before calculating an index it is necessary to verify requirement, measurement, population and period, behaviour over time and adequacy of the distribution used. Not all these checks require the same tool in every project.

The natural variability of the process is distinguished from the total variability over time. The corpus gives predictive value to the potential capability **under conditions of stability**; it qualifies total performance as an after-the-fact description. The mere presence of a number produced by the software does not demonstrate that the predictive conditions are satisfied.

### 10.2 Cp: dispersion relative to the tolerance

\[
C_p=\frac{USL-LSL}{6\sigma}.
\]

The numerator is the specification window, the denominator the natural width represented as six standard deviations in the normal model. Cp does not use the mean: distributions with identical dispersion can have the same Cp and very different defect rates because of position. A high Cp should therefore not be read as conformity already guaranteed.

Cp=1 indicates equality between the window and six sigma. For a centred normal, the two limits are at three sigma and the total defect rate indicated is about 0.27%. The thresholds 1.33, 1.67 and 2 illustrate increasing distances from the limits in the centred case; they do not by themselves define the acceptance level of the project. That level depends on the requirement.

### 10.3 Cpk: including the position

\[
C_{pL}=\frac{\mu-LSL}{3\sigma},\qquad
C_{pU}=\frac{USL-\mu}{3\sigma},\qquad
C_{pk}=\min(C_{pL},C_{pU}).
\]

When the mean is at the centre of the window, Cpk=Cp; in other cases Cpk<Cp. The term "target" in the slides often coincides with the midpoint of the window: if the target of the project is different, do not declare that equality on the basis of closeness to the target alone. The clarification derives from the formulas.

The combined reading guides the intervention: if Cpk is low and lower than Cp, position contributes to the problem; if Cp and Cpk are similar but insufficient, centring alone does not solve the width of the dispersion. The sources suggest acting on the mean in the first case and reducing variability in the second. The convenience and possibility of the adjustment must be verified with respect to the process and the requirement, without universally imposing an adjustment.

A mean beyond the limit produces a negative one-sided index. The sign indicates the position with respect to the limit; it does not represent a negative percentage of defects.

### 10.4 From standardised distances to the defect rate

For a normal model, denoting by Φ the standard normal cumulative, the translation of the two tails is:

\[
P(\text{out of specification})=
\Phi\left(\frac{LSL-\mu}{\sigma}\right)
+1-\Phi\left(\frac{USL-\mu}{\sigma}\right).
\]

This formula is an **algebraic synthesis** of the standardisation and of the sum of the tails shown by the sources. Knowing both CpL and CpU makes it possible to represent both distances; the minimum Cpk alone loses information on the second tail.

The table of the source illustrates a gap between two equal tails and a practically one-sided contribution for the same positive Cpk. The statement "the minimum defect rate is half" must be read as an illustrative limit in the context of normal tails, not as an exact proportion for any distribution or mean outside the specification. It does not follow that it is advisable to shift a process toward the limit: varying the mean with dispersion and specifications fixed also changes Cpk.

**Numerical mismatch:** the corpus reports values that are not perfectly consistent in the very extreme tails, for example for six sigma centred: 2.5 ppb in one place, and 0.002 ppm in the following table, in addition to other approximations in another source. Do not use these numbers as a table of precision. The differences have not been corrected by resorting to external sources. The important distinction is between the centred model without shift and the 1.5 sigma convention discussed later.

### 10.5 An example that should not be taken as a valid procedure

The example with mean 78.90, standard deviation 55.82 and upper limit 15 computes (15−78.90)/(3×55.82)=−0.38. The arithmetic makes visible that the mean is beyond the limit. The figure, however, also shows an Anderson–Darling test with p=0.005, while the text deduces an "out of control" from the negative kurtosis and describes a positive skewness as "left". These statements are problematic with respect to the criteria of normality, sign of skewness and stability over time presented elsewhere in the corpus.

The case should therefore be used to recognise a position of the mean incompatible with the requirement and to show an interpretative error, without presenting the normal index as an already validated estimate of the defect rate or the kurtosis as a test of stability. The same example recurs in other sources.

### 10.6 One-sided specification and non-normal data

With a single limit the two-sided window to calculate Cp does not exist. The relevant side is used, for example \((USL-\mu)/(3\sigma)\), in the applicable model. A one-sided specification does not by itself authorise the normal approximation.

The lead time example uses 200 observations, positive skewness and only USL=20 days. The source proposes a log10 transformation and also transforms the limit:

\[
L=\log_{10}(LT),\qquad USL_L=\log_{10}(20)=1.3010.
\]

With transformed mean 0.74531 and transformed standard deviation 0.3049, the one-sided calculation produces about 0.6075. The value is not obtained by taking the logarithm of the initial mean or by keeping the limit at 20: data and limit must be on the same scale.

The transformation is suggested when a procedure requires normality and the logarithm is effective on the specific set. Not all lead times become normal by applying log10. The real logarithm requires positive values: this is a mathematical condition of the transformation, not an additional empirical rule of the course. The following figure is more symmetric, but the section does not present a complete inferential verification of the transformed distribution. Do not declare all the assumptions satisfied merely because the skewness decreases.

### 10.7 Within capability and overall performance

The material distinguishes:

- **Within / potential / short term:** variability within homogeneous conditions, associated with Cp and Cpk.
- **Overall / process performance / long term:** total variability of the period, associated with Pp and Ppk.

For ordered individual data the estimate \(\hat\sigma_{within}=\overline{MR}/1.128\), with \(MR_i=|y_{i+1}-y_i|\), is illustrated. For subgroups of size n, \(\hat\sigma_{within}=\bar R/d_2(n)\) is represented. The total dispersion is computed on all the observations with the total denominator minus one. The time order and the meaning of the subgroup are part of the method; do not change the order arbitrarily to obtain a better index.

In the first visual output Cp=0.90, Cpk=0.83, Pp=0.86 and Ppk=0.80: the two estimates are close, but the capability is poor. In the second Cp=3.20 and Cpk=2.47, while Pp=1.42 and Ppk=1.09: the overall dispersion is much wider than the within one. The second case teaches that good potential capability does not exhaust the real performance over time.

The source uses these differences as indications of stability or instability. **Cautious synthesis:** link them to the time sequence and to the conditions of the groups; similarity of indices is not by itself exhaustive proof of statistical control. In particular, slide 213 associates Cp with the short term and Cpk with the long term in a more simplistic way, while slides 208–209 and 217 clearly distinguish Cp/Cpk from Pp/Ppk. The more articulate explicit distinction is kept here and the conflict is recorded.

## 11. Yield, defects and opportunities

### 11.1 Conforming, scrap and rework

The yield model evaluates the share of acceptable items. The sources distinguish nonconforming from conforming and, among the nonconforming, scrap and reworkable. Rework recovers the output but entails a cost: if only the final outcome is observed, that part of the process remains hidden.

\[
Y_F=\frac{\text{conforming final outputs, including recovered}}{\text{input}},
\qquad
Y_{FP}=\frac{\text{outputs conforming at first pass}}{\text{input}}.
\]

In the case illustrated 100 units enter, 90 pass at once, five are recovered and five scrapped: YF=95% and YFP=90%. The difference shows the hidden work that the final yield alone does not highlight.

### 11.2 Rolled Throughput Yield

The slides present the product of the first pass yields of the steps in series:

\[
RTY=\prod_{j=1}^{k}Y_{FP,j}.
\]

In the example the three yields are 90/100, 90/95 and 80/95; the product is about 0.718, while the final yield is 85/100=0.85. Record input denominators at the individual steps, returns from rework and scrap: do not replace every denominator with the initial total without redesigning the flow.

**Limit of the material:** the product is proposed as RTY, but the slides do not fully discuss the dependence between step outcomes and the traceability of the units that never had defects. Do not promise that the product of marginal percentages obtained from different populations or periods measures exactly the defect-free path of the single unit. The direct ratio between units without defects along the whole path and the total is another definition made explicit by one source.

### 11.3 DPMO and comparability

A defect is a failure to obtain a required result; the opportunity is an intrinsic possibility of defect considered relevant to the CTQs or failure costs. The translation of the definition is:

\[
DPMO=\frac{D}{N\,O}\,10^6,
\]

where D is the number of defects, N the number of units and O the opportunities defined per unit. A unit can contain several defects: distinguish the number of defects from the number of defective units.

The slide comparing ppm and DPMO uses an ambiguous wording on opportunities "equal to the units". The algebraic condition for the denominators to coincide is one opportunity per unit, O=1, keeping the numerator consistent as well. Do not use the equality indiscriminately. This clarification is a deduction from the definition and from the variables indicated.

The corpus states that counting opportunities is not an exact science and may require progressive detail. **Synthesis for the before/after comparison:** keep the definition and level of the opportunities comparable; increasing their number changes the DPMO even without reducing defects. Comparisons between products or services are interpretable only with that convention made explicit.

### 11.4 Sigma-level and conventional shift

In the one-sided normal case the Z of the limit measures the standardised distance. In the two-sided case one source illustrates the sum of the two tails and a one-sided virtual limit that represents the same overall defect rate. It is a representation different from the distance to the nearest limit alone; specify which Z is being used.

The slides also report:

\[
Z_{ST}=Z_{LT}+1.5.
\]

The statement "six sigma corresponds to 3.4 ppm" associates a short-term Z of six with a long-term value of 4.5 according to this convention. It is not the probability of the two tails of a centred normal with both limits at six sigma. The corpus does not demonstrate that every process physically undergoes a shift of 1.5 sigma.

## 12. Measure in Lean projects: current state and flow metrics

### 12.1 What to record in the VSM

The current VSM makes visible the material or file flow, the information flow and the timeline. The information proposed includes step times, set-up, quality, availability of resources, FTE, sharing of resources and WIP. The map must refer to an output family and to the process actually observed.

Queues and waits must appear between steps, not be hidden inside a single aggregate mean time. In the quoting case, the figure reports 205 minutes of process time and 9.2 days of lead time. The gap directs the search toward interruptions, queues and handoffs, without deducing that working faster in the transformation activities alone is the main lever.

### 12.2 Cycle time, takt, lead time and efficiency

The corpus defines the cycle time of the step as the time of competence of the step, the total cycle time as the sum, and the lead time as the time between need/request and satisfaction. The **takt time** is:

\[
TT=\frac{\text{net available time}}{\text{quantity required in the same period}}.
\]

In the example, 480 minutes available and 80 requests per day give TT=6 minutes per request. It is the rhythm required by demand, not the actually measured time of each step.

The sources estimate the time represented by a queue by WIP×TT and the lead time by the sum of the step times and the waits. This is the construction proposed in the examples. **Application limit:** it presupposes consistency between demand, WIP unit and assumed rhythm; it is not demonstrated as an exact identity for every unstable queue or process with different paths. When the entry and exit of the units can be observed, the actual measurement of lead time remains distinct from the graphical estimate.

The flow index is represented as:

\[
IF=\frac{\sum TC}{LT}.
\]

In the visual example, 73 minutes of cycle over 480 minutes/day are about 0.152 days. Relative to 9.05 days of lead time they give about 0.017, that is **1.7%**, not 0.017%. The example also shows WIP, availability and conforming percentages per step. Make the units uniform before the ratio and distinguish fraction and percentage.

**Necessary distinction:** some slides call all the cycle time "value time"; the Makigami instead distinguishes activity time, value time and loss. If an activity includes waste, process time/LT and VA/LT measure different quantities. State the numerator before comparing efficiencies across maps.

### 12.3 Makigami for information processes

One source presents Makigami as a flexible map for service processes, even infrequent or low-volume ones. The areas include functional lanes and activities, documents and means of communication, time analysis and identification of wastes or problems. The distinction of times includes clock/lead time, activity time, value and losses, with totals consistent with the structure of the map.

The procedure reconstructed is to identify parties and activities, represent exchanges, record documents and tools, measure times with a consistent definition and link losses to steps. The current map prepares a future state and an action plan. The source flags difficulties for very complex processes, numerous functions repeatedly involved and parallel activities. Do not force a sequential sum of times when the representation does not handle parallelism.

A figure of the source contains partially covered cells in the exported rendering; the text of the table is recoverable but the complete map was not treated as fully legible. The following case presents aggregate before/after metrics without sufficient calculation bases to validate all the ratios: the structural lessons are kept, without reproducing unverified values as benchmarks.

## 13. Quick wins and preserving the baseline

Quick wins emerge when mapping makes evident a simple, fast, low-cost improvement that the team can control. The sources admit them during observation of the process. Recognising a quick win does not demonstrate that all the causes of the CTQ have been explained.

**Operational synthesis:** if a change is implemented during collection, record its date and conditions and distinguish the observations before and after. Otherwise the baseline mixes different configurations and it becomes harder to interpret differences and causes. This indication follows from the need for traceability, defined period and time analysis.

## 14. Completion criteria and returns to earlier phases

The final checklist of the source requires data linked to the CTQ, generated by the process that is the subject of the project, collected in defined periods and places, accompanied by the stratification factors, measured with validated systems and sufficient for the relevant confidence level. It also requires recognising any out-of-control situations and assessing performance with capability or yield in the path presented.

**Consolidated decision criteria:**

| Outcome of the check | Coherent next step |
|---|---|
| CTQ not representative of the need or wrong denominator | Resume VoC, problem definition and Charter |
| Definitions or instruments produce results that are not comparable | Correct the measurement system and plan the data to be recovered |
| Data sufficient only for part of the population | Delimit the conclusions and supplement the necessary coverage |
| Time pattern or hidden heterogeneous groups | Preserve the conditions and set up the analysis on the relevant differences |
| Distribution incompatible with the normal procedure chosen | Check a consistent documented path or flag the limit |
| Reliable baseline and reconstructable conditions | Formulate and verify the hypotheses on the X in Analyze |

The table is a synthesis of the dependencies, not a list of mandatory formal gates. The calculation of Cp/Cpk is not required when the problem, the type of data or the specifications do not make it relevant.

## 15. Limits and conflicts to keep visible

The following remain to be distinguished when consulting the chapter:

- Presence announced in the index and actual procedure: type 1 MSA study, Attribute Agreement Analysis and complete protocols for bias/stability are not developed in the Measure sources examined here.
- ANOVA Gage R&R method cited and explained in its advantage on the interaction, without a complete calculation example.
- Different group-size thresholds for the range and ambiguous use of the term "robust".
- Normality and stability confused in the lead time example; positive skewness described as left.
- Sample size 289 versus 335 for a proportion, without explanation of the different calculation.
- Central limit theorem with threshold n≥4 formulated in an excessively general way.
- Notations Cp/Cpk and Pp/Ppk not consistent in a summary slide; values of the extreme tails not uniform.
- Process and sample of the study as different denominators in the Gage R&R; percentages on sigma and on variances not interchangeable.
- Limits of the product of step yields and of the WIP×TT estimate not fully developed.

The issues have not been resolved with a web check. The inferential analyses and the comparisons to verify the causes are treated separately in Analyze.

