# Analyze: inference, confidence intervals and hypothesis tests

## 1. Scope and role in the verification of causes

The document reconstructs the Analyze Part 2 presentations and the links to sampling and to the scientific method in other sources. The formulas, examples and selection tables also include content recovered visually, including hidden slides. The two versions have the same textual core, with minor differences of titling; the images embedded in the slides coincide except for the cover, as verified separately by textual comparison. The reading of ANOVA is supplemented by the DOE examples of another source.

Inference transfers information from the sample to the population through estimation of parameters and testing of hypotheses. In DMAIC it serves, for example, to assess whether a performance differs from a reference, whether two conditions have different means or proportions and how uncertain a difference is. An inferential result concerns the parameter and the population defined: it does not automatically demonstrate a causal mechanism.

The starting point is the operational question. "Has the process improved?" must be translated by specifying whether the mean, the dispersion, the share of defects or another performance is of interest. The same difference of means can be important or negligible with respect to the CTQ; the acceptable uncertainty depends on the objective.

## 2. Population, sample, parameter and estimator

The parameter describes the population, for example μ, σ² or p; a statistic computed from the sample estimates it. Different samples produce different estimates. The corpus calls an estimator **unbiased** when its expected value coincides with the parameter.

The estimators presented are:

\[
\bar x=\frac{1}{n}\sum x_i,
\qquad
s^2=\frac{\sum(x_i-\bar x)^2}{n-1},
\qquad
\hat p=\frac{d}{n}.
\]

The denominator n−1 of the sample variance must be distinguished from the denominator N used to describe a finite population observed in its entirety. The standard deviation s concerns individual data; the standard error of the mean concerns the variability of the mean across samples. In the model illustrated it is σ/√n, or s/√n when σ is estimated.

**Condition not to forget:** all the formulas presuppose a sample relevant to the population and an adequate measurement. The correctness of the formula does not eliminate selection or recording biases. For collection designs and sizing see Measure.

### Central limit and normality

One source presents the normal approximation of the distribution of the means for sufficiently large n, cites n≥30 and adds a note according to which often n≥4 would already be sufficient. Another source formulates the threshold four in an even more general way. The phrase "any distribution" must not be interpreted as a guarantee of adequacy for a minimal sample. The source does not develop an assessment of the error of the approximation for very different distributions.

The normality of individual data and the approximation of the distribution of a mean are different questions. When the corpus proposes a test based on the normal with small samples and known σ, the example declares the distribution normal. When σ is unknown it uses the t distribution. The general criterion printed next to the table of "parametric tests" is very concise: it is not enough to describe the specific conditions of proportions, variance comparisons and the different models.

## 3. Confidence intervals: what they mean

An interval expresses the uncertainty of an estimate under the model and the design assumed. The most precise formulation of the corpus is the repeated-sampling reading: a 95% method generates intervals that contain the true parameter in 95% of the repetitions foreseen by the model. It does not mean that 95% of the individual values fall in the interval of the mean.

**Internal contrast:** other slides speak of the probability that the unknown mean falls in the interval already computed. The guide adopts the explicit explanation of slide 27 and keeps the difference visible. A probabilistic model of the parameter that is not present in the sources is not introduced.

The half-width Δ grows with the dispersion and with the confidence level and decreases with the sample size. The slides link the precision needed to the objective. Do not confuse a very precise estimate of a negligible effect with a useful improvement. The term "practical relevance" is here a synthesis of the comparison between measured difference and objective/CTQ, not a technical threshold added to the corpus.

To make the notation unambiguous, we denote by \(z_{1-\alpha/2}\) and \(t_{1-\alpha/2,\nu}\) the **cumulative** quantiles. The slides often write Zα/2 and tα/2 meaning the tail area. The formulas that follow keep the meaning of the source and declare the convention.

## 4. Estimating and comparing a mean with a reference

### 4.1 Mean with known σ: interval and Z test

**Question:** which mean value of the population is compatible with the sample? Or: does the mean differ from μ0, is it greater or is it smaller?

**Data:** n, sample mean, population σ known in a justified way, reference and direction of the question. The sources do not consider σ "known" merely because the software computed s on the same small sample.

**Conditions and choice:** the case illustrated uses a normal distribution and a random sample; for a relevant finite population the source adds a correction. If σ is unknown, move to the documented t path, making the conditions of distribution explicit.

**Two-sided interval:**

\[
\bar x\pm z_{1-\alpha/2}\frac{\sigma}{\sqrt n}.
\]

If a substantial fraction of the finite population is sampled without treating it as infinite, the source represents the half-width:

\[
\Delta=z_{1-\alpha/2}\frac{\sigma}{\sqrt n}
\sqrt{\frac{N-n}{N-1}}.
\]

**Test:** set H0 and H1, choose α, compute

\[
Z=\frac{\bar x-\mu_0}{\sigma/\sqrt n},
\]

and compare with the standard distribution under H0. For a two-sided question two tails are used; for an increase or decrease the tail in the chosen direction. The complete seven-step procedure is developed below.

**Two-sided example:** a service process has reference 4.5 minutes, σ=1.7 and distribution declared normal; n=25 and observed mean 5.1. At 95%, the half-width is 1.96×1.7/5≈0.666 minutes, so the interval is about [4.434; 5.766]. It includes 4.5. It is a recalculation of the formula on the numbers of the source. Sufficient evidence of a difference does not emerge at the level chosen. The phrase of the slide "has not changed" is stronger than failure to reject justifies.

**One-sided example:** normal baseline with mean 30 minutes and σ=4; after the change n=10 and mean 27, explicitly assuming σ unchanged. To demonstrate a decrease, the one-sided upper limit at 95% is 27+1.645×4/√10≈29.08, lower than 30. The result supports a reduction of the mean under the conditions assumed. It does not demonstrate that the variability has also decreased nor does it automatically validate all the performances of the new process.

### 4.2 Mean with unknown σ: interval and t test

**Question and data:** the same as in the previous case, but the standard deviation s of the sample is available. The reference distribution is t with n−1 degrees of freedom, in the normal model described.

\[
CI_\mu=\bar x\pm t_{1-\alpha/2,n-1}\frac{s}{\sqrt n},
\qquad
t=\frac{\bar x-\mu_0}{s/\sqrt n}.
\]

**Essential procedure:** verify the definition of the population and of the measurement; set direction and α; compute mean, s, standard error and degrees of freedom; obtain interval or statistic; compare with μ0 and translate the difference into the unit of the CTQ. If the data do not support the distribution required, do not state that the mere use of t solves the problem: the corpus does not develop here a complete non-parametric alternative.

**Worked example:** data 20.2; 20.5; 20.3; 20.8; 20.7. The source derives mean 20.5, s≈0.255 and t≈2.776 with four degrees of freedom. The 95% interval is about [20.18; 20.82]. These limits concern the mean, not the expected interval of the individual values of the process.

**Legitimate conclusions:** quantifying estimate and uncertainty of the mean or assessing the compatibility with μ0. **Not legitimate:** deducing from a narrow interval that every unit meets a specification or that the process is stable.

## 5. Comparing two means

### 5.1 First choose the correct design

The question concerns the difference Δμ=μ1−μ2. The sources distinguish known σ, unknown but equal σ and unknown and unequal σ. The comparisons illustrated are between two distinct samples. The formulas use standard errors built by adding components of the two groups without a covariance between pairs: **synthesis of the implicit conditions**, do not use these formulas as a procedure for paired measurements on the same element. The corpus examined here does not develop the paired test, even though a software screen shows its menu item.

For each comparison n1, n2, means, dispersions, populations and ways of collection are needed; it is necessary to know whether the difference of conditions comes with other changes. The significance of the difference does not by itself identify which factor is its cause.

### 5.2 Two means with σ1 and σ2 known

The table proposes the Z test:

\[
Z=\frac{\bar x_1-\bar x_2}{\sqrt{\sigma_1^2/n_1+\sigma_2^2/n_2}}
\]

for H0:μ1=μ2. The selection criterion is the justified knowledge of the two dispersions in the normal context proposed. Set the tail according to H1, compute the difference and its standard error, compare Z with the reference and also report the size of the difference. The family is present in the table, but not accompanied by a standalone worked example.

### 5.3 Unknown variances, assumed equal: t with pooled dispersion

**Question:** do the two means differ, in the model of a common dispersion? **Data:** two samples, n, mean and s for each. **Discriminating condition:** the equality of the variances is an assumption, not the automatic result of having two numerically close s or of having chosen the test.

The common estimate is:

\[
s_p^2=\frac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2},
\quad \nu=n_1+n_2-2.
\]

\[
SE_\Delta=s_p\sqrt{1/n_1+1/n_2},
\]

\[
CI_{\mu_1-\mu_2}=(\bar x_1-\bar x_2)
\pm t_{1-\alpha/2,\nu}SE_\Delta,
\qquad t=\frac{\bar x_1-\bar x_2}{SE_\Delta}.
\]

**Procedure:** define groups and direction, justify the common dispersion, compute pooled and degrees of freedom, build the interval of the difference or the test and compare with zero. If the difference is defined with respect to a threshold other than zero, that reference must be declared: the example and the table test zero.

**Durations example:** the figure reports n1=56, mean1≈939.72, s1≈29.69 and n2=50, mean2≈990.0, s2≈20.7. The worked solution rounds the difference to −50.2, estimates sp≈25.9 and uses 104 degrees of freedom. The interval illustrated is about [−60.2; −40.2]. It excludes zero and the sign indicates a lower mean duration in group 1. The difference in decimals between the slides is a rounding in the material.

**Limit of the case:** no verification of the equality of the variances is shown for these data. The demonstration remains conditional on the assumption declared, with the variant for unequal variances available in the following slide. Do not turn the case into a proof that the dispersion is equal.

### 5.4 Unknown and unequal variances: Welch formula

The variant uses:

\[
SE_\Delta=\sqrt{s_1^2/n_1+s_2^2/n_2},
\]

\[
\nu\approx
\frac{(s_1^2/n_1+s_2^2/n_2)^2}
{(s_1^2/n_1)^2/(n_1-1)+(s_2^2/n_2)^2/(n_2-1)}.
\]

The test uses the difference divided by this standard error; the interval uses the t quantile with the approximate degrees of freedom. The formula is documented, even though the name Welch does not appear in the extracted text: it is used here to identify the variant shown, not to add a different procedure.

**Selection criterion:** when the comparison does not assume a common dispersion, do not replace the two s with pooled. **Legitimate conclusion:** assess a mean difference keeping the dispersion estimates separate. **Limit:** the variant does not cancel requirements of sampling, comparison between populations or distributional adequacy.

### 5.5 Why not compare two separate intervals

The corpus devotes a standalone example to the error of deducing the difference from the overlap or not of the intervals of the single means. The question concerns the **difference** and its standard error. In the example with two groups of ten elements the separate intervals overlap, while that of the difference is about [−9.91; −0.41] and excludes zero. The result cannot be derived from the overlap of the two intervals alone.

The statement of the source "always use the interval of the difference" is relevant to this type of comparison. It does not imply that any problem among several groups, pairs or models is solved with the same pooled formula.

## 6. Inference on dispersion

### 6.1 Interval for a variance

The question is how uncertain the variance of the population estimated by s² is. In the path presented the chi-square distribution of

\[
\frac{(n-1)s^2}{\sigma^2}
\]

is used. The interval shown is:

\[
\left[
\frac{(n-1)s^2}{\chi^2_{1-\alpha/2,n-1}},
\frac{(n-1)s^2}{\chi^2_{\alpha/2,n-1}}
\right].
\]

The result concerns σ², in squared units. The conversion to σ requires the roots of the two endpoints, an algebraic and monotone deduction of the relation σ=√σ². The part on the variance is hidden in the presentations but was extracted as text; the formula is recoverable. The source does not develop a complete example nor explore the conditions of the distribution beyond the normal framework of the tests. Do not apply the formula independently of the model of the data.

### 6.2 Two variances: F test

**Question:** are the dispersions of the two populations compatible with equality? **Data:** two samples with n1, n2, s1² and s2². **Model presented:** normal distributions and comparison of the variances; the framework does not develop robust procedures for non-normal data.

The table provides:

\[
H_0:\sigma_1^2=\sigma_2^2,\quad
H_1:\sigma_1^2\ne\sigma_2^2,\quad
F=\frac{s_1^2}{s_2^2},
\]

with n1−1 degrees of freedom at the numerator and n2−1 at the denominator.

**Procedure reconstructed from the table and the general logic:** declare the order of the populations, compute F, compare it with the F distribution under H0 using the direction and α consistent and report the observed ratio. Swapping numerator and denominator changes F and the degrees of freedom: do not use the critical value of the first ordering for the second.

**Legitimate conclusions:** evidence of different dispersions in the model. **Not legitimate:** equating failure to reject with a demonstration of identical variances or using the result as proof of the cause of the change. The corpus proposes the before/after comparison of the variability as an operational question, but does not provide a complete F example with data and output in this source.

## 7. Inference on proportions

### 7.1 One proportion: approximate normal interval

**Question:** which fraction of the population is nonconforming? **Data:** d units with the event out of n observed, with event and denominator defined. The count concerns dichotomous units, not an arbitrary number of defects per unit.

The source proposes:

\[
\hat p=\frac dn,\qquad
CI_p=\hat p\pm z_{1-\alpha/2}
\sqrt{\frac{\hat p(1-\hat p)}n}.
\]

For n=150 and d=15, p̂=0.10 and the interval illustrated is [5.2%; 14.8%]. The width cannot be derived by using the same standard error as a continuous mean. The slides recall the rule np(1−p)>9 as a practical criterion of approximation. The rule is not an exact procedure and does not develop the cases of very rare events, d=0 or d=n; do not use the zero width produced by the formula in such extremes as proof of certainty. This caution follows from the formula and from its approximate nature.

In the second example 15 nonconforming out of 110 give p̂≈0.136 and a rounded interval [0.07; 0.20]. State the estimate with its denominator: 15 defectives out of 110 is not equivalent to 15%.

### 7.2 One proportion against p0: Z test

**Question:** does the proportion of the population differ from a reference value p0? The table provides H0:p=p0 and H1:p≠p0, with:

\[
Z=\frac{\hat p-p_0}{\sqrt{p_0(1-p_0)/n}}.
\]

The denominator of the **test** uses p0, the value under the null hypothesis; that of the interval above uses p̂. Do not swap them because both appear in a root. After verifying the binomial context and the approximation, choose α and tail, compute the statistic and interpret on the parameter of the population. The source does not provide here a standalone worked solution of the one-proportion test nor an exact binomial alternative.

### 7.3 Two proportions: interval of the difference

**Question:** how much do the nonconforming fractions of two populations differ? **Data:** d1/n1 and d2/n2, selection and definition of the event comparable. The formula of the interval is:

\[
(\hat p_1-\hat p_2)\pm z_{1-\alpha/2}
\sqrt{\frac{\hat p_1(1-\hat p_1)}{n_1}
+\frac{\hat p_2(1-\hat p_2)}{n_2}}.
\]

**Worked example:** first sample 15/110≈0.13636, second 20/220≈0.09091. The difference is about 0.04545, that is 4.545 percentage points; the output at 95% shows [−0.029083; 0.119992]. It includes zero. The material concludes that a difference in defect rate cannot be asserted at that level. Equivalence of the suppliers does not follow, nor that the difference is small enough to be irrelevant at the operational level.

### 7.4 Two proportions: test with common estimate under H0

For H0:p1=p2, the table defines:

\[
\hat p_0=\frac{d_1+d_2}{n_1+n_2},
\qquad
Z=\frac{\hat p_1-\hat p_2}
{\sqrt{\hat p_0(1-\hat p_0)(1/n_1+1/n_2)}}.
\]

**Choice and procedure:** use the common estimate in the equality test proposed, keeping the samples distinct, check the adequacy of the approximation, choose the direction before reading the result and apply the standard normal under H0. The test and the previous interval do not use exactly the same standard error: do not state that every number of theirs is interchangeable. The material does not develop all the cases in which the approximation differs from exact procedures.

**Conclusions not legitimate:** attributing the difference to the supplier alone if groups and periods also differ in other factors; confusing a difference in percentage points with a relative reduction; generalising to units that do not belong to the population sampled.

## 8. Logic of the hypothesis test

### 8.1 H0, H1 and direction

The hypotheses concern parameters of the population. The source distinguishes absence of difference and alternative with difference, increase or decrease. For a mean:

| Question | Hypotheses |
|---|---|
| Is it different from the reference? | H0:μ=μ0; H1:μ≠μ0 |
| Has it decreased? | H0:μ≥μ0; H1:μ<μ0 |
| Has it increased? | H0:μ≤μ0; H1:μ>μ0 |

The slides of the one-sided example sometimes write H0 as an equality, using the boundary value for the distribution of the test, while slide 76 represents the whole complement of the alternative. The distinction remains explicit. The one-sided question is justified by a predefined directional objective, not by the wish to obtain significance after seeing the sign. This last caution is a synthesis of the sequence that formulates the hypotheses before drawing the sample.

### 8.2 Procedure in seven steps

The visual content reconstructs:

1. Identify the variable and the parameter of interest.
2. Formulate H0 and H1.
3. Choose the risk α.
4. Build the statistic, with a distribution known under H0 in the model chosen.
5. Define the critical region consistent with tail and α.
6. Draw the sample and compute the observed value.
7. Reject or fail to reject H0 according to the position with respect to the critical region, and translate the result to the problem.

α is the probability, under H0, of falling in the rejection region of the procedure. The source frequently uses 0.05 and also 0.01: these are choices of risk, not a universal obligation. A two-sided test splits the critical area between the two tails; a one-sided one puts it in the relevant tail.

### 8.3 The strength example: failure to reject

Baseline mean 70.7 kPa and known σ 3.2; five trials after a change of composition produce 69.5; 76.4; 67.4; 70.7; 78.0, with mean 72.4. The objective is to increase the strength, so H1:μ>70.7. Under H0 the standard error is 3.2/√5≈1.43. With α=0.05 the threshold of the mean is about 73.05. Since 72.4<73.05, H0 is not rejected.

The sample has a higher mean, but the evidence does not reach the level chosen for the model. The source itself uses the wording "do not reject" in the chart; the final sentence that the change "does not lead to an increase" is stronger. The sustainable conclusion is **increase not demonstrated by these trials**, with σ assumed known and conditions declared. The absence of an effect is not demonstrated.

### 8.4 p-value: definition and conflicts of the sources

The first definition of slide 78 is the probability, **if H0 is true**, of obtaining a statistic equal to or more extreme than the one observed, in the direction of the alternative. The chart represents the tail area. The rule proposed compares the p-value with α and rejects H0 if it is smaller.

In the same slide a reformulation follows as the probability of being wrong in rejecting H0 "given the sample"; another source goes so far as to define it as the probability that H0 is true. These sentences are not equivalent to the definition conditional on H0 provided by the corpus. **They are not adopted.** This is not a silent correction with external sources: the distinction is reconstructed from the explicit definition and from the critical regions of slides 70–78.

With p≥α do not reject H0; with p<α reject H0 according to the risk and the model chosen. Do not turn p into a probability of the cause, size of the effect or measure of its usefulness. Do not describe the alternative as "proven true" in an absolute sense: the source explicitly represents a risk of error in the decision.

## 9. Type I and II errors and power

The matrix of the corpus distinguishes decision and true state:

| State and decision | Outcome |
|---|---|
| H0 true, rejected | Type I error, α |
| H0 false, not rejected | Type II error, β |
| H0 true, not rejected | Correct decision, 1−α |
| H0 false, rejected | Correct decision, 1−β |

The probability 1−β identifies the ability of the procedure to detect the alternative considered. The corpus provides the matrix and the DOE notes define power as the probability of recognising a significant factor when it is, but it does not develop a complete path to compute β, power with respect to a minimum effect or the sample size of a comparison by means of power. The sampling formulas for estimating a mean or proportion with ±Δ do not automatically replace the sizing of a comparison test.

Failure to reject may also depend on insufficient information. The example with two groups of twenty elements and means of five and six time units shows that means and n are not enough: the dispersion is needed. The original case uses a health-care context; only its statistical lesson is kept here and no clinical indications are drawn.

## 10. Normality and equality of variances: different checks

The table in slide 81 presents a chi-square test for normality with statistic:

\[
\chi^2=\sum\frac{(f_{observed}-f_{expected})^2}{f_{expected}}.
\]

The content available does not specify sufficiently construction of the classes, expected frequencies, treatment of the estimated parameters or degrees of freedom to carry out a reliable standalone procedure. **Partial coverage:** the name and the statistic are present, the complete procedure is not. Do not use the formula alone as a conclusive protocol.

Another source instead develops the probability plot and recalls Anderson–Darling; the regression sources treat normality of the residuals and Shapiro–Wilk. The normality of the outcomes, that of the errors/residuals of a model and the equality of the variances between groups are not a single requirement. Choose the check with respect to the concrete procedure, do not apply a normality test indiscriminately to every column.

The F check concerns equality of the variances and does not prove normality. Failure to reject a normality test does not demonstrate exact normality. These are deductions from the difference of the hypotheses and from the logic of failure to reject declared in the corpus.

## 11. Operational scheme of choice

| Question and information | Documented path | Discriminating condition |
|---|---|---|
| One mean against a reference, known σ | Z / normal CI | Distribution and known σ justified |
| One mean, unknown σ | t / t CI | s from the sample, degrees of freedom and normal model |
| Two means, both σ known | Z of the difference | Two samples and known dispersions |
| Two means, unknown σ, common dispersion assumed | pooled t | Assumption of equality of the variances |
| Two means, unknown and unequal σ | t with separate standard error and approximate degrees of freedom | Do not impose a common dispersion |
| One variance | Chi-square CI | Model that justifies the distribution of the statistic |
| Two variances | F | Normal conditions indicated by the material |
| One proportion | Approximate CI; Z against p0 | Dichotomous data and adequate approximation |
| Two proportions | CI of the difference; Z with common estimate under H0 | Comparable samples, denominators and approximation |

Before the choice, check whether the data are independent or paired and whether two groups or more groups are of interest. **Gaps of this core of sources:** paired tests, equivalence/non-inferiority, exact tests, non-parametric procedures, correction for multiple comparisons and power are not developed operationally here. ANOVA is recalled elsewhere in the corpus and links to the experimental models of Improve; it is not reconstructed from the menu item alone.

## 12. ANOVA in the material: verifying the effects of an experiment

### 12.1 Question, data and documented field of application

Analyze recalls ANOVA among the tools for validating causes; the operational treatment actually available is mainly in the DOE of Improve. The question is whether the variation associated with factors and interactions of the model is distinguishable from the experimental error. A measured response, levels of the factors and design of the runs are needed; replicates provide information on the variation at the same configuration. A complete protocol of one-way ANOVA with post hoc comparisons is not reconstructed from the menu item alone.

### 12.2 Essential procedure and reading of the table

1. Identify the design and the model consistent with it, including the relevant interaction terms.
2. Recognise in the table the rows of model, effects, error and total; distinguish their questions.
3. Read degrees of freedom (DF), sums of squares (SS), mean squares (MS), F and p-value. In the reports shown MS=SS/DF and F compares the mean square of the term with that of the error.
4. Compare the p-value with the risk chosen, keeping main effect, interaction and overall test separate.
5. Interpret direction and size by means of coefficients and charts, then verify the residuals and the hierarchy of the model.

It is a **reconstruction of the reading of the outputs**, supported by the tables, not a general derivation of all ANOVA variants. The experimental models adopt the framework of errors and diagnostics treated by the regression sources: distribution of the residuals, dispersion with respect to the predicted values and structure in the order of observation. The design and the execution must make that framework sensible.

### 12.3 Example and permitted conclusions

In the 2³ factorial on roughness, the full model has 7 DF, SS=6401.17 and MS=914.45; the error has 16 DF, SS=773.33 and MS=48.33. The ratio is about F=18.92, with p rounded to 0.000. However speed alone has p=0.729, while the angle×speed interaction has p rounded to 0.000. The overall test does not make every single term significant; the test of the main effect does not make speed irrelevant in the presence of the interaction.

In the reduced hierarchical model, the lack of fit compares a part of the error with the pure error and shows p=0.119. At the 0.05 level the test does not provide sufficient evidence of lack of fit; this does not demonstrate that the model is exact. In the case with centre points, a significant curvature row instead motivates extending the design to quadratic terms. The design and the complete cases are in Improve.

**Limits:** a small p does not measure the practical usefulness of the effect; printed p=0.000 is not zero probability; an interaction prevents treating the main effect always as a constant effect in all conditions. The corpus does not develop multiple comparisons, post hoc tests, corrections for unequal variances in ANOVA or a general protocol for non-normal data. These gaps remain distinct from the comparisons of two means already documented.

## 13. Interpretation and DMAIC decision

A usable result must contain question, populations, design, parameter, hypotheses and direction, α, method and assumptions, estimate of the effect and interval when available, outcome and practical consequence. The structure is a synthesis of the operational–statistical–operational translation of the sources.

If the difference is supported, verify whether the size matters for the CTQ and whether the design allows attribution to the factor. If it is not supported, distinguish absence of evidence from null effect, consider the width of the uncertainty and conditions not represented. If the assumptions are not justified, limit the conclusion and resume the measurement or the design. A significant test does not make an intervention mandatory, and a non-significant test does not authorise discarding a cause with certainty.

The treatment does not introduce external verifications to fill missing procedures and does not turn the thresholds of the course into general prescriptions.
