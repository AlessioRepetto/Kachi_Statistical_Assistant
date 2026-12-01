# Analyze: correlation, simple regression and multiple regression

## 1. What a model allows us to know

Correlation and regression study relations between variables. In the DMAIC path they help verify whether a candidate X is associated with the CTQ and describe how much Y changes under the conditions observed. The corpus explicitly separates association and causality and requires plotting the data before interpreting the regression.

Three questions must remain distinct:

- **Association:** do X and Y vary together, and with what shape?
- **Model and prediction:** does a function describe the data with an error compatible with the intended use?
- **Causality:** does changing X produce the hypothesised change in Y, or does the association depend on other conditions?

The second and third questions are not settled by a high r. The source gives an example in which temperature and attendance of a place explain an apparent association between two counts: the observed link does not justify intervening on one of the two variables as the cause of the other.

The treatment derives from the relevant regression sources, with another source as introductory example. The cases with 90 and 45 observations are kept separate, because coefficients, outputs and diagnostics do not coincide. The inconsistencies found are made explicit, without replacing them with external data.

## 2. Scatter plot and stratification

### 2.1 Data and construction

Pairs Xi,Yi referring to the same unit or to the relevant condition are needed. Traceability links the measures; two columns taken from non-corresponding populations or periods do not automatically describe the relation sought. Before the calculation define response, regressor, unit and conditions of collection. This preparation links the traceability requirement of Measure to regression.

Plot the pairs with X on the abscissa and Y on the ordinate. Observe direction, shape, dispersion, groups and isolated points. The figures of the corpus distinguish growth, absence of linear trend and decrease. Inspection must precede the use of the line: the same set of summary indices can accompany different configurations.

### 2.2 Stratification can change the reading

The figure with 50 aggregated observations shows a poorly structured cloud. Distinguishing two groups of 25 observations, two increasing trends emerge. The lesson is to preserve the identity of the groups: an effect can be hidden by aggregation. Do not conclude that the groups have the same line or the same mechanism without verifying it.

### 2.3 Outliers and non-linear shape

The table of four scatter plots shows an approximately linear relation, a curve, a point that strongly modifies the line and a point that almost alone creates an association. The notes ask to check possible recording errors. The point must not be eliminated because it worsens the result: first identify its origin and whether it belongs to the conditions studied.

The figure shows concretely why a line and R² are not enough. A curved trend can retain a non-negligible linear coefficient; an anomalous value can dominate the estimate. If the structure requires another model, the source distinguishes higher-order models; it does not provide an automatic rule for choosing any transformation.

## 3. Pearson coefficient

### 3.1 Definition and interpretation

The formula verified visually is:

\[
r=\frac{s_{XY}}{s_Xs_Y},\qquad
s_{XY}=\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar x)(y_i-\bar y),
\]

with sX and sY sample standard deviations. The notation of the slides also uses σ for these quantities, but the denominator n−1 and the sample means are explicit.

The sign describes the direction of the linear association; the absolute value describes its strength. The figures include r=±1 as cases of perfect alignment, even though some slides write the interval with strict inequalities. Another source includes the extremes: the typographical contradiction must not be reproduced as exclusion of the perfect cases.

r≈0 means absence of **linear** association detected by this coefficient, not absence of any relationship. The caution also derives from the curved figure of the table of abuses. If sX or sY is zero the ratio is not defined, a mathematical condition of the formula: an X without variation does not allow estimating this relation.

### 3.2 Scales of strength and limits

The corpus proposes descriptive bands of strength, from absent/weak to strong, with r between 0 and 1 and the corresponding R². They are guidelines of the presentation: they do not establish a universal threshold of usefulness. For negative associations the strength must refer to the modulus and the direction be kept separate. Do not define certain "absence" of relation because |r| falls below a descriptive threshold.

r is not the slope of the line: the latter depends on the units and the dispersions of both variables. Nor is it the share of variability explained: that is R² in the relevant model.

## 4. Simple linear regression and OLS estimation

### 4.1 Model, coefficients and error

\[
Y_i=\beta_0+\beta_1X_i+\varepsilon_i,
\qquad
\hat Y_i=b_0+b_1X_i,
\qquad
e_i=Y_i-\hat Y_i.
\]

β0 and β1 are unknown parameters; b0 and b1 are estimates. The intercept is the value of the line at X=0; the slope is the change of the estimated response for one unit of X. The residual is the deviation of the datum from the estimated response. The source sometimes uses "error" and "residual" in the same definition: here the term of the model and the deviation computed on the data are distinguished.

Interpreting the intercept on the process requires that X=0 have a meaning and that the use remain consistent with the domain of the model. A line that mathematically passes through X=0 does not authorise treating that value as an observed performance if it lies outside the data.

### 4.2 Least squares

OLS chooses the coefficients that minimise:

\[
SSE=\sum_{i=1}^{n}(Y_i-b_0-b_1X_i)^2.
\]

For the line with intercept:

\[
b_1=\frac{s_{XY}}{s_X^2}=r\frac{s_Y}{s_X},
\qquad
b_0=\bar Y-b_1\bar X.
\]

The source represents the vertical distances, their square and the minimisation. Do not confuse the operation with minimising perpendicular distances or deviations in X: the model specifies Y as the response.

The properties listed include zero sum of the residuals, equality of the means of observed and fitted values and passage of the line through (X̄,Ȳ). They are properties of the OLS fit with intercept presented. The zero mean residual is therefore a consequence of the estimation; it is not by itself a check of adequacy or absence of structure.

### 4.3 Linearity in the parameters and order of the model

The sources distinguish order, the maximum exponent of the regressor, and type, the dependence on the coefficients. The model β0+β1X+β11X² is of second order but linear in the coefficients. This distinction avoids identifying "linear" only with a line in the X,Y space. The corpus does not develop in this section a complete procedure for all the models that are non-linear in the parameters.

## 5. Three separate checks: accuracy, significance and adequacy

The presentation requires three different examinations. The term "accuracy" is that of the sources for the descriptive capacity/error of the fit. It must not be understood as a prediction already validated on new data.

| Examination | Information to read | What it does not demonstrate |
|---|---|---|
| Descriptive accuracy | R², adjusted R², MSE or residual error | Causality or out-of-sample validity |
| Significance | Tests and intervals of the coefficients, overall output of the model | Useful size of the effect or assumptions satisfied |
| Adequacy | Residuals, normality, homogeneity of dispersion and structure | Causal completeness of the model even if the checks detect no anomalies |

### 5.1 R² and adjusted R²

In the model with intercept illustrated:

\[
R^2=\frac{SSR}{SST}=1-\frac{SSE}{SST},
\]

where SST represents the total variability, SSR that described by the fit and SSE the residual one. In simple regression with intercept R²=r². The first measure loses the sign: r=−0.5 corresponds to R²=0.25; a perfect decreasing line has r=−1 and R²=1. Do not extend the identity r² to a single regressor of a multiple model.

**Error in the intermediate formulas:** example A, slide 19–20, writes b1 instead of b1² in the contribution to the variance of b1X. The same problem recurs in example B, slide 64–65. The same slides then report r²=b1²sX²/sY². The intermediate formula is therefore internally inconsistent and is not copied as a valid identity. The indication of the square derives from the algebraic comparison between expressions present, without external verification.

For n observations and k regressors, excluding the intercept:

\[
R^2_{adj}=1-(1-R^2)\frac{n-1}{n-k-1}.
\]

Example B uses p as the total number of parameters, therefore n−p at the denominator: declare which count is being used. The sources introduce adjusted R² because adding regressors can increase R² without justifying the more complex model. Do not choose every time the model with the highest raw R².

### 5.2 Residual error and units of the response

The source defines the standard error as the root of the sum of squares of the residuals divided by the degrees of freedom:

\[
s_e=\sqrt{\frac{SSE}{n-k-1}},\qquad MSE=s_e^2.
\]

For a simple line the degrees of freedom are n−2. se has the units of Y and helps assess the error with respect to the decision. A high R² does not by itself say whether the error in euros, minutes or dimensions is acceptable. The assessment with respect to the CTQ is an operational synthesis of the fit metrics and of the project objective.

### 5.3 Coefficients: t, p-value and intervals

The sources test H0:βj=0 against H1:βj≠0. The outputs report coefficient, standard error, t, p-value and 95% interval. The ratio is tj=bj/SE(bj); for simple regression the reference distribution has n−2 degrees of freedom. An interval that does not contain zero and a p-value below the risk chosen support the exclusion of zero for that parameter in the model and under the conditions assumed.

Slide 33 prints formulas of the standard errors but calls s² "variance of the experimental Y"; slide 30 instead defines the residual error from the residuals and the degrees of freedom. Do not indiscriminately replace the residual error with the total variance of Y. The conflict is recorded; to read the examples the SE/t/interval columns actually reported are used.

The presentations suggest eliminating a non-significant term. It is the reduction rule of the course, to be contextualised: a high p does not demonstrate an exactly zero coefficient and removal requires a new estimate and a new examination of the model. The case shows precisely a new equation after the reduction.

**Clarification provided by the DOE:** a hierarchical model keeps the main factors of an interaction that is kept. In the roughness case, Vel stays although not significant because Ang×Vel is significant; in the catapult case a non-significant pair stays because it appears in the significant triple. The simplified elimination rule must therefore not be applied indiscriminately. The principle and the examples are explored in Improve.

The tables also show F and the corresponding overall significance. Do not confuse that column with the p-value of a single coefficient. **Limit:** the general null hypothesis printed in slide 38 of example A, and slide 80 of example B, equates the coefficients to each other without explicitly completing "equal to zero", while H1 cites a nonzero coefficient. The wording is not complementary and requires clarification; no reliable standalone protocol of the global test is derived from it.

## 6. Assumptions and residual analysis

### 6.1 Normality is conditional on X

The figure of the assumptions shows distributions of Y **at fixed values of X**, centred on the line and with the same dispersion. The normal requirement illustrated therefore concerns the conditional model of the error/response, not the obligation that X and the marginal distribution of Y both be normal.

The constancy of the standard deviation is homoscedasticity. If the dispersion changes systematically with X, the figure hypothesised does not describe the behaviour. The slides name it and include it in adequacy, but do not develop a complete procedure with a specific test and remedy for heteroscedasticity. Flag the limit instead of adding an external method.

### 6.2 Documented checking procedure

1. Compute residuals observed−fitted.
2. Plot them in the order of the observations and by histogram.
3. Assess structure, centring and dispersion.
4. Examine probability plot or Q–Q plot.
5. Apply the normality test shown and interpret H0 with the caution of failure to reject.
6. If problems emerge, verify the measurement, the structure of the model and possible missing factors.

The sources ask for residuals randomly distributed around zero. Do not call a sequence random merely because it has zero mean: the mean can be zero by OLS construction. The chart by observation can show structure, but the corpus does not provide a complete procedure for an autocorrelation test nor does it demonstrate independence in every example.

### 6.3 Q–Q plot and Shapiro–Wilk

In the simple model of example A the Q–Q plot shows a systematic deviation and Shapiro–Wilk reports W=0.944, p<0.001. The source rejects the normality of the residuals. In the following case it reports W=0.983, p=0.312, and a configuration closer to the line. The prudent conclusion is that this check does not show a deviation at the level chosen, not that all the assumptions of the model are demonstrated.

Example B reports for its own case p=0.001 in the simple model and p=0.234 after adding the factor. Do not use p=0.312 as a result of the dataset of example B.

The material proposes two explanations for non-normal residuals: wrong measurement or incomplete model. These are leads for investigation, not an exhaustive demonstrated classification. Do not deduce from the histogram which factor is missing; it is necessary to go back to the process and verify the new hypothesis.

## 7. Example of simple regression: price and distance

### 7.1 Example A: 90 observations

The response is price per m², the X is distance from the sea in km. The line shown is about:

\[
\widehat{Price/m^2}=3477-964\,Distance.
\]

The coefficient means an estimated change of about −964 euro/m² per km in the model, not a causal relation nor a prediction without error for each property. R² of the output is about 0.5509 and the coefficients are indicated as significant with intervals that do not contain zero. The model therefore describes about 55% of the sample variability according to that output; the residuals however show problems of adequacy.

**Internal discrepancies:** slide 27 prints r=−0.752, while R²=0.5509 and the Multiple R of the output are about 0.7423; r² of the printed value does not coincide with that R². Slide 10 cites r≈−0.74. In the table of slide 29 the printed standard error also appears not consistent with the residual MSE and the definition of slide 30. These numbers are not merged into a single verified result. The model is used to learn the interpretation, not as a numerical example free of defects.

### 7.2 Example B: 45 observations

The line is about 3495−980×Distance. The table reports Multiple R≈0.7524 and R²≈0.5662, consistent with each other; the comment of the same slide instead declares 47.4%. **The comment does not match the table.** The guide keeps the discrepancy and attributes 56.6% to the table actually seen, without presenting it as a recalculation of original data not provided separately.

The intercept describes the estimated value at distance zero, the coefficient of distance the variation in the model; the p-value of the coefficient concerns the exclusion of zero, not a complete explanation of the market or a general real-estate valuation. Here too the check of the residuals leads to looking for further factors.

## 8. Multiple regression and interactions

### 8.1 Model and interpretation of the coefficients

\[
Y=\beta_0+\beta_1X_1+\cdots+\beta_kX_k+\varepsilon.
\]

The source introduces the qualitative class of the property, coded on a scale from 1 to 10, in addition to the distance. The model can describe the relation of one X with Y holding the other included X fixed. This reading derives algebraically from the additive equation: it does not imply control of factors that are not in the model nor causal independence of the regressors.

The choice of treating the 1–10 scale as numerical is that of the teaching case and assumes an effect per increment of the coding in the model. The corpus does not provide here a complete protocol for coding nominal variables, comparing ordinal codings or automatic selection of the regressors.

### 8.2 Interaction: the effect of one X depends on the other

The model includes the product Distance×Class. If

\[
\hat Y=b_0+b_DD+b_QQ+b_{DQ}DQ,
\]

the effect of distance at fixed class is bD+bDQQ. It is an algebraic deduction of the interaction term shown, which links this regression to the interaction charts of the Multi-Vari. A single coefficient bD does not summarise the effect of distance for all the classes when the product is kept.

### 8.3 The numerically consistent path of example B

With 45 observations, the model with the product is about:

\[
\hat Y=2939-1140D+105Q+26DQ.
\]

The table reports R²≈0.9545, adjusted R²≈0.9512 and p of the product≈0.115. The source removes the product because it is not significant in the model at the level chosen and re-estimates:

\[
\hat Y=2829-1000D+126Q.
\]

The reduced output reports R²≈0.9516 and adjusted R²≈0.9493, with 45 observations. The raw R² decreases slightly when a term is removed; the fit remains much higher than that of the model with distance only.

The new estimate of all the coefficients is important: it is not enough to delete "26DQ" from the previous equation leaving the other terms unchanged. The example supports a reduction and a new examination of the residuals. The non-significance of the product does not demonstrate its physical non-existence; it qualifies the evidence available in the model.

**Example of calculated use:** with the rounded coefficients of the reduced model, D=1 km and Q=5 give 2829−1000+630=2459 euro/m². It is a demonstrative algebraic substitution, not an observed quotation. It requires that the combination be relevant to the range of the data and does not by itself provide the uncertainty of an individual prediction.

### 8.4 Variant of example A and the comparison that remains unresolved

Example A shows the model with the product about 2932−1084D+105Q+16DQ, with p of the product≈0.251 and R²≈0.9184; the reduced one is about 2766−993D+124Q with R²≈0.9271. Both outputs report 90 observations and the same total sum of squares, but the reduced one reports lower SSE. This contrasts with the behaviour described by the same sources for nested OLS models on the same data.

It cannot be established from the slides whether data, calculations or table changed. The guide keeps both equations as a variant of the material, but **does not use the increase of R² after the removal as demonstration of superiority of the reduced one**. Moreover the residual chart of slide 42 presents an observation axis that reaches about 50, while the summary of the fit counts 90: the alignment between fit and diagnostics is not completely verifiable.

## 9. From significance to adequacy for a decision

A useful regression requires answering these questions separately:

1. **Is the shape plausible in the data?** Examine dispersion, groups, curve and influential points.
2. **Does the fit describe a useful share of the variability?** Read R² and adjusted R² in the relevant model and the error in units of Y.
3. **Are the coefficients sufficiently distinct from zero?** Read estimates, SE, p and intervals, keeping the conditions and levels chosen.
4. **Are the residuals compatible with the assumptions checked?** Distinguish normality, constant dispersion and structure in the order of the observations.
5. **Is the relation applicable to the case to be decided?** Verify range of X, population, combinations of factors and relevance of the measurement.
6. **What supports a causal conclusion?** Go back to the process and to the verifications of the causes, instead of replacing them with the fit.

It is a synthesis of the review in three dimensions and of the abuses of regression.

A significant model can explain only part of the variability and have residuals incompatible with the framework assumed; the simple cases illustrate it. A model with high R² can be based on non-representative data or on a dominant point. Do not automatically declare it adequate because "p<0.05" or "R²>90%".

## 10. Extrapolation, generalisation and prediction

The sources define three abuses:

| Abuse | Necessary check |
|---|---|
| Extrapolation | Do not use the model without further evidence for X far outside the observed range |
| Generalisation | Verify that the data represent the population on which one wants to decide |
| Causality from association | Do not conclude X causes Y from the correlation/regression result alone |

To use a prediction, document units and codings, population, ranges of the factors and version of the equation. The model describes the estimated response and leaves a residual error. **Gap:** the regression corpus examined here does not develop complete formulas of individual prediction intervals, validation on new data or out-of-sample comparison. A good fit on the sample is not the demonstration of future predictive capability. The guide does not fill the gap with an added algorithm.

## 11. Technical limits and topics not developed

Beyond the numerical conflicts already made explicit, the following are not developed as standalone procedures in the regression sources: multicollinearity and VIF, quantitative influence diagnostics, tests and remedies for heteroscedasticity, autocorrelation, complete handling of missing data, automatic selection and predictive validation. The presence of several regressors in the equation is not equivalent to the treatment of such problems.

The diagnostic of normality is documented; normality must not be converted into the sole requirement of adequacy. The suggestion to eliminate every non-significant coefficient is limited by the principle of failure to reject, by the need for a new estimate and by the hierarchy explicit in the DOE sources. The incomplete global hypothesis printed, the variance formulas with missing square and the inconsistent numbers of the examples remain open.

The document makes it possible to choose, read and criticise the tools actually illustrated. When a decision requires one of the missing procedures, the gap of the corpus must be declared or an external integration separately authorised; do not present a procedure reconstructed from general knowledge alone as if it were taught by the slides.
