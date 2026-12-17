# Kachi — User Guide

*Statistical process analysis.*

This guide describes the behavior currently implemented in the application. It distinguishes three kinds of functionality:

- **dataset pages**, which operate on the DataFrame loaded through Data Upload;
- **structured manual tools**, such as Cause & Effect Matrix and FMEA, which use information entered directly on their page;
- **AI Assistant capabilities**, which can execute only explicitly registered and validated analyses (44 capabilities covering the functions of pages 01–14), while also answering page-usage questions from this guide.

The application supports analytical work but does not replace process knowledge, measurement-system evaluation, experimental discipline, or expert review.

<!-- help-topic:home -->
## Home

### Purpose

The Home page summarizes the available areas and shows whether a dataset is available in the current Streamlit session. Use the sidebar to navigate. The page does not calculate statistics.

### Recommended workflow

1. Open **01 — Data Upload & Preparation** and load the observations you want to analyze.
2. Inspect types and data quality in **02 — Data Overview**.
3. Use graphical and statistical pages that match the question and data structure.
4. Save useful analyses with **Add to report**.
5. Assemble and export the selected material in **14 — Report Builder**.
6. Use **15 — AI Assistant** for documented usage help, for one of its registered executable analyses, or for a **Statistical Assessment** of a question on your data.

### Important session behavior

The uploaded DataFrame is held in `st.session_state["data"]`. Loading another file replaces the active dataset for subsequent pages. Structured tools such as Cause & Effect Matrix and FMEA maintain their own page-specific inputs and do not automatically transform the uploaded dataset.

<!-- help-topic:user_guide -->
## User Guide

### Purpose

The User Guide page renders this document inside the application. It is the authoritative usage source for manual pages and is also indexed by the AI Assistant.

### How to use it

- Search within the browser page for a page name or method.
- Follow labels exactly as they appear in the UI; many analytical controls are in the left sidebar.
- Review the **Limitations and common mistakes** subsection before interpreting a result.
- Ask the AI Assistant questions such as “How do I select the measurement for capability?” or “Why does Cause & Effect Matrix not use my uploaded data?” The assistant maps the question to one or more approved guide sections and returns that documented content.

The guide does not authorize analysis. A help answer and an analytical execution follow separate graph paths.

<!-- help-topic:data_upload -->
## 01 — Data Upload & Preparation

### Purpose and data source

This page creates the active session dataset. It accepts CSV, XLSX, and XLS files supplied by the user. Other formats are not supported.

### CSV workflow

1. Select the file with **Upload file**.
2. In the sidebar choose the actual delimiter: comma, semicolon, tab, or pipe.
3. Choose the decimal separator (`.` or `,`). An incorrect choice can leave numeric measurements typed as text.
4. Select UTF-8, Latin-1, or CP1252 encoding. A UTF-8 decode failure falls back to Latin-1.
5. Keep **Clean column names** enabled to strip spaces, replace empty/unnamed headers, and make duplicate names unique.
6. Keep **Try automatic type conversion** enabled when object columns should become numeric or dates; the **Dates** options below it appear only then (see «Date options»).

### Excel workflow

Choose the worksheet and the zero-based header row. The page reads the selected sheet only. Legacy XLS support requires the declared `xlrd` dependency; XLSX uses `openpyxl`.

### Automatic conversion rule

An object column is converted to numeric only when more than 95% of its values convert successfully; the other values become missing. Mixed units, symbols, or inconsistent decimal formatting can prevent conversion. Otherwise the page tries to read the column as dates with strict formats: year-month-day (with or without a time, seconds, fractions of a second, a `T` and a time zone; the precision may vary within the column), year/month/day, and day/month/year or month/day/year with `/`, `-` or `.`, with or without a time. The column becomes a date column only when one format reads every non-empty value, and the values are never changed: no cell becomes missing. A column read only in part, a column where every day and month are at most 12 (the order of day and month cannot be told), and a column with different time zones stay text. With Auto, numbers such as `2026` or `20260302`, dates written with month names or two-digit years, and times alone are not read as dates. Excel cells that are already dates arrive as dates and are left unchanged.

### Date options

The sidebar section **Dates** (CSV and Excel) sets how dates are read; the page is recalculated at every change.
- **Date format**: **Auto** (the rule above) or one common format, shown with an example and its Python codes (for example `31/12/2026 (%d/%m/%Y)`, also with a time or a two-digit year); a chosen format is the only one tried on every text column, and a column it does not read entirely stays text. **Written by hand (Python codes)** accepts any format made of the listed codes (`%d` day, `%m` month, `%Y` four-digit year, `%y` two-digit year, `%H` hour, `%M` minutes, `%S` seconds, `%f` fraction, `%z` time zone, `%b` English month name, `%I` with `%p` for AM/PM); a format without year, month and day, or with an unknown code, is refused with a message and Auto is used until it is valid. Two-digit years are read as 1969-2068.
- **When day and month are ambiguous** (Auto only): **Keep as text and warn** (initial choice: no date is guessed), **Day first** or **Month first**.
- **Derived date columns** (none at the start), added at the end of the dataset with the source name and an English suffix. Four **periods** hold the start of each period, so two different days, weeks, months or hours never share a value and the column can group rows or order a chart: **Calendar date** (`_date`), **Week starting on Monday** (`_week_start`), **Month with its year** (`_month_start`), **Hour with its date** (`_hour_start`); calendar date and hour are made only from dates with a time. The other parts are whole numbers, marked «(repeats every …)» in the list: year (`_year`), quarter (`_quarter_number`), month (`_month_number`), ISO week (`_week_number`), day of the month (`_day_of_month`), weekday, 1 = Monday (`_weekday`), hour of the day (`_hour_of_day`), minute (`_minute_of_hour`). They are exact calendar values computed from the dates, not observations; hour and minute are made only from dates with a time, and a name that already exists is never overwritten. They are made also from Excel columns that are already dates. See also «Data per period and summary tables».

**Choices for one column** (under the **Date columns** summary) replace the general options for one column only; the page is recalculated at every change. Choose the **Column** (the text columns left by the number conversion and the columns that are dates), then **Reading of this column** (**As the general options** at the start, **Auto**, one common format, **Written by hand (Python codes)** or **Keep as text**), **When day and month of this column are ambiguous** (with Auto only) and **Own derived columns for this column**; for a column already dates in the file only its derived columns can be chosen, and number columns have no choice. An invalid format written for a column is refused with a message and the general options are used for it. A table lists the choices made and **Reset the choices of every column** clears them; they are kept while the same file stays loaded and cleared by another file. The summary says «the choice made for this column was used» or «kept as text by the choice made for this column», and a format chosen for a column that reads none of its values is reported.

### Outputs and checks

The page shows a 50-row preview and, under it, **Date columns**: one line per column read as dates (with the format found), left as text (ambiguous, read only in part with the number of values not read, or with different time zones) or already dates, the derived columns created or skipped, and a table with two texts of each column and how they were read (for a column read in part, two texts that were not read). Then inferred broad types, missing percentages, distinct counts, and data-quality messages for high missingness, duplicates, constant columns, and quasi-constant columns. **Download current dataset as CSV** exports the prepared DataFrame. The assistant's dataset profile marks the derived columns with their source column and calendar part.

### Limitations and common mistakes

- The page does not impute missing values or delete duplicates/outliers.
- A successful upload does not mean the data are suitable for every analysis.
- If a measurement does not appear in later numeric selectors, return here and verify delimiter, decimal separator, symbols, and type inference.
- Reloading another file replaces the active dataset; report items already saved remain separate.

### AI Assistant availability

The file is loaded from this page or from the **Dataset** panel of the assistant page (CSV, XLSX, XLS only; the chat never loads a file by itself). The panel prepares the file as this page does: **Clean column names** and **Try automatic type conversion** are on at the start, with the same **Dates** options and, under the preview, the same **Date columns** summary and table and the same **Choices for one column** (kept apart from those of this page); nothing is used until you press **Use as shared dataset**. In the chat, cleaning column names and converting types are explicit actions: the assistant prepares a copy of the current dataset with the initial date options and describes every change, including the date columns converted and those kept as text (never their values); the date options are chosen only in the panel, and the shared dataset changes only when you ask to apply the copy. The current dataset can be offered for download from the **Download** panel. Which chat functions exist for each page is derived from the capability registry when the assistant explains a page.

<!-- help-topic:data_overview -->
## 02 — Data Overview

### Purpose and data source

This page profiles the active uploaded dataset. It requires `st.session_state["data"]` and stops with a message when no dataset exists.

### What is displayed

- dataset rows, columns, and source filename;
- inferred type, original dtype, non-null count, missing count/percentage, and distinct count per column;
- missing-value ranking;
- duplicate-row count and percentage;
- descriptive statistics for numeric variables;
- frequency-oriented summaries for categorical variables;
- potential numeric outliers using the 1.5 × IQR rule.

### Grouped numeric summary

When the dataset has at least one numeric and one non-numeric column, select **Numeric variable** and **Group variable**. The page returns count, mean, median, standard deviation, minimum, and maximum for each group.

### Interpretation

Use this page before formal analysis. Missingness may reduce complete-case sample sizes; duplicates may represent errors or legitimate repeated events; IQR flags are candidates for investigation, not automatic deletion instructions. Constant and quasi-constant fields often provide little information for modeling.

### Report integration

**Add overview to report** saves type, missingness, numeric/categorical summaries, outlier tables, and basic dataset metadata.

### AI Assistant availability

Data-quality profile, categorical summary, numeric summary by group, numeric summary and IQR outlier detection are executable in the chat on columns you name or on the whole dataset; they describe and never repair, impute or delete observations. Which functions exist in the chat is derived from the capability registry when the assistant explains this page.

<!-- help-topic:graphical_analysis -->
## 03 — Graphical Analysis

### Purpose and data source

This page creates exploratory Plotly charts from the active uploaded dataset.

### Available charts

- **Histogram**: select a numeric variable and optional non-numeric grouping field. A marginal box plot is included.
- **Box plot**: select a numeric response and optional group. Points beyond the boxplot fences are displayed, but not removed.
- **Bar chart**: select a non-numeric column to count category frequencies, including missing values.
- **Scatter plot**: select distinct numeric X and Y columns and an optional group. The plot includes an OLS trend line; this remains descriptive and does not prove causality.
- **Line plot**: select an X/order field, numeric Y, and optional group. Rows are sorted by X before drawing; use a genuine time/order column to avoid misleading connections.
- **Correlation heatmap**: select at least two numeric variables. It displays correlation coefficients but not pairwise p-values.

### Report integration and limitations

Add an optional written interpretation before choosing **Add chart to report**. The page does not automatically choose a chart or validate a substantive business conclusion. Large category counts, overplotting, missing values, and unrepresentative ordering can obscure patterns.

### AI Assistant availability

All six charts are executable through `histogram_chart`, `boxplot_chart`, `bar_chart`, `scatter_chart`, `line_chart` and `correlation_heatmap`. Columns are named by you; the figure is kept in the local runtime and shown on the assistant page, never sent to the model. Adding it to the report requires an explicit action.

### What the assistant reads from the charts

The assistant never sees the pictures. With each exploratory chart the application computes the numbers that describe what it draws and adds a short reading in plain words after the first sentence of the result; the assistant reads the same tables and sentences. Histogram: every bar (the same bars as the figure), symmetry and tails, number of peaks, values beyond the box, values piled at one end, order of the groups. Box plot: quartiles as drawn, boxes that do not overlap, very different heights, points beyond the whiskers, small groups. Bar chart: frequencies of the 20 most frequent categories, dominant category, categories covering 80%, rare ones. Scatter plot: the drawn line, a smooth curve through the cloud with the turning point of a U, a rise or fall that becomes steeper, flattens out or follows an S, points far from the trend or from the rest, separate clouds, points lined up in stripes, a ring around an empty centre, spread that widens like a fan, a single point that creates or hides the pattern, groups going in opposite directions; a shape is stated only when several measures agree, otherwise the reading says it is not clear. Line chart: blocks along X, gradual trend or segments with a different mean and where the mean changes, regular repetitions, effects of month, weekday or hour, isolated points, uneven spacing. Heatmap and correlation matrix: strongest pairs, pairs of at least 0.7, variables linked to no other, pairs that seem to depend on each other although their correlation is weak (look at them with a scatter plot). The FMEA ranking, the Tukey comparisons, the distribution summary of the normality tests and the combined DOE effects also reach the assistant.

These readings are descriptions, not tests. The tables are in the result panel; **Technical measures behind the reading** lists the measures used to obtain them, which the assistant names only if you ask how a reading was obtained.

<!-- help-topic:normality -->
## 04 — Normality & Distribution Analysis

### Selecting the column

Open the left sidebar and select **Numeric variable**. Only columns currently recognized as numeric appear. The analysis updates immediately; there is no separate execute button. If the intended column is absent, verify its parsing and dtype on Data Upload and Data Overview.

### Controls and requirements

- **Alpha** controls the Shapiro-Wilk decision threshold and defaults to 0.05.
- **Also show Anderson-Darling** adds its critical-value table.
- Shapiro-Wilk needs at least three usable numeric values.
- Anderson-Darling returns an empty result below eight usable numeric values.

### Outputs

The page shows count, mean, median, standard deviation, quartiles, range, IQR, skewness, kurtosis, the Shapiro statistic/p-value/decision, a histogram with normal reference, and a Q-Q plot. For more than 5,000 cleaned values, the current Shapiro implementation tests the first 5,000 and emits a warning.

### Interpretation and common mistakes

A p-value below alpha is evidence against normality. A p-value at or above alpha means the test did not find sufficient evidence to reject normality; it does not prove a normal population. Large samples can detect small deviations, while small samples have limited power. Always review the Q-Q plot, histogram, outliers, measurement resolution, and process context.

### AI Assistant availability

`normality_shapiro` and `normality_anderson` are executable by the assistant. Name the column explicitly, for example: “Run Shapiro-Wilk on `cycle_time` with alpha 0.05.” The assistant validates the exact column and parameters before calling the deterministic function.

### What the assistant reads from the figures

The assistant never sees the histogram or the Q-Q plot. With each normality test the application computes the bars of the histogram (the same bars as the figure of the assistant's panel) and their number of peaks, and the observed against normal quantiles of the Q-Q plot at 1, 5, 25, 50, 75, 95 and 99% (the outer ones from 20 and 100 values), in standard deviations. A short reading in plain words follows the interpretation of the test: whether the points form a curve (a longer tail on one side), an S (heavy or short tails) or stay close to the line, at which end they depart, how large the largest gap is, steps from rounded values and separate peaks. When the test rejects normality but every gap is below 0.5 standard deviations, the reading says the departure is small in practice; when the test does not reject it but the gaps reach 0.5, it says a small sample can miss such a departure. The readings are descriptions, not tests.

<!-- help-topic:hypothesis_tests -->
## 05 — Hypothesis Tests

### Shared controls

The page requires an uploaded dataset. In the sidebar select the test and alpha. For tests with directional alternatives, choose `Two-sided`, `Greater`, or `Less` before seeing the result and interpret it using the function's difference direction.

### Tests and inputs

- **One-sample t-test**: numeric column plus target mean; at least two numeric observations.
- **Two-sample / Welch t-test**: numeric response, categorical group, two different group levels, and at least two numeric observations per group. Welch is the default; equal variance can be explicitly enabled.
- **Paired t-test**: two numeric before/after columns representing the same units in aligned rows.
- **Mann-Whitney U test**: numeric/ordinal response and two independent groups; it is not a paired test.
- **Wilcoxon signed-rank test**: two aligned before/after columns; all-zero paired differences are invalid.
- **One proportion z-test**: manual successes/observations/target or counts derived from a selected binary outcome.
- **Two proportion z-test**: two manual count/size pairs or a binary outcome split by a grouping column.
- **Chi-square test of independence**: choose 2 distinct categorical columns from the dataset as **Row variable** and **Column variable**. Boolean columns and numeric binary codes can also define levels. Click **Run chi-square test**. The test uses complete rows and omits the Yates correction, including in a 2 by 2 table.

### Outputs and interpretation

Outputs vary by test and can include estimates, differences, test statistic, p-value, confidence interval, effect size, Levene test, and decision. Statistical significance is not the same as practical importance. “Do not reject” does not establish equality or equivalence. Verify independence, pairing, sampling design, distributional assumptions, and adequate sample size.

For chi-square, read the observed and expected counts, adjusted standardized residuals, and graph of observed shares within each column level. Cramér's V summarizes the strength of the association. The page warns if any expected count is below 1 or more than 20% are below 5. Treat the p-value cautiously when that warning appears. Use **Add chi-square test to report** to keep the result and its graph.

### AI Assistant availability

The registry includes `one_sample_ttest`, `two_sample_ttest`, `paired_ttest`, `mann_whitney_test`, `wilcoxon_test`, `chi_square_test_dataset`, and one-/two-proportion tests from counts or from a dataset. Specify pairing, groups and the success level where the test requires them.

### What the assistant reads from the figures

Two-sample t-test and Mann-Whitney: the boxes of the box plot by group as drawn (quartiles, 1.5 × IQR fences, points beyond the whiskers, standard deviation), the order of the medians, spreads that differ by a factor of 2 or more and boxes of different shape; for Mann-Whitney the reading adds that with different spreads or shapes the result cannot be read as a difference of medians alone. Paired t-test and Wilcoxon: how many pairs go up, down or stay the same in the before/after chart, median and middle half of the differences, whether they look symmetric (Wilcoxon assumes it) and whether pairs that started higher tended to go down more (a possible regression to the mean). The readings follow the interpretation of the test and are descriptions, not tests.

<!-- help-topic:anova -->
## 06 — ANOVA

### One-way ANOVA

Select a numeric **Response variable Y** and one categorical **Factor / group**, then click **Run ANOVA**. There must be at least two factor levels, at least three valid observations overall, and at least two observations in every group. Outputs include the ANOVA table, per-group summary, Tukey pairwise comparisons, box plot, residual-vs-fitted plot, and residual Q-Q plot.

### Two-way ANOVA

Select numeric Y and two different categorical factors. **Include A × B interaction** fits the interaction by default. Outputs include ANOVA terms, decisions, main-effect plots, an interaction plot, and residual diagnostics.

### Interpretation and assumptions

One-way significance means at least one group mean differs; use Tukey results to identify pairs. In two-way ANOVA, a significant interaction means the effect of one factor depends on the other, so isolated main effects require caution. Check independent observations, residual behavior, variance structure, sparse/empty cells, design balance, and whether groups represent the intended comparison. The page does not automatically validate experimental randomization.

### AI Assistant availability

`one_way_anova` and `two_way_anova` are executable. Response and factor columns must be named explicitly; Tukey post-hoc results follow the page's implementation.

### What the assistant reads from the figures

One-way ANOVA: the box plot by group, as for the two-sample tests (the 20 most numerous groups), with a note when the spreads differ by a factor of 2 or more, since the ANOVA assumes similar spreads. Two-way ANOVA: the mean of every cell of the interaction chart (a cell with a single value is not listed) and whether the lines are roughly parallel, cross or neither (tolerance: 10% of the range of the cell means), with the means at the first and last level of the first factor and whether its effect changes direction. The ANOVA table remains the test; the reading only describes the chart.

Both ANOVAs also read the residual charts: the residuals against the fitted values: a smooth line through them (from 20 residuals and 5 distinct fitted values), with a bend stated only when the line departs from zero by at least 0.5 residual standard deviations and beyond its own noise, and a fan when their spread grows at least 3 times from one end to the other; with fewer distinct fitted values, the median and quartiles of each column; residuals beyond 2 and 3 residual standard deviations; the shape of the residual Q-Q plot; and, only with the caution that it means something when the rows are in time order, whether consecutive residuals tend to be similar or to alternate. These are descriptions: no test of the residuals is run. For the one-way ANOVA the residuals form one column per group (median and quartiles of each).

<!-- help-topic:regression -->
## 07 — Regression

### Correlation analysis

Select at least two numeric variables and Pearson, Spearman, or Kendall. The page uses complete rows across all selected variables and shows correlation and p-value matrices plus a heatmap. Correlation describes association, not causation.

### Simple linear regression

Choose numeric response Y and a different numeric X, then click **Run regression**. At least three complete observations and at least two distinct X values are required. Results include coefficients, confidence intervals, p-values, R², adjusted R², RMSE, MAE, fitted values, residuals, regression line, observed-vs-predicted, residual-vs-fitted, and residual Q-Q plots.

### Multiple linear regression

Choose numeric Y and one or more numeric or categorical predictors. Categorical predictors are dummy encoded with `drop_first=True`. The implementation requires at least five complete rows before encoding and enough observations relative to the encoded parameter count. It also produces VIF values; the page warns when VIF exceeds 5.

### Multiple linear regression with selection of the columns

Choose numeric Y and at least two candidate columns, numeric or categorical; numeric candidates can be read by groups (each value becomes a group compared with the reference group). Click **Run selection**. The page keeps the candidates that explain Y together: the full model when it can be estimated with its residuals and every VIF, otherwise forward selection, where at each step the column with the lowest p-value enters if it is below alpha divided by the number of candidates. The p-value of a column is that of the partial F test of all its terms (the model with and without it, on the same rows), shown with the R² it adds. Each candidate holds, adds no demonstrated evidence (it passes alone, not together with the other columns of the test; this is not proof that they cannot be separated), does not hold, cannot be separated from another (excluded because a variance inflation factor would reach 5), is not estimable (the regression cannot compute it, with the reason) or is not tested (the limit of columns was reached first). The table names the columns each p-value was computed with. The page shows the steps, the columns refused at a step, the rows used and left out, the coefficients, VIF and residual charts of the final model. Every model is the multiple regression above, so at most 10 columns per model: when that limit stops the selection, the page says so. A Y with two values is fitted as a linear regression on 0/1. When no model can be estimated the selection is refused with the reason of every column. The criterion is provisional, a method of the application: a column left out is not shown to have no effect.

### Logistic regression

Choose a **Binary response Y**, its **Event value**, and 1 to 10 numeric or categorical predictors. Click **Run logistic regression**. The result gives event and non-event counts, rows excluded, McFadden's pseudo R², likelihood-ratio tests for the model and each predictor, and coefficient estimates with Wald p-values and odds-ratio intervals. Categories are compared with the reference level shown in the encoding table. The chart compares observed and average fitted event probabilities by group or numeric class of the first predictor. Save the result with **Add logistic regression to report**.

An odds ratio multiplies the event odds, which equal the event probability divided by the non-event probability. Interpret it per unit increase for a numeric predictor or against the reference for a categorical predictor, holding the others fixed. The model assumes independent observations and a linear relationship between each numeric predictor and the log odds. Separation, insufficient data and variance inflation factors (VIF) of 5 or more can prevent a fit.

### Logistic regression with selection of the columns

Choose the binary response and event, then select 2 to 30 candidates. To treat coded numbers as categories, choose them under **Numeric candidates to read by groups**. **Run logistic selection** tests candidates by adding each to the current model and comparing both fits on the same complete rows. The lowest likelihood-ratio p-value must be below alpha divided by the number of candidates, and all VIFs must stay below 5. The process stops when no candidate qualifies or the model reaches 10 predictors. It reports every candidate with the same readings as the linear selection and the columns each p-value was computed with, the order of entry, the added McFadden pseudo R² and any final model. Use **Add logistic selection to report** to keep the result. A column left out can still be associated with the outcome.

### Limitations and common mistakes

Regression does not establish causality. Check functional form, independence, residual variance, residual distribution when inference matters, influential observations, collinearity, encoding choices, and extrapolation range. High R² alone does not validate the model.

### AI Assistant availability

The registry includes `correlation_matrix`, `simple_linear_regression`, `multiple_linear_regression`, `multiple_regression_selection`, `logistic_regression` and `logistic_regression_selection`. Specify the response and predictors or candidates, plus the event value for binary logistic regression. These methods describe associations.

### What the assistant reads from the figures

Simple regression: the chart with the fitted line is read like the scatter plot of section 03 (shape of the cloud, points far from the trend, a single point that makes or hides the pattern), followed by whether the straight line follows that shape. Both regressions: the residuals against the fitted values: a smooth line through them (from 20 residuals and 5 distinct fitted values), with a bend stated only when the line departs from zero by at least 0.5 residual standard deviations and beyond its own noise, and a fan when their spread grows at least 3 times from one end to the other; with fewer distinct fitted values, the median and quartiles of each column; residuals beyond 2 and 3 residual standard deviations; the shape of the residual Q-Q plot; and, only with the caution that it means something when the rows are in time order, whether consecutive residuals tend to be similar or to alternate. These are descriptions: no test of the residuals is run. The readings are added after the existing interpretation, which is unchanged.

<!-- help-topic:pareto -->
## 08 — Pareto Analysis

### Input modes

Select **Category column**. Leave **The dataset is already aggregated** off when each row is one event; the page counts rows per category and represents missing categories as `<missing>`. Enable it when each row already contains a category and weight/count, then select a numeric **Count/weight column**.

### Outputs

The table sorts positive totals descending and calculates rank, count, percentage, cumulative count, cumulative percentage, and `is_vital_few`. The implementation includes the first category that takes the cumulative percentage above 80%.

### Interpretation and limitations

Pareto ranking identifies where the largest recorded volume lies. It does not prove root cause, account automatically for severity/cost, or correct biased data collection. Aggregated counts should be non-negative and have a positive total.

### AI Assistant availability

`pareto_analysis` is executable. Specify the category column and, for aggregated data, the count column.

<!-- help-topic:control_charts -->
## 09 — Control Charts

### Choosing a chart

- **I-MR**: individual continuous measurements collected sequentially. Select the measurement and preferably a real time/order column. At least three observations are required.
- **Xbar-R**: rational subgroups of continuous observations. Select measurement, subgroup id, and optional order. At least two subgroups are required; every subgroup must have the same size, from 2 through 10.
- **P**: proportions defective. With a sample-size column, each row is a sample containing defective count and inspected total. Without it, values are treated as Bernoulli observations; an order/group field can aggregate them.
- **C**: non-negative counts of defects/events per unit when the opportunity area is effectively constant. Select count and optional order.

### Outputs and signals

The pages show charts, center lines, control limits, prepared summaries, and violation tables. Implemented rules include points beyond limits and, for selected charts, runs of eight points on one side of the center line. Absence of these signals does not prove stability under every possible control-chart rule.

### Interpretation and common mistakes

Control limits are estimated from process behavior and are not specification limits. Preserve chronological order, select rational subgroups, investigate special-cause signals, and avoid capability conclusions until the process is reasonably stable. Do not use a C chart when opportunity varies materially; consider an appropriate rate chart instead.

### AI Assistant availability

`imr_chart`, `xbar_r_chart`, `p_chart` and `c_chart` are executable. The chart is chosen from the data structure you declare; row order is treated as time order only if you state it explicitly. Only the rules implemented by the page are applied.

### What the assistant reads from the figures

The plotted points (individual values, subgroup means, proportions or counts), in the order of the chart and numbered from 1 as on its X axis, are read like the line chart of section 03 without calendar: blocks, a gradual trend or segments with a different mean (at most 3 positions), a regular repetition, isolated points (at most 5 positions). The share of points within 1, 2 and 3 sigma of the centre line is compared with a normal distribution (about 68.3% within 1 sigma), from 25 points: above 90% the points hug the centre line, below 40% few points lie near it. Sigma is that of the limits: from the moving range (I-MR), (UCL − centre) / 3 (Xbar), the sigma of each sample (P), √c̄ (C). These are descriptions, not signals: the reading says so, no signal rule is added and the signals and limits are unchanged.

<!-- help-topic:capability -->
## 10 — Capability Analysis

### Selecting the measurement

In the left sidebar choose **Measurement variable**. Only numeric columns appear. The calculation updates automatically. The measurement requires at least five usable numeric observations and positive standard deviation.

### Specification inputs

Enable at least one of **Use LSL** or **Use USL**. LSL and USL are engineering/customer specification limits, not observed minimum and maximum and not control limits. When both are used, enter `LSL < USL`. **Use target** is optional. **Reference Cpk threshold** controls the displayed comparison and defaults to 1.33.

### Outputs

The page displays a capability histogram, summary table, Q-Q plot, Cp/Cpk, Pp/Ppk, estimated DPMO, approximate sigma level, and a Shapiro normality statistic/p-value when sample size permits.

### Interpretation and implementation limits

Evaluate stability first with a suitable control chart. Normal-based indices may mislead for clearly non-normal data. A target outside the specification interval is conceptually suspicious even though the manual page does not currently block it. The current calculation uses one overall sample standard deviation, so Cp equals Pp and Cpk equals Ppk; it does not estimate separate within-subgroup variation. Do not interpret a high index as proof of ongoing control.

### AI Assistant availability

`normal_capability` is executable. Specification limits (LSL/USL, with LSL < USL) and the measurement column must be provided by you; a target outside the limits produces a warning. Normality and process stability are not assumed or verified automatically.

### What the assistant reads from the figures

The values observed outside the limits (count and ppm) next to the normal estimate, the position of the mean between the limits (in standard deviations and % of the tolerance, with both limits), and the bars of the histogram and the Q-Q quantiles as for normality (section 04). When the values stretch further out than the normal curve on the side of a limit, the reading compares, beyond that limit, the values observed (count and ppm) with the part of the normal estimate that falls there, and says that the normal estimate is optimistic (more values observed than estimated) or may be optimistic.

<!-- help-topic:cause_effect_matrix -->
## 11 — Cause & Effect Matrix

### Why the uploaded dataset is not used

This is a structured team-prioritization tool, not an observational-data calculation. It intentionally builds a new matrix from process knowledge entered on this page. The uploaded dataset is neither read nor changed.

### Workflow

1. In the sidebar enter CTQs/outputs, one per line—for example cycle time, defect rate, or customer satisfaction.
2. Enter process inputs/Xs, one per line—for example machine, operator, material lot, or temperature.
3. Assign each CTQ a weight from 1 through 10 according to business importance.
4. In the editable relationship matrix score every X-to-CTQ relationship using only 0, 1, 3, or 9: none, weak, medium, or strong.
5. Review the heatmap, weighted scores, percentages, and ranked inputs.

### Interpretation and next step

The weighted score is a prioritization based on the team's assessments. It does not demonstrate causality or statistical significance. Use high-ranked inputs to plan data collection, graphical analysis, hypothesis tests, regression, or a controlled experiment. Document who scored the matrix and why.

### AI Assistant availability

`cause_effect_matrix` is executable from a table you provide in the assistant's **Structured data** panel. Weights and scores are never invented.

<!-- help-topic:fmea -->
## 12 — FMEA

### Purpose and data source

FMEA is another structured manual tool. It uses an editable table maintained in session state rather than the uploaded analysis dataset.

### Workflow

Choose the initial row count, then complete process step, failure mode, failure effect, failure cause, current controls, recommended action, owner, and due date. Score:

- **Severity**: consequence seriousness;
- **Occurrence**: likelihood/frequency;
- **Detection**: difficulty of detecting the issue before impact.

All three scores must be numeric from 1 through 10. The application calculates `RPN = Severity × Occurrence × Detection`, ranks rows, and classifies RPN below 100 as Low, 100–249 as Medium, and 250 or more as High.

### Interpretation and limitations

RPN supports prioritization but should not be the sole decision criterion. Very high severity can require action even with a moderate RPN. Use organization-approved scoring definitions and review controls/actions with the responsible team. **Reset FMEA template** discards the current editable template and creates a new one.

### AI Assistant availability

`fmea_rpn` is executable from a table you provide in **Structured data**. Severity, occurrence and detection scores come only from you.

### What the assistant reads from the figures

The number of failure modes with severity 9 or 10 and, by name, those whose RPN is not in the High class; the ranking with the names of the failure modes (first 20 rows) also reaches the assistant.

<!-- help-topic:doe -->
## 13 — DOE

### Design generator

This tab creates a two-level full factorial plan before experiments are run. Select 2–8 factors, define a unique name and low/high setting for each, choose 1–10 replicates, and normally keep run randomization enabled. The total run count is `2^k × replicates`. A seed makes the randomized order reproducible.

The generated table contains `run_order`, `standard_order`, `replicate`, one `*_coded` column per factor using -1/+1, and the real factor settings. Download CSV or Excel and execute the experiment in `run_order` while controlling other conditions.

### Moving from design to analysis

The generator does not automatically put the plan into the analysis tab. After conducting the runs, add at least one measured response column to the completed plan, then load it through Data Upload or choose **Upload DOE file** in the analysis tab.

### DOE analysis workflow

1. Choose the session dataset or a dedicated DOE file.
2. Select a numeric **Response variable Y**.
3. Select only genuine experimental factors under **Two-level DOE factors**. Every factor must have exactly two non-null levels.
4. Do not select `run_order`, `standard_order`, `replicate`, identifiers, or the response as factors.
5. The generated plan contains both real factor columns and `*_coded` equivalents; select one representation of each factor, not both.
6. Choose whether to include all two-factor interactions and click **Run DOE analysis**.

### Outputs

The page calculates main effects as mean(high) minus mean(low), two-factor interaction effects, a combined effect ranking, an OLS model on coded factors, coefficients, R², adjusted R², RMSE, residual degrees of freedom, residual and prediction plots, and simple maximize/minimize/target candidate settings.

### Limitations and common mistakes

Any column with exactly two levels may be auto-suggested, including a two-valued replicate column, so review selections manually. A saturated model or model without residual degrees of freedom can rank effects but cannot provide reliable inferential p-values. Replication, randomization, blocking when needed, measurement quality, residual diagnostics, hierarchy, and subject-matter judgment are essential. Optimization is model-based and should be confirmed experimentally.

### AI Assistant availability

Design generation (`doe_full_factorial_2level_design`) needs factor names and levels stated by you and no dataset; the plan contains experimental settings, not measurements, and can be downloaded. Analysis (`doe_main_effects`, `doe_two_factor_interactions`, `doe_linear_model`, `doe_response_optimization`) requires measurements that you supply.

### What the assistant reads from the figures

OLS model on the coded factors: the residuals against the fitted values: a smooth line through them (from 20 residuals and 5 distinct fitted values), with a bend stated only when the line departs from zero by at least 0.5 residual standard deviations and beyond its own noise, and a fan when their spread grows at least 3 times from one end to the other; with fewer distinct fitted values, the median and quartiles of each column; residuals beyond 2 and 3 residual standard deviations; the shape of their distribution against a normal one (the panel draws no Q-Q plot); and, only with the caution that it means something when the rows are in time order, whether consecutive residuals tend to be similar or to alternate. These are descriptions: no test of the residuals is run. A saturated model has no residuals to read, and the reading says so.

<!-- help-topic:report_builder -->
## 14 — Report Builder

### How analyses enter the report

Use **Add to report** on analytical pages. Each saved item can contain a title, module, description, deterministic interpretation, tables, Plotly figures, metadata, timestamp, and later a manual comment. Saving an item does not alter its source analysis.

### Workflow

1. Fill title, project name, author, dataset name, and project context; click **Save report metadata**. When a file is loaded, the dataset name is filled in with the file name. You can change it; loading a file with another name replaces your change with the new file name.
2. Expand saved analyses, inspect their content, add a comment, and save it.
3. Reorder or remove items with the controls beside each title, without expanding it: ⬆️/⬇️ move the item one position (exports follow this order); 🗑️ opens a confirmation, and the item is removed only with **Remove from report**.
4. Write or edit the executive summary and save it with **Save executive summary**. Text added by the AI Assistant appears in the same field and is edited in the same way.
5. Export HTML or Excel when at least one analysis exists.

### Export behavior

HTML includes metadata, the executive summary as written (the section is omitted while the summary is empty), saved tables, interpretations/comments, and embedded Plotly figures. Excel contains metadata, an analysis index, and saved tables in separate worksheets; it does not contain the charts or the executive summary. Very large HTML tables are truncated to the first 250 rows. **Clear report** opens a confirmation; the saved report items are cleared from session state only with the second **Clear report** button. Clearing does not delete the executive summary or the metadata.

### Limitations

The report is assembled from the current session and is not a permanent database. Review automatic interpretations and add context before sharing. Export does not validate whether the selected analyses are methodologically compatible.

### AI Assistant availability

From the assistant page you can add displayed results or charts to this report with the **Add to report** button beside each result (it shows **In report**, off, while the report holds that result, added there or in the chat, and is active again after a removal), with **Add all** under an answer with at least two results not yet in the report (in the order shown), or with an explicit request for one, several (“the histogram and the box plot”) or all the results of the session, in the order of the chat; you can also edit item metadata or comments, reorder, remove or clear items, and prepare HTML/Excel downloads. A result already in the report is never added twice; the outcome lists the results added, those already there and those left out. At most 50 items come from the assistant: beyond them the results are left out and the application says how many. A request whose result is ambiguous adds nothing: it gets a button per result not yet in the report, and the other results named in the same message are added with the one you choose; a result no longer available adds nothing. After a DMAIC project's delivery all its results stay available until the next project runs. An HTML or Excel export prepared before a change of the report is withdrawn: prepare it again. On explicit request the assistant also adds its observations at the end of the executive summary, under a line «Assistant observations (date and time):»; it never replaces or reads the existing text. When such a text cannot be added (for example because the request was not found in your current message), the chat shows it as «Prepared text, not saved» with an **Add to executive summary** button, which adds it as shown; the same button is under the delivery of a Statistical Assessment and under an answer that gives an evaluation, a summary or conclusions on your data or project (not under questions, explanations of a method or proposals), and adds the whole answer as shown, notes included. An evaluation written together with new calculations has no button: ask in the chat to add it. It shows **In executive summary**, off, while the summary holds that text. Texts added to the summary lose the bold, heading and code marks, because the summary is plain text. Each of these is an explicit user choice; a rerun never changes the report.

<!-- help-topic:ai_assistant -->
## 15 — AI Assistant

One conversational assistant, answering in your language. It explains statistical and Six Sigma concepts, explains how this application works (consulting this guide), helps you frame a problem and plan a DMAIC path, runs the registered analyses on your data, discusses validated results, drafts e-mails, comments and summaries from them, and manages the report, dataset preparation and downloads on request. A relevance filter blocks only requests clearly unrelated to Six Sigma, statistics, quality, data analysis or the application; doubtful messages pass.

### What it can run

There are 44 registered capabilities with typed contracts. They cover descriptive and data-quality summaries, IQR outliers, normality (Shapiro-Wilk, Anderson-Darling), t-tests, Mann-Whitney, Wilcoxon, proportion tests (from counts or the dataset), chi-square independence, one- and two-way ANOVA, correlation, simple and multiple linear regression, binary logistic regression, selection of columns for linear and logistic regression, Pareto, I-MR, Xbar-R, P and C charts, normal capability, Cause & Effect matrix and FMEA (tables from the **Structured data** panel), DOE design and analysis, and six exploratory charts (see sections 03–07, 09, 10, 12 and 13). For methods outside the registry, such as CUSUM and EWMA, the assistant can explain the method and state its availability.

### How a request is handled

The assistant answers, runs or proposes up to five registered calculations, or asks what is missing. Before the first calculation the whole batch is validated by the application: columns, types, groups, parameters and data suitability. Each step runs its Python function once; an error stops the remaining steps and keeps the results already validated. Numbers are always computed by the application, never by the language model. Numeric parameters (targets, limits, counts, alpha) must come from you, from a default or from a validated result; a value you never gave is flagged with a question. A one-sided test runs only after you confirm its direction with a button, or write it with “>” or “<”.

The answer is the assistant's text followed by what the application adds: problems that stop the analysis, essential warnings, the verified direction of one-sided tests and proposed plans. Each result has a panel with tables, charts and the parameters used, and beside it an **Add to report** button. The application checks the text: decimals or p-values absent from the results and your messages, causal wording on correlations or group comparisons, and capability judged without a stable control chart each add a fixed note at the end.

### What it knows about your session

The last eight messages, a profile of the loaded dataset (types, missing values, distributions, frequent levels; never rows), the facts you declared (units, meaning, time order, limits, targets, roles), the state of the investigation (problem, hypotheses, checks, open questions), up to ten current validated results chosen by relevance, results you saved to the report from the manual pages on the same data (quoted as such, never recomputed), the number of report items and its own pending proposals. Results on data that later changed are no longer used; a calculation redone on new data says so.

### Buttons, corrections and recovery

- Closed choices are buttons under the last answer: **Run the proposal**, **Confirm** (held report or dataset actions), **Run with this direction** or **Run as two-sided** (one-sided tests), one button per matching result, each with **Cancel**. **Run** executes exactly what is shown, after every check, and is absent when a value you never gave is involved. Your click appears as a fixed line; an outdated button runs nothing.
- Written replies are read by the assistant in any language. A written message never confirms a held action (it cancels it); cancelled analyses are rerun only if you ask, e.g. naming their columns.
- A column name that does not exist but clearly means one column gets “Did you mean …?” with a **Yes, use …** button.
- More than five calculations: the assistant asks which to run first. New analyses that replace a waiting proposal are announced.
- If the AI provider does not answer, the reply says so and lists the pages of this guide (**User Guide** page).

### Report, dataset and downloads in chat

Ask in your current message, in any language: the outcome, written by the application, repeats your words (“Your request: …”). One action per message, never with an analysis.

- **Report**: add one, several or all results (optionally with a comment), comment, move, remove or clear items, set the metadata, show it. Removing and clearing run only with **Confirm**. An ambiguous result (“add the chart” with two charts) gets a button per result.
- **Dataset preparation**: “clean the column names” or “convert the column types” prepares a copy and shows what changes (renamed columns, converted types, cells that became missing, date columns converted or kept as text with the initial date options). The shared dataset is replaced only with the **Confirm** button, and only if neither the dataset nor the copy changed; “discard the prepared copy” discards it. Values, rows, missing values and outliers are never changed.
- **Downloads**: “download the dataset” or “download the DOE plan” offers the files in the **Download** panel; the report is exported from the **Report** panel.

### Statistical Assessment

**Start Statistical Assessment**, under the chat, hands one question about your data to the assistant: after your first message, a form with its questions and your confirmation of the column roles, it runs by itself the analyses of the first three DMAIC stages (Define, Measure, Analyze) and delivers a review in the chat. How it works, step by step: sections **Statistical Assessment** and **Statistical Assessment: the work, the delivery and its limits** of this guide.

### Panels

**Dataset** (upload prepared as on the Data Upload page, prepared copy, summary tables), **Structured data** (C&E and FMEA tables), **Report**, **Download**; with `BETA_TEST_CONVERSATION_ENABLED=true` also **Analysis plan**, **Current investigation**, **Current context**, **Last request diagnostics**. **Clear conversation** clears messages, proposals, investigation and results of the assistant; the dataset, tables and saved report remain.

### Example requests

- “What is the difference between Cp and Cpk?” · “How do I choose a column on the Normality page?”
- “Test whether mean `cycle_time` differs from 25.” · “Compare `yield` between machine A and B.”
- “My scores are low in some departments: where do I start?”
- “Add this chart to the report.” · “Write an e-mail to my manager with these results.”

### Data and privacy boundary

The model never receives dataset rows, individual observations (except minimum, maximum and date range of a column and frequent category labels), identifier values, figures, the content of the report or credentials. It never generates replacement data, imputes or removes observations, or executes generated code.

### Configuration and limitations

**AI configuration** sets provider (`openai`, `mistral`, `gemini`, `ollama`, `ollama_cloud`), API model identifier, optional endpoint, temperature and API key (**Keep the current one**, **Replace**, **Remove**; the stored key is never shown). Saving validates the settings, updates the local `.env` preserving other entries and reloads the client without calling the provider. The model must support native tool calling; without a configured model the chat is disabled. Memory lasts for the current session; texts added to answers are in your language, buttons in English.

<!-- help-topic:periods_and_summary_tables -->
## Data per period and summary tables

### When it is needed

A log with one row per event (per piece, per ticket) answers questions per row. A question per day, week or unit needs either a column that names the period, for the analyses that join the rows themselves, or a summary table with one value per period or unit, for the analyses that use those values as observations. The application never invents a row, never creates or fills an empty period and never changes the values of the dataset to do this.

### Period columns

A date column can give four periods (01 — Data Upload & Preparation, **Derived date columns**): calendar date, week starting on Monday, month with its year, hour with its date. They are added on the Data Upload page, in the **Dataset** panel of the assistant or by asking in the chat (“add the week column of `opened_at`”): the chat prepares a copy and the dataset changes only with **Confirm**. A period column serves the analyses that join the rows of the same value: P chart of 0/1 rows (one sample per period), grouped summary, two-proportion test from the dataset, ANOVA with the period as group, Xbar-R subgroups.

In the assistant, the parts that repeat (month number, weekday, hour of the day…) are not periods: as a group, a factor or a category, a value that comes from different cycles gets a warning in the result; as the order of an I-MR, Xbar-R, P or C chart, or as Xbar-R subgroups, over more than one cycle the chart is not run. A P chart, C chart or line chart that counts rows ordered by a date with clock times joins the rows of the same exact time, and the result says so.

### Counting a label

The P chart, the C chart, the line chart, the Pareto and the grouped summary can count the rows whose value in a column is a label you name: 0/1, true/false or categories. The assistant writes the value only when your words name it; otherwise, or when the value is not in the column, buttons **Count “…”**, one per value of the column (at most 10), and **Cancel** appear; with more values you write it. Rows without a value are left out and counted, and the result starts by saying what was counted. The C chart warns when its units or periods have different numbers of rows.

### Summary tables

A summary table has one row per value of one or two columns, or per period of a date column, with statistics from a fixed list: rows, count and share of the rows with a label you name, sum, mean, median, minimum, maximum, standard deviation. It can also have one column per statistic for each of two levels of a factor, for the paired tests (units without both levels are left out and counted). Ask for the analysis directly (“I-MR chart of the daily mean of `volume`”, “paired test of the daily median time, Milano against Torino”): the assistant asks for the table in the same call, the application computes it and runs the analysis on it with the usual checks. The columns are named `<column>_<period>` (`opened_at_date`), `rows`, `<column>_<statistic>` (`volume_mean`, `defect_count`) and, with two levels, `<column>_<statistic>_<level>` (`volume_mean_A`). A dataset name, or a name made only of parts of one column's definition, is read as that column and the result says so; an unclear name gets a question.

Every result on a table starts with its provenance (grouping, rows of the dataset used and left out, empty cells), also in the report. A statistic that cannot be computed is an empty cell, counted. The capability is refused on a summary table (values per period inflate its indices); a C chart on counts or sums per row warns when the rows behind them differ (the u chart is not available); an Xbar-R chart with subgroups of different sizes is refused (the X-bar S chart is not available). At most five tables are kept, the oldest replaced with a note; a table and its results go when the dataset changes.

### Summary tables panel

In the **Dataset** panel of the assistant page, **Summary tables**: choose **Group by (one or two columns)** with the **Period** of a date column, up to three statistics (**Statistic**, **Column** and, for count and share, **Value to count**), optionally **Two columns per statistic, for two levels of a factor (pairs)**, then **Create the summary table**. Each table is shown with its provenance and first 20 rows, **Download … (CSV)** and **Remove …**. The manual pages do not use these tables.

### What the assistant receives

For each table: its reference, number of rows, column names and provenance (grouping, what each column is, the label and levels you named, rows used and left out, empty cells). Never a value of the table.

<!-- help-topic:statistical_assessment -->

## Statistical Assessment

The **Statistical Assessment** of the AI Assistant page (page 15) takes one question about your data and works on it by itself. After a short interview and your confirmation of the column roles, the assistant chooses and the application runs, with no further message from you, the analyses that serve the question, and delivers a written review in the chat.

It follows the first three stages of the DMAIC method: **Define** (the problem and how it is measured), **Measure** (the starting level and how the measure behaves) and **Analyze** (your comparison and the possible causes). It stops there: it never tries a solution (Improve) and never sets up a control (Control); it tells you how to continue. It suits a DMAIC project as well as any question like “how is this process doing, and what is it related to?”.

### What you need

- A dataset loaded in the session (the **Dataset** panel of page 15 or the Data Upload page), with a column that measures what you want to improve: a number, a yes/no outcome or a count of defects per unit.
- A configured AI model (**AI configuration**).

### Step by step

1. Press **Start Statistical Assessment** under the chat.
2. Write in the chat, in your own words and in any language, what you want to improve or understand. This first message sets the language of the whole assessment.
3. Define opens under the chat. Your original question stays visible. Edit the **Project question** to describe the effect you want to measure. At the top of the box the assistant proposes four items, each with the words of yours it comes from: the **Measure**; the requirement (a target value and, for a measure in numbers, the specification limits; for a measure by categories, the **Desired value**); the **Time order** (a column, «the rows are already in time order», or none); the **Column of the processes running side by side** (none means a single process). Check or change them: only the measure is required.
4. Answer any clarification questions you can and add a free note if needed. You can leave these boxes empty. After changing an answer or the note, press **Update the draft** and review the revised choices on the same screen.
5. Review the editable roles table and press **Confirm columns** to start: it confirms the four items and the roles together. The application then counts the values outside the limits, or the share of the value that counts, on the whole file and for each process, and gives these counts to the assistant before it writes; the delivery repeats them. With processes running side by side it adds to your table one column of the measure for each process, and the charts over time are made on those columns, one for each.
6. The work runs. The chat input stays off and a line under the chat shows the stage and the analysis running, or that the assistant is choosing the next analyses. **Stop** is the only command. The questions the assessment sends to the conversation and its answers are not shown in the chat; whoever installed the application can show them with `ASSESSMENT_SHOW_INTERNAL_DIALOGUE=true` in the `.env` file.
7. The **delivery** arrives in the chat, with the results under it, each with its parameters and notes. From then on the chat is the conversational assistant again: you can ask about the results, add them to the report or start a new assessment.

### What I understood

What the application read in your words, before any calculation:

- the effect and the process with its units, quoted in «»; when one of them is missing you write it in a box (**Effect, in your words**, **Process and units, in your words**);
- menus for the closed choices: **Measure**, **Value that counts** (yes/no measure), **Type of measure**, **Direction of improvement**, **Magnitude that matters**, **Reliability of the measure**, **Group you expect to be worse** and **Group to compare it with**, **Where you expect the measure against the reference**, **Value that means no defect**, **Column of the processes running side by side**, **Column that records your explanation**;
- your target, reference value, specification limits and before/after columns, as read;
- your sentences the application kept as statements (your explanation, a proposed solution, a change during the period, a part where the measure is wrong, before and after on different rows), each with **Keep** or **Remove**;
- what the application could not read in your words, or could not use with this file, each with a line «proposed …, not read»: the direction, the magnitude, the reliability, the time order and the other items with a menu above are changed there; the target, the reference value, the specification limits and your statements have a box where you write them (numbers as numbers); the comparison and the before/after columns have menus for the column and the groups, or for the two columns (the before column then becomes the measure).

Changing the measure does not empty the target or the limits: a requirement that does not suit the new measure (limits on a yes/no measure, a desired value that is not in the column) stays visible with its reason, and **Confirm columns** stays off until you correct or remove it. A line says, before you confirm, whether the work would stop and why, and what to change to avoid it. The assistant does not ask for possible causes: it examines the conditions recorded in the file, and an explanation you give is a hypothesis it checks.

### The table of the roles

One row per column, with its type, distinct and missing values, the proposed role and the reason for it. The roles:

- **Measure**: the column that represents the effect (for a before/after comparison on the same rows, both columns);
- **Condition to examine**: a condition recorded with each row that could go with the problem (a line, a shift, a supplier, a temperature); tick **Can be changed** when you could change it in the process; a numeric column with at most ten values is read **By groups** or **Numeric**;
- **Part of the measure**: a column the measure is computed from, or that follows from it; never tested as a cause;
- **Defect type**: what went wrong, used for a Pareto analysis;
- **Time order**: set by the choice at the top of the box, the only order of the charts over time;
- **Rational subgroup**: a code shared by the few samples taken together at the same moment, for the subgroup chart; never tested as a cause (a line or a shift is a condition to examine);
- **Identifier** and **Not to be used**: not used.

The application proposes **Identifier** for a text or whole-number column with a different value in every row and **Not to be used** for a column with a single value; you can change both. The measure and the column of your comparison are locked. At most 30 possible causes: a counter shows them, and **Confirm columns** stays off beyond 30 or while a required choice is missing.

### What counts as your words

Only your first message, your answers and your note are your words, each on its own: the text of a question never is, and a sentence split across two boxes is not found. An item whose quotation is not found in your words stays empty, and you see it before confirming. A reference value or a specification limit written as a number counts only when that number is in the sentence of yours that states it. The values that count (the event, the groups) are taken from the column itself. The four items at the top of the box are proposed by the assistant, also when you did not name the column, and are yours once you confirm them.

<!-- help-topic:statistical_assessment_work -->

## Statistical Assessment: the work, the delivery and its limits

### What the application computes

After a data profile the assistant leads the work: at each step it chooses, among the analyses the application admits at that moment (a menu built from your answers, the data and fixed rules for each stage), from one to five analyses, or decides to advance, close or deliver. The stages go forward only. Nothing outside the menu runs, every calculation passes the same checks as in the conversation, and nothing is asked in the middle of the work. An analysis already done on the same data leaves the menu; a result can open new ones (the diagnostics of a regression, two periods after a change of the mean).

- **Define** passes with a measure in the data; it stops before any calculation only without a measure, with a measure of one value, with before and after on different rows, or with a measure you judge wrong, and the delivery says why.
- **Measure**: a check of the data of a column; the starting level with its 95% interval where a method exists (mean, share, count; for the median the delivery says that it is not computed); the distribution of a numeric measure; with a confirmed time order, a chart over time (p chart, individuals chart, subgroup chart, c chart); with specification limits, a normality check and the capability (Ppk, with the overall standard deviation), with what the charts say about stability. A measure you judge wrong leaves only the check of the data.
- **Analyze**: your comparison (groups of a column, a reference value, or before and after), read at 5% because you decided it before seeing the data, with the Tukey pairs for more than a pair of groups; where the problem is concentrated (a possible cause by group, Pareto, line over time); the test of a possible cause, whole or a pair of its groups; two periods; several columns together (see Limits); the diagnostics of a result. The assistant cannot deliver while your comparison can still be done.
- The tests on possible causes, pairs and periods are read at the end at 5% divided by the number of those tests run (Bonferroni correction); a test chosen after a result on the same column and measure is **exploratory**: a finding to confirm on new data. The box plots and scatter plots of the supported differences are added at the end; for each one the assistant writes a hypothesis on the mechanism.
- The choices have a budget (provisional: 15); the last one can only advance, close or deliver. When it ends, the work stops and the delivery says what is still open.

When an analysis needs it, the application adds columns to your table, each announced by a line in the chat: the date, week and month of the time order; a 0/1 column of the value that counts (yes/no measure); the numbered subgroups; the complete pairs; a 0/1 column for a defect type; the measure of each parallel process; the periods before and after a change; a numeric column read by groups, as text.

### The delivery

In your language, always in this order:

1. **Answer to your question**: the numbers, the test and why it was chosen, the outcome and the 95% interval of the difference;
2. **Starting level and target**: the target is «to be agreed» when you gave none;
3. **What the data say about the possible causes**: differences supported, then observed but not confirmed, then the tests not possible with their reason; the explorations, the analyses of several columns and the diagnostics done; the possible causes not examined («not examined» is not «no effect»);
4. **Your explanation**, with what the data say about it;
5. **Limits** of Measure and Analyze;
6. **How to continue**: what the method prescribes at the point reached; for a difference supported on a condition you can change, how to plan a small trial; a proposed solution stays a proposal to verify;
7. **Columns not used and methods not available here**;
8. **How the work went**: each choice of the assistant with its reason, how the work ended (answer reached, closed, budget ended) and the counts.

Every analysis done has its line; your comparison is said done, impossible with the reason, or not done.

If the work stopped in Define, the delivery explains **Why the work stops before the calculations** and how to continue.

Every result of the assessment is under the delivery with its panel and **Add to report**; **Add all** adds them together. **Add to executive summary**, under the delivery (also a partial one), adds its text to the report's executive summary as shown, in plain text. A difference supported by the data is an association, not a proof of cause. The numbers are computed by the application; the assistant writes the answer and the hypotheses, and a part that cites a number or a name it was not given is dropped.

During the work the chat shows only the line under it with the stage and the step running: the questions the assessment sends to the conversation and its answers are not shown. Each result appears under the delivery with its parameters and the minor warnings of its checks. Whoever installed the application can show the whole dialogue with `ASSESSMENT_SHOW_INTERNAL_DIALOGUE=true` in the `.env` file.

### Stop, Reset assessment and what closes an assessment

- **Stop** during the work: the running calculation ends and is kept, nothing else runs, and a partial delivery lists what was done (with its numbers; the tests read at the threshold of the tests run) and what was not. There is no resume. The work ends the same way when the assistant's choices are refused repeatedly or the model gives no readable answer.
- **Stop** before the work (interview, form, roles): the assessment closes with a line; no calculation was made.
- **Reset assessment**, under every delivery and after a Stop, starts a new assessment from the first message; its language is asked again. The chat, the data, the results and the report stay.
- If the data of the session change before the delivery, the assessment closes with a line. **Clear conversation** closes an open assessment too.
- Every button carries the state it was drawn in: a click on a button drawn on an earlier state does nothing.
- All the results of the running or last delivered assessment are kept in the session; the usual limit of 30 results applies to the others.

### Limits

- One measure (or a before/after pair) and at most 30 possible causes; a column with more than ten groups is not compared.
- Not done here: experiments (DOE), priorities with FMEA.
- Several columns together, with a **provisional criterion that will change**: a multiple regression on the candidate columns the assistant chooses (numeric, or by groups up to ten). The full model when it can be estimated with its residuals and every variance inflation factor, otherwise forward selection: at each step the column with the lowest p-value enters if it is below 5% divided by the number of candidates, and the model is estimated again. The p-value of a column is that of the partial F test of all its terms (the model with and without it, on the same rows), a method of the application, not of the course material. Each column holds, adds no demonstrated evidence beyond the others, does not hold, or cannot be separated from another (excluded by the variance inflation factor); a column left out is not a column without effect, and two columns that count only together can stay out. It is read with its own threshold. A column refused alone (not estimable), no estimable model, and the limit of 10 columns per model are stated with the reason.
- The delivery states limits of the methods available to the assessment. Examples include Gage R&R, run tests on a chart over time, Multi-Vari charts, comparisons of variances, capability on transformed data, charts for rare events, comparisons of defect counts, and comparisons of medians among more than two groups or against a reference. Chi-square independence and logistic regression are available on manual pages 05 and 07.

### What the model receives

The same boundary as the conversation: your messages and answers, the profile of the columns (types, distinct and missing values, distributions; never rows) and the tables of the results; at each choice the sheet you confirmed, the results so far, its previous choices and the menu. Buttons stay in English; the texts the application writes are translated into your language, with column names and your words protected.
