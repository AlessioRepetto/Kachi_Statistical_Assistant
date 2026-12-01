# Analyze: formulating, prioritising and verifying hypotheses on causes

## 1. Purpose and link with the other phases

Analyze deepens the variability of the CTQ, looks for relations between possible X and Y, considers interactions with other activities, identifies wastes and selects and validates causes. The sources explicitly distinguish the creative formulation of hypotheses from the rational moment of verification. Building a list or a diagram does not conclude the phase.

The input is an interpretable baseline, with operational definitions and conditions associated with the data. The output is a reasoned set of relations and levers for intervention, with the evidence and limits that justify their use in Improve. If the measurement system or the population are not adequate for the question, it is necessary to go back to Measure. If the problem measured does not represent the need, Define must be reviewed. These links are a synthesis of the general roadmap and of the purposes of the phases.

The chapter develops the path on causes, using mainly the Analyze sources. The quantitative procedures are treated on their own in inference and tests and in correlation and regression, without duplicating them here.

## 2. Analysis path and choice of methods

The logical sequence reconstructed is: circumscribe the effect; explore structure and variability; formulate possible explanations; decide which to verify first; translate the question into a comparison or model; collect the missing information; interpret the results at the operational level. The sequence can iterate: a stratification can suggest a new factor, a verification can disprove the dominant hypothesis or show an interaction.

| Question | Relevant methods in the corpus | What remains to be demonstrated |
|---|---|---|
| Where is the problem concentrated? | Stratification, Pareto by frequency or cost, process maps | Why the priority category produces the effect |
| Which level of variability dominates? | Variability chart, Multi-Vari | The concrete cause of the observed difference |
| Which mechanisms are plausible? | Ishikawa, phase diagram, affinity, 5 Whys | Truthfulness of the links proposed |
| Which hypotheses to investigate first? | Available evidence, probability–impact matrix, FMEA | That the priority assigned is also a verified cause |
| Is the difference between conditions compatible with sampling variability? | Intervals and hypothesis tests | Practical relevance and causal interpretation of the comparison |
| How does Y vary as one or more X vary? | Scatter, correlation, simple and multiple regression | Adequacy of the model, generalisability and causality |
| Which change of the X produces a result? | Targeted trials, experimentation and DOE when relevant | Effectiveness under operating conditions and maintenance |

The table is a synthesis of the methods proposed by the sources. It does not prescribe the use of all the methods in each project.

## 3. Variability chart and Multi-Vari

### 3.1 Question and data required

These charts represent simultaneously a numerical response and several factors, numerical or categorical, each with at least two levels. They serve to recognise differences between conditions and possible interactions. They are exploratory tools of the causal chain, not substitutes for inferential or experimental verification.

The design requires data that distinguish the levels: if each shift uses a single material, shift and material are not separated by the simple chart. This caution is a deduction from the need to attribute the variability to distinct factors, not an adjustment procedure developed in the slides.

### 3.2 Positional, cyclical and temporal variability

The sources distinguish variability within units or positions, between consecutive units and between moments. The examples include positions on the part, machines, workstations, lots, transactions, shifts and set-ups. One source suggests, in the investigation model illustrated, three to five consecutive units, two to five positional measurements and at least three moments. These are sampling indications for observing the components, not universal minimums of validity.

Consolidated procedure:

1. Define the response and the relevant levels of observation.
2. Measure positions and units keeping identity and time order.
3. Represent individual data and summaries by group without losing the components.
4. Compare the width within units, between units and between moments.
5. Link the prevailing component to events or conditions to investigate.
6. Verify the mechanism before choosing the corrective action.

### 3.3 The rods example: diagnosis before investment

The case starts from diameters with specification 0.250±0.001 inches and process tolerance 0.0025 against 0.002 of specification. The solution initially hypothesised is to buy a new machine. The Multi-Vari reveals an important time component, with a change around 10:00. The investigation links the behaviour to the break, replenishment and temperature of the coolant. The positional variations also suggest incorrect settings. The source reports an improvement through continuous replenishment and correction of the settings, avoiding the investment.

The figure and the account support the path **pattern, question on the change, process verification, action**. The percentages of variability reported are approximate and are not accompanied by a calculation of variance components. The use of Cpk in the ratio between widths alone also presupposes centring: do not turn the account into a general procedure for estimating capability.

Slide 16 states that finding the dominant family makes it possible to exclude the others. The same example, however, retains secondary positional causes. The consistent reading is to **prioritise** the dominant family, without declaring the other components absent.

### 3.4 Interactions: when an aggregate mean hides the behaviour

The example of three metals and three times contains 27 resistance measurements. The charts show that the change as the time varies does not have the same shape for every metal. The main effects chart summarises means; the interaction chart shows different profiles. The presenter's note makes explicit that the effect of time depends on the type of metal.

Do not therefore conclude that a single best time exists for all materials by looking only at a mean. Non-parallelism guides the interaction analysis; the figure alone does not quantify the statistical uncertainty or demonstrate significance. The link to multiple regression and DOE is developed in the relevant documents.

### 3.5 A variant showing the risk of aggregation

The services course uses heart rate and stratifies by sex, physical activity and smoking status. The panel chart shows that the differences between smokers/non-smokers and between groups are not uniform across the levels of activity. The lesson is to read the groups and their crossings before describing a single average effect. The slide does not show a causal test nor control of the other individual characteristics: no medical or causal conclusions are drawn from it.

## 4. Ishikawa and cause diagrams

### 4.1 Defining the effect correctly

The head of the diagram must contain the problem as an effect. Each branch represents a possible explanation. The 6M families are method, machines, materials, manpower, measurement and environment. They are not mandatory categories: the examples also use families relevant to the effect and a representation by process phases.

The fishbone is proposed for well-localised effects; the phase diagram helps when the transformation sequence makes a complex phenomenon clearer. The first structure is immediate but may be incomplete if used mechanically; the second makes explicit the phase to which a cause refers but may make a quick general classification harder.

### 4.2 Two ways of building it

With **classification**, the families are chosen and the branches detailed down to elementary factors. With **listing**, a list is generated first and then organised by affinity. The sources recognise that the first method facilitates the links but may develop the branches to different depths; the second broadens completeness but makes the structure more demanding.

Then proceed to a check of completeness, identify the most probable causes with historical data, measurements, observations and experience, and design the verifications. If a branch is too complex, develop it in a separate diagram. If the effects are different, separate them instead of looking for a single generic explanation.

### 4.3 What validating means

One source proposes investigations and trials, indicating correlation, multivariate analysis, time series, ANOVA and DOE as possible tools. The list does not indicate that all the causes must be verified with a regression or a test. The observable prediction of the hypothesis must be made precise: which conditions differ, which data are needed and which result supports or weakens it. This last step is a synthesis of the scientific method of the corpus.

The case of payment delays contains both possible factors and actions already proposed. An action written next to the branch does not demonstrate the mechanism: it is necessary to verify whether the factor explains the delay and then whether the action modifies it.

## 5. Priority of hypotheses: risk and FMEA

### 5.1 Probability–impact matrix

The source assigns probability and impact on arbitrary but shared scales and calculates R=P×I. The figure uses levels 1–4 and risk colours. The estimates can help choose the order of the investigations when resources are limited. They are not measured probabilities if the group has assigned only ordinal categories.

**Central caution:** the passage of the slide from the matrix to a box titled "root causes" does not show the experimental verification. The matrix selects priority causes, it does not prove that they are root causes. Preserve the state of the evidence and avoid calling the highest score "validated".

### 5.2 Structure and function of the FMEA

The FMEA identifies potential failure modes, causes, effects on the customer, priority and preventive/corrective actions. It is technical documentation to be updated throughout the life of the process or product. The failure mode describes how the requirement is not met; the effect concerns the consequence for the customer; the cause describes the possible mechanism that determines the mode.

The logical path includes function/requirement, failure mode, effects and severity, causes and occurrence, existing preventions, detection controls, priority, actions and new assessment after implementation. The preventions of the cause are not the same thing as the controls that detect the cause or the failure already occurred.

### 5.3 Assessing the indices without confusing their direction

Severity S concerns the effect, with a scale of 1–10. Occurrence O is assessed for each cause and considers the preventions already present. Detection D concerns the controls and runs in the inverse direction to the ability to detect: 10 indicates absence/uncertainty of the control, 1 almost certain detection. The product is:

\[
RPN=S\times O\times D.
\]

The tables of the source provide descriptors and example rates. Do not use them as updated industry standards or binding thresholds: no external regulatory verification was carried out. The product of ordinal scores is a priority tool of the model presented. Identical values can come from different severities, frequencies and controls; this follows algebraically from the product and requires keeping the components visible.

The actions must be formulated specifically and may concern design, process or control. After implementation, record what was actually done and reassess the indices. Also update unforeseen failures, causes and effects, wrong estimates and controls added or removed. A reduction of the RPN estimated before implementation is not equivalent to a measured result.

## 6. Pareto: frequency, cost and stratification

### 6.1 Question and construction

The Pareto orders categories so as to make priorities visible. The construction includes definition of the categories, counting, descending ordering, percentages and cumulative, possible grouping of the minor items and chart. The 80/20 is described as an empirical principle; the actual diagram can have a different distribution.

The categories must correspond to the count chosen: defects, defective units, types of operation or validated causes are different entities. A Pareto by type of defect identifies where the effect is concentrated, not necessarily the causes of the phenomenon. This distinction is a synthesis of the definition of Pareto and of the request to validate the causes.

### 6.2 The criterion changes the priority

The material requires also considering severity or cost. For each category, unit and total cost are determined, the categories are reordered by total cost and compared with the Pareto of frequencies. In the scrap charts the order changes when moving to cost. The most frequent item is not automatically the greatest economic loss.

In the case of administrative operations, 8,036 defects are distributed among types of activity. The first item weighs 33.7% and the first three about 68.2%. The comparison with repair times changes the weight of the operations: the material thus provides two different reasons for choosing where to intervene. Do not assume that the category also has the highest defect rate if the number of operations performed is missing.

### 6.3 Cascade and before/after comparison

A priority category can be further stratified and analysed with a cascade Pareto. The sources show breakdowns by groups and departments and a comparison by shifts. The night shift has more total defects in the example, but the chart does not show here a rate per volume produced: distinguish defect load and propensity to defect.

In the before/after comparison observe absolute consistency, order of the categories and cumulatives, keeping period, opportunities and population comparable. The source shows totals 1,045 and 554, so the percentage height alone or the change of the main item does not summarise the whole improvement. The caution on denominators is a synthesis of the traceability and of the comparison proposed.

## 7. The 5 Whys: from symptom to mechanism

The technique builds a chain of questions. The examples distinguish immediate restoration from the change that avoids recurrence: replacing a fuse does not address the entry of contaminant into the lubrication pump; changing the toner does not solve the maintainer's access block if the necessary contact person is missing.

The most useful starting point is a **specific event**. The sources make this explicit for missing the deadline of a specific software package. The climb can then reach systemic conditions. The prescription to ask "at least five times" is formulated in the material; the number does not prove that the fifth link is true or sufficient.

Consolidated procedure: describe the event, propose the first link, look for evidence of it, continue on the conditions that make it possible and identify a verifiable countermeasure. If a link is not supported, stay at the level of hypothesis and collect data. This integration of verification is a synthesis with the explicit request to validate the causes.

In the software case, the source shows that stopping at the change of requirements or continuing to their initial definition leads to different interventions. The case does not universally demonstrate the effectiveness of a particular way of developing: it shows why the depth and correctness of the mechanism change the solution.

## 8. Integrating tests and models in the verification of causes

The operational question precedes the test: it is necessary to understand whether a mean, dispersion, proportion or relation between variables is of interest. Type of response, number of groups, pairing and distributional conditions determine the path. The in-depth treatment of inference and tests develops the families actually supported by the corpus.

For quantitative relations it is necessary to distinguish form of the association, correlation coefficient, predictive model and causal explanation. Significance, accuracy and adequacy of the model are different verifications; the in-depth treatment of correlation and regression deals with coefficients, residuals, multiple models and limits. A statistically significant result does not by itself authorise intervening on the X as a cause.

**Synthesis of the passage from hypothesis to decision:** make explicit what one expects to observe, which conditions are compared, what could produce the same evidence and which further proof is needed before the intervention. The reduction of uncertainty may require a return to the data plan or a controlled trial in Improve.

## 9. Analyze from a Lean perspective

### 9.1 From the current state to an explanation of the inefficiencies

The sources associate Analyze with the identification of wastes in the current VSM and with the design of the future state. The diagnosis must link waits, WIP, set-up, quality, availability and handoffs to the conditions that generate them. Drawing a tidier future map does not demonstrate that the process can sustain the demand.

The case illustrated reduces set-up, improves conformity and availability and modifies one step by increasing resources. The map goes from overall cycle time 73 to 63 minutes and lead time 9.05 to about 0.8 days, with a 480-minute day. The future flow ratio is therefore (63/480)/0.8≈0.164, that is about 16.4%, against about 1.7% initially. The strong variation derives mainly from the reduction of the queues, not only from the ten minutes of processing saved. The results are those of the teaching model and do not demonstrate the validity of the assumptions on resources and availability for a new process.

The Spaghetti Chart represents the physical path of product, file or operator on a plan. It can extend to the information exchanges that influence operations. It serves to assess layout and handoffs with the distances actually travelled. The drawing prepares the intervention on the flow; it does not require every DMAIC project to redesign the layout.

### 9.2 Balancing and alternatives to continuous flow

Balancing concerns the load distributed among resources and steps with respect to the rhythm required. The sources aim at avoiding overload and accumulations, considering skills, tools and handoffs. The future VSM may require changes of resources, quality, set-up or availability: the example does not demonstrate that doubling resources is always the correct way to halve a time.

When continuous flow is not practicable, the Lean course proposes FIFO for disconnected or unbalanced processes, with order of entry/exit and limited capacity. It also proposes transfer cycles, integration events with prepared inputs and a single point for starting priorities. These are alternatives to choose according to the interdependencies; not procedures to apply all indiscriminately.

### 9.3 Standard, observation rhythm and variable demand

The standard makes normal operation recognisable and prepares maintenance. The pitch is an observation interval at the pacemaker frequent enough to allow recoveries. For demand peaks, the source asks to understand whether they are self-induced or real and to define a plan for abnormal conditions with a trigger. The conventions "planned cycle time 92–95% of takt" and capacity for 80% of the demand conditions belong to this specific presentation; they are not universal DMAIC targets.

The 5S documented in the sources distinguish separation, order, intelligent cleaning, standardisation/communication and adherence over time. They are a path of intervention and maintenance, with diagnostic use for recognising wastes and sources of defects. The application procedures are linked to Improve and Control.

## 10. Legitimate conclusions and criterion to move on

A useful outcome of Analyze must distinguish:

- **Observation:** difference or pattern actually present in the data.
- **Hypothesis:** mechanism that could explain the observation.
- **Priority:** reason to invest first in a verification.
- **Verification evidence:** result of the comparison, model or trial and its conditions.
- **Decision:** intervention or further investigation justified, with the residual uncertainty.

This distinction is a synthesis of the creative/rational separation of the Ishikawa and of the scientific method.

Do not advance on the basis of a vote, a high RPN, a Pareto cumulative or a correlation alone. Nor is it necessary to demonstrate every imaginable cause: the evidence must be sufficient to design an intervention and a verification consistent with risk and objective. If a hypothesis is disproved, keep the result and resume the search; if the conclusion depends on missing data, go back to Measure; if the relation requires a trial on the factors, bring to Improve a precise experimental question.
