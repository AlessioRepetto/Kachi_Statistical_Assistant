# Lean Six Sigma and the operating logic of the DMAIC cycle

Labels: Explicit source = taught directly by the sources; Methodological synthesis = a link reconstructed from several sources; To be verified = a limit, a contradiction or a statement that cannot be applied automatically.

## 1. The problem Lean Six Sigma addresses

Lean Six Sigma integrates two perspectives on how a process works. The Lean perspective looks for value for the customer and for the obstacles to its flow: waiting, queued work, handoffs, useless activities. The Six Sigma perspective studies the variability of outputs and inputs in order to reduce the defect rate and make performance more repeatable. The corpus presents the two perspectives as complementary. The teaching phrase "start with Lean" does not show that every project must first follow a Lean intervention and then a statistical analysis. The choice depends on the observed problem.

A **defect** is a failure to meet a requirement or a specification. Before measuring a defect rate it is therefore necessary to know which requirement is being assessed, on which unit and with which classification rule. A **KPI** is a performance measure; it becomes useful for the project when it describes a characteristic linked to the problem and to the customer's need. The critical characteristics are presented as CTQ, for quality, CTD, for delivery, and CTC, for cost. In what follows CTQ is also used in the broader operational sense of a critical characteristic of the project, stating each time the quantity measured.

Conformity of single values alone does not exhaust the objective. The corpus proposes performance close to the target with reduced variation and illustrates, through the Taguchi loss function, that a deviation from the nominal value can generate losses even within the specification limits. The chart supports this conceptual distinction; it does not provide there a calibrated economic function to be used for any process.

## 2. Statistical thinking, system and knowledge of causes

### 2.1 A performance is a distribution

The result of a measurement is a realisation of a variable. A process that "takes about half an hour" may sometimes exceed half an hour: knowing a typical value is not enough to guarantee compliance with a specification. In the introductory example, 208 observations of the time of an activity contain 10 exceedances of the 30-minute limit, about 4.8%. The lesson concerns the move from the anecdote to the observed distribution and to the frequency of nonconformities. It does not show that this frequency stays the same under different future conditions.

Variability can concern both the dispersion around the mean and the shift of the mean over time. Two processes with the same mean value can therefore have different reliability with respect to the specification. The standard deviation, indicated by σ for the process, quantifies one component of the dispersion; it is not a universal measure of any form of instability.

### 2.2 The link between Y, X and the process

The general representation is:

\[
Y=f(X_1,X_2,\ldots,X_k)+\varepsilon
\]

Y represents the output of interest; the X represent inputs, conditions or factors of the process; f describes their transformation and relation to Y; ε represents the contribution not explained by the variables considered. The corpus clarifies that the relation is probabilistic. In the example of preparing a food product, ingredients and oven settings are X, mixing and cooking make up the process, the resulting product is Y. Factors not considered contribute to the uncertainty of the output.

This equation guides the search. **It is not in itself an estimated model nor does it prove that an X named by the team is a cause of Y.** Understanding the relations requires observations, formulation of hypotheses and verification. The material separates the definition of the problem from the search for causes and from the choice of actions precisely to avoid assuming an explanation to be true before measuring it.

### 2.3 A systems view

The systems reading considers elements, interactions and hierarchies together. Assessing each trial in isolation can hide relations that are recognisable only by comparing several conditions. The corpus recalls three dimensions, technological, human and environmental, and distinguishes intrinsic capability, stability and robustness. Robustness concerns the limited sensitivity of the output to disturbances under the conditions considered.

**To be verified:** one of the sources presents the non-additivity of single effects as a necessary condition for robustness. Here the operational definition of insensitivity to disturbances is kept; that condition is not raised to a demonstrated general criterion. Similarly, the statement that few factors explain most of the variability is a guide to the search for priorities, not a result already established for the project under examination.

### 2.4 Common causes and special causes require different actions

The sources distinguish natural variability, proper to the current system, from variability associated with particular conditions. For the first they suggest looking at the data as a whole and changing the system; for the second, identifying when or where the anomaly occurred and asking what has changed. Control charts are tools for recognising time signals useful for this distinction.

Two errors have different consequences: treating a common fluctuation as a special event can introduce useless adjustments in a stable process; treating a special anomaly as normal noise can lose an opportunity for understanding. A chart signals a condition to investigate: the concrete cause requires a process investigation. The teaching expressions "common causes internal/unknowable" and "special causes external/knowable" must not be used as an automatic classification test. The operational reference of the corpus is the behaviour of the process over time and the recognition of particular conditions.

### 2.5 The link with the System of Profound Knowledge

Deming's framework reported in the sources joins four components: understanding of the system, knowledge of variation, theory of knowledge and psychology. The performance of a part should be judged by its contribution to the aim of the system; theories must be developed and put to the test through PDCA; understanding motivations and people remains necessary even when the technical design of the system is sound.

**Synthesis for DMAIC:** reducing the time of a single activity is not enough if it increases the queue that follows; an observed variation requires distinguishing noise from change; a proposed cause requires a test; a technically valid solution requires understanding and adoption by the people. These four questions connect quantitative analysis, organisation and maintenance, avoiding reducing DMAIC to the use of statistical software alone.

## 3. Value, waste and flow

Value is defined with respect to the customer and to the use of the product or service. The classification of activities distinguishes value-adding activities, non-value-adding but necessary activities and non-value-adding activities that can be eliminated. It follows that the label "non-value-adding" does not automatically authorise elimination: it is necessary to understand why the activity exists and what function it serves.

The presentations adopt a taxonomy of **ten wastes**. It is a classification of the corpus, useful as a set of observation questions:

| Waste | What to look for in the process |
|---|---|
| Overproduction | Outputs not requested, produced early or in excessive quantity |
| Waiting | People, documents, information or resources that stop progress |
| WIP | Work started or received and still waiting to be completed |
| Defects | Corrections, rework, complaints and retrieval of missing information |
| Motion | Movements of people that add no value |
| Transport | Unnecessary passing of objects, documents or information |
| Process waste | Double entries, superfluous steps, needlessly complex procedures |
| Misused skills | Knowledge concentrated, poorly used or not spread |
| Disturbances | Interruptions that fragment the work |
| Information and communication | Information that is missing, excessive, scattered or not shared |

The ideal flow is a succession of activities in which the work advances without stopping between one step and the next. It serves as a reference for observing queues and interruptions, not as an already realistic description of every process. The Value Stream Map makes the current flow visible and allows it to be compared with a future state. The source insists on observation at the workplace: a map built only from procedures or in a meeting may represent the imagined process instead of the actual one.

## 4. Which problems to address with DMAIC

### 4.1 Project selection

The introductions link selection to a business problem, to the customer and to the priorities of the organisation. The project must have a scope on which the team can intervene and a result that can be recognised through data. For problems with an already known solution the sources recall quick wins: starting a whole research path may be disproportionate.

**Methodological synthesis:** to decide whether to start, it is necessary to distinguish at least the severity of the effect, the uncertainty about the cause or the solution and the concrete possibility of acquiring data and intervening. An important problem outside the authority of the team requires a different definition of the scope or a different governance. An objective that is merely desirable is not enough to identify a verifiable project.

The sources describe projects with an indicative duration between four and eight months, with a declared economic return and limited resources; one version explicitly requires a concluding pilot test. These are characteristics of the organisational model presented. They are not converted here into a duration, ROI or pilot test required for every DMAIC initiative. What remains essential is the need to demonstrate the effectiveness of the change with a verification consistent with the problem.

### 4.2 DMAIC and design

The corpus associates DMAIC with the improvement of existing processes and DMADV/DFSS with the design or redesign of processes and products. The introductory diagram asks questions about the existence and the capability of the process. The decision must not be reduced to the rule "a low capability index imposes DMADV": the presentation gives a high-level orientation, while the choice requires an assessment of the possibility of improving the current system. The corpus does not develop here a complete DMADV manual.

## 5. The five phases as a chain of evidence

The general sequence is Define, Measure, Analyze, Improve, Control. The sources relate it to PDCA and to a scientific learning process. Each phase reduces a different uncertainty and prepares the following decisions.

| Phase | Operational question | Evidence/output to build | Next link |
|---|---|---|---|
| Define | Which effect is problematic, for whom and within which scope? | Problem, customer, CTQ, boundaries, objective and project agreement | Establishes what and where to measure |
| Measure | What is the performance today and how reliable are the data? | Operational definitions, detailed map, data plan, assessment of the measurement, baseline | Provides interpretable data for verifying the causes |
| Analyze | Which factors explain the problem and which hypotheses withstand verification? | Candidate causes, comparisons and models, evidence and limits | Identifies levers on which to build the interventions |
| Improve | Which change works in the context and with what consequences? | Alternatives assessed, relevant experimentation, verification of the improvement, implementation plan | Defines the process to be transferred and governed |
| Control | How to recognise deviations and maintain the result? | Standards, responsibilities, monitoring and reactions, transfer to the process owner | Feeds the maintenance and the following improvement cycles |

The table is a **methodological synthesis** of the roadmap, not a list of documents that are mandatory regardless of the context.

### 5.1 Define: agreeing on the effect before the explanation

Define links the strategic reason to a concrete problem. SIPOC and VoC help identify the process, the recipients and the requirements. The Charter makes the objective, scope, responsibilities and initial hypotheses explicit. The economic rationale of the project and the Problem Statement have different functions: the first explains why to intervene, the second circumscribes what does not work.

### 5.2 Measure: making performance comparable

Measuring requires more than an initial number. It is necessary to verify the definition of the CTQ, the ways of classifying defects and the adequacy of the measurement system. The roadmap allows the Problem Statement, CTQ and Charter to be refined after the measurement: the initial agreement can be corrected when the data show that the problem had been poorly defined.

### 5.3 Analyze: moving from hypotheses to evidence

The method includes exploration of the possible causes and verification of the relevant relations. A list of causes, a vote of the group or an association chart do not by themselves fulfil both functions. The choice between group comparisons, variability analysis and quantitative models depends on the question and on the data. The standalone treatments of inference and tests and of correlation and regression deepen these decisions without turning a particular method into a universal requirement.

### 5.4 Improve: verifying the change

The solutions must respond to the causes or constraints that emerged. The sources propose alternatives, criteria of effectiveness and feasibility, risks and costs; the roadmap includes experimentation, selection and verification of the results. DOE appears as a possible tool for studying several factors and interactions. Its presence in the roadmap does not show that it is needed in every project.

The reading of the DOE cases specifies an important link with Analyze: the average effect of an X can hide an interaction; a non-significant main term may need to remain in a hierarchical model that contains the interaction. The choice of the model and of the intervention therefore requires more than the mechanical comparison of p-values.

### 5.5 Control: transferring a management capability

Control includes standardisation, control of the improved process, learning and transfer to the Process Owner. The result to be maintained must be accompanied by responsibilities and ways of reacting. The sources link improvement to an alternation between change and maintenance of the new state. A project concluded without transfer leaves this logic incomplete.

Stability over time, compliance with the specifications and centring are distinct questions. Some definitions in the sources overlap them: the Control chapter records the conflict and reconstructs the charts from the formulas and the consistent examples. The statistical signal triggers a search and a reaction plan; it does not by itself identify a cause nor does it necessarily coincide with a defect.

## 6. Moving on, going deeper or going back

**Methodological synthesis of the dependencies between phases:** advancement is justified by sufficient evidence for the next decision, not by having filled in all the tools named in a course.

- From Define to Measure: the problem and the CTQ must be clear enough to design a measure. A CTQ that is still vague requires going back to the translation of the need.
- From Measure to Analyze: data, definitions and the measurement system must allow reliable comparisons. If the classification of defects changes, the comparison with the baseline must be reviewed.
- From Analyze to Improve: it is necessary to know which hypotheses are supported, which remain uncertain and what the change is intended to verify. The residual uncertainty must be carried over to the design of the trial.
- From Improve to Control: the verification must concern the target performance and the actual conditions of use. A circumscribed trial does not by itself authorise an unlimited generalisation.
- In Control: new signals or loss of the result may require a verification of the measurement, of the cause, of the implementation or of the adequacy of the process design.

The roadmap supports the consolidation of the Charter in Measure and the final transfer of the process. The unified formulation of these criteria is an operational deduction, not a literal list attributed to a single slide.

Gate review, GANTT, capability analysis, ROI and pilot test may be relevant; the sources place them in specific paths. The general principle reconstructed is to make the problem, data, causes, effectiveness and maintenance verifiable. The organisational form of the verification must be agreed in the project.

## 7. Governance and responsibilities

The presentations distinguish management, Champion, Sponsor, methodological expertise and team. Management links the programme to the priorities; Champion and Sponsor support the choice, the resources and the relationship with management; the figures with statistical and methodological expertise support the projects; the project leader conducts the work; the members contribute knowledge of the process. The percentages of time devoted to the different roles are examples of the model presented, not necessary standards.

The value of distinguishing the roles is to prevent a technical decision from replacing a decision of organisational responsibility or vice versa. The team must recognise when specialist expertise is necessary, without using the title of a role as proof of the validity of an analysis. The Process Owner must receive a usable process and control plan when the project group ends its mandate.

## 8. Metrics and conventions not to confuse

The **sigma-level** is presented as the distance between the mean and the specification limit expressed in units of standard deviation. The corpus associates level six with 3.4 parts per million and some introductions explicitly recall the convention of the 1.5 sigma shift. The others omit this clarification in the definition slide. The conversion must not be used without specifying the convention adopted.

σ, sigma-level, defect rate, DPMO, yield and capability have different meanings. A smaller standard deviation, for the same position and specification, can reduce exceedances; a higher sigma-level instead expresses a greater standardised distance from the limit. The word "sigma" alone does not make it possible to understand which of the two quantities is being discussed. The formulas and conditions are developed in Measure.

The introductory tables that associate quality levels with percentages of turnover lost to non-quality are illustrations of the economic relevance of the problem. They are not estimates that replace the costs of the project. The corpus also distinguishes tangible costs and components that are difficult to measure: rework, scrap and inspection are different from loss of trust and scattered information.

## 9. Cross-cutting methodological errors

The sources make it possible to recognise a coherent set of errors:

- Defining a project as an already chosen solution, without making the problem explicit.
- Using a mean value as a guarantee of the single future performance.
- Confusing a plausible factor with a verified cause.
- Collecting data without shared definitions or with an inadequate measure.
- Correcting every oscillation of a process without distinguishing its natural behaviour.
- Seeking a local optimum while ignoring interactions, queues and handoffs in the system.
- Selecting a solution only because it is familiar, without comparing effectiveness, feasibility, risk and cost.
- Concluding with the initial improvement without arranging for maintenance and transfer.

The documentary base keeps the distinction between what is **observed**, **hypothesised**, **verified under given conditions** and **still uncertain**. This distinction is the most important link between the phases and the criterion with which to read the tools of the following chapters.
