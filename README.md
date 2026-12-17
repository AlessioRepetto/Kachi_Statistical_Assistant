# Kachi

*Statistical process analysis, data understanding and AI-guided problem solving.*

Kachi is an open-source Python/Streamlit application for process improvement and quality work. It has guided pages for statistical analysis, quality tools, design of experiments and reporting, plus an AI Assistant that explains, guides and runs the same analyses on your data. No notebooks or code are needed. It is meant as an accessible alternative to common statistical analysis software, not as a replacement for expert methodological judgement.

It helps you explore data, understand relationships between variables, evaluate process performance and investigate a concrete problem. It combines three complementary capabilities:

| Capability | What it is |
|---|---|
| **Statistical Analysis** | Guided pages, working on the dataset you upload, for exploring data, testing hypotheses, modelling relationships and evaluating process performance. They work without any AI. |
| **Conversational AI Assistant** | A natural-language chat, answering in your language, that explains statistical concepts and results and runs the application's analyses and charts on your data. |
| **Statistical Assessment** | A structured, AI-led workflow inside the assistant: it takes one question about your data and, after a short form and your confirmation of the column roles, runs a sequence of analyses by itself and delivers a written review. |

Kachi keeps the language model's reasoning apart from the statistical computation: the AI components interact with predefined statistical tools, and every statistical number is computed by the application's Python functions, never by the language model. The application can be used with no AI at all, or with different cloud-based and local language models.

**Project status: active development.** Kachi is under active development and has recently been made public; this README describes what the current version does.

The complete documentation of every page is in [USER_GUIDE.md](USER_GUIDE.md), also available on the **User Guide** page of the application.

**Home**: the areas of the application, with every page in the side menu. All pictures in this README use `examples/precision_manufacturing.csv`.

![Home page](assets/home.png)

## Contents

- [Key capabilities](#key-capabilities)
  - [Statistical Analysis](#statistical-analysis)
  - [Conversational AI Assistant](#conversational-ai-assistant)
  - [Statistical Assessment](#statistical-assessment)
- [Architecture and Design Principles](#architecture-and-design-principles)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Installation and Quick Start](#installation-and-quick-start)
- [AI Configuration](#ai-configuration)
- [Data Handling, Privacy and Reliability](#data-handling-privacy-and-reliability)
- [Methodological Considerations and Limitations](#methodological-considerations-and-limitations)
- [Documentation and Sample Data](#documentation-and-sample-data)
- [License](#license)

## Key capabilities

The three capabilities share the same statistical functions and the same dataset. You can use each one on its own or move between them: results from the manual pages and from the assistant can be collected in the same report.

### Statistical Analysis

Manual pages (01–14 in the side menu), working on the dataset you upload, with no AI needed:

| Area | Pages | What you can do |
|---|---|---|
| Loading and preparation | 01 | loading and preparation of CSV, XLSX and XLS files, with date recognition and derived period columns |
| Exploring and understanding the data | 02, 03 | overview, types, missing values, duplicates, descriptive statistics and IQR outliers; exploratory charts |
| Distributions and hypothesis tests | 04, 05 | Shapiro-Wilk and Anderson-Darling normality; parametric, non-parametric and proportion tests, and the chi-square test of independence |
| Comparing groups and modelling relationships | 06, 07 | one-way and two-way ANOVA with Tukey post-hoc; correlation, simple and multiple linear regression, logistic regression, and stepwise selection for both |
| Process performance and statistical process control | 08, 09, 10 | Pareto analysis; I-MR, Xbar-R, P and C control charts; normal capability with Cp/Cpk/Pp/Ppk, DPMO and sigma level |
| Tools that support improvement work | 11, 12, 13 | Cause & Effect Matrix and FMEA with RPN, from tables you enter; two-level full factorial DOE: design generation and analysis |
| Reporting | 14 | Report Builder with comments, preview and HTML/Excel export |

**Graphical Analysis**: a histogram of `material_hardness` and a box plot of `vibration_level` by `machine_id`.

![Histogram](assets/histogram.png)

![Box plot](assets/box_plot.png)

**ANOVA**: a two-way ANOVA of `vibration_level` by `machine_id` and `shift`, with its main-effect charts.

![Two-way ANOVA](assets/anova.png)

**Report**: the analyses collected in the Report Builder, with the executive summary, and the preview of the HTML report.

![Report Builder](assets/report_builder.png)

![HTML report preview](assets/report_preview.png)

### Conversational AI Assistant

Page 15 — AI Assistant, answering in your language. It is not only a way to call tools: it also supports the reasoning around the analyses. It can:

- explain statistical and process-improvement concepts and how the application works, and help you frame a problem and plan a DMAIC path;
- run 44 registered analyses and charts covering the functions of pages 01–14, up to five per request, only after the application has checked dataset, columns, types, parameters and methodological suitability;
- discuss validated results and draft e-mails, comments and summaries from them;
- manage the report, dataset preparation, summary tables per period and downloads on request.

In practice, you can ask a methodological question, ask for a specific analysis in your own words, ask for several analyses in one request (up to five), or ask what a result means. The assistant works on the dataset loaded in the session and on the results already validated in it, and it can propose an analysis without running it (for example when you ask only for an explanation, or when parameters are missing). Its memory lasts for the current session.

**AI Assistant**: a methodological question about FMEA, then a Pareto analysis run on the loaded data, ready to add to the report.

![AI Assistant chat](assets/ai_assistant_chat.png)

### Statistical Assessment

The Statistical Assessment is a separate workflow of the AI Assistant page (started with a button under the chat). Where the conversation answers what you ask, step by step, the assessment starts from one question about a concrete problem in your data, for example *Which conditions are related to nonconforming parts?*, and carries out a whole structured analysis.

It takes one question about your data and, after a short form and your confirmation of the column roles, runs by itself the analyses of the Define, Measure and Analyze stages and delivers a written review. While it works, the chat shows only its progress; at the end it shows the review and every analysis it ran, each with its parameters.

- **What you provide**: a dataset loaded in the session, with a column that measures what you want to improve (a number, a yes/no outcome or a count of defects per unit), a configured AI model, and your question in your own words and language.
- **Your role**: you describe the problem, check the four items the assistant proposes (the measure, the requirement, the time order and the column of processes running side by side) and confirm the roles of the columns. Only your own words count as your statements; what the application could not read stays empty, and you see it before confirming.
- **How the work is organised**: it goes through the stages in order, from the definition of the problem and its measure, to the starting level and how the measure behaves, to your comparison and the possible causes. At each step the assistant chooses among the analyses the application admits at that moment; the application runs them with the same checks as in the conversation. The choices have a budget (provisional: 15).
- **What you get**: a written review in your language, in a fixed order (answer to your question, starting level and target, what the data say about the possible causes, limits, how to continue), with every result under it, each with its parameters and notes, ready to add to the report.
- **Limits that matter**: one measure (or a before/after pair) and at most 30 possible causes; tests on possible causes are corrected for the number of tests run, and a test chosen after seeing a result is reported as exploratory. A difference supported by the data is an association, not a proof of cause. The assessment analyses the problem; it does not try solutions or set up controls, and tells you how to continue.

The step-by-step description, the delivery and its limits are in the **Statistical Assessment** sections of [USER_GUIDE.md](USER_GUIDE.md).

## Architecture and Design Principles

### Logical architecture

Kachi is a single Streamlit application (`app.py` and the pages in `pages/`). The statistical computation lives in plain Python functions under `src/`; the three capabilities are three ways of reaching it.

```mermaid
flowchart TD
    U["User and dataset"] --> M["Manual pages 01-14"]
    U --> C["Conversational assistant (page 15)"]
    U --> A["Statistical Assessment (page 15)"]

    LLM["Language model<br/>(configured provider)"]
    C <--> LLM
    A <--> LLM

    C --> G["Checks before running<br/>dataset, columns, parameters, suitability"]
    A --> G
    M --> F
    G --> R["Registered analyses and charts<br/>(44 capabilities)"]
    R --> F["Statistical functions in src/<br/>stats, eda, quality, doe, visualization"]

    F --> V["Validated results<br/>with parameters"]
    V --> C
    V --> A
    V --> REP["Report Builder<br/>HTML / Excel"]
    M --> REP
```

The main pieces, as they exist in the code:

| Component | Where | Role |
|---|---|---|
| User interface | `app.py`, `pages/` | Streamlit pages: 01–14 are the manual analyses and the report, 15 is the assistant and the Statistical Assessment. |
| Statistical functions | `src/stats/`, `src/eda/`, `src/quality/`, `src/doe/`, `src/data/`, `src/visualization/` | The calculations, the charts and the loading and profiling of data. |
| Registered analyses ("tools") | `src/agent/capabilities/`, `src/agent/tools/`, `src/agent/contracts.py`, `src/agent/capability_registry.py` | Each of the 44 analyses and charts is described by a contract (parameters, dataset requirements, what it returns) and run by an executor that calls the statistical functions. |
| Validation | `src/agent/validation.py`, `src/agent/nodes/` | Dataset contracts, parameter checks and the methodological suitability gate, shared by the assistant and the assessment. |
| Conversational assistant | `src/agent/conversation.py` and the modules around it | A graph with a relevance filter, a decision step with tools, a validated batch and the final explanation. |
| Statistical Assessment | `src/agent/dmaic_auto/` | The interview and sheet, the menu of admitted analyses, the cycle of choices, the execution and the delivery. |
| Model providers | `src/agent/llm_factory.py` | One entry point that builds the chat model for each supported provider. |
| Reporting | `src/reporting/` | The report state, HTML report and Excel export. |

The manual pages, the conversation and the assessment are not independent layers: they share the statistical functions, the dataset and the report. Some manual pages run their analyses through the same registered path as the assistant. The conversation and the assessment differ in who leads:

| | Conversational assistant | Statistical Assessment |
|---|---|---|
| Who leads | You, message by message | The assistant, after your confirmation of the roles |
| What the model does | Decides which registered tools to call (at most five calculations per turn) and explains the validated results | Chooses, at each step, among the options of a menu that the application builds from your answers, the data and fixed rules for each stage; writes the answer and the hypotheses of the delivery |
| What the application does | Filters the request, validates the whole batch before running anything, runs the tools, adds checks and notes to the text | Builds the menu, checks the choice, runs every calculation through the same gates as the conversation, composes the lines of the delivery from the register of what was done |
| Loops | No autonomous loop, retry or replanning | A bounded cycle of choices (provisional budget: 15), stopped by **Stop** at any time |

### Design principles

**Separation of reasoning and computation.** The language model reads your words, chooses what to run and explains results; it never calculates. Calculations are done only by predefined functions, whose results the model receives as tables. Deterministic computation does not by itself guarantee that the method was the right one, that its parameters suit your question or that the interpretation is sound: that judgement stays with you (see [Methodological Considerations and Limitations](#methodological-considerations-and-limitations)).

**Reusable statistical capabilities.** The same functions in `src/` serve the manual pages and the AI workflows. The registered analyses are a thin, described layer over them, and some manual pages call that layer too, so an analysis run by hand and the same analysis run by the assistant use the same code.

**Tool-based AI orchestration.** The assistant does not execute anything itself. Each turn it sees a short list of analysis signatures (up to ten, chosen by relevance to your message and to the dataset, with the rest of the 44 discoverable on request), and proposes calls. Python treats every proposal as untrusted: it checks names and parameters, validates the whole batch of one to five calculations before running the first, runs them, and returns validated results to the model for the explanation. Actions on the report and on dataset preparation go through the same kind of checks and, for the irreversible ones, wait for your confirmation.

**Statistical and methodological knowledge.** What the assistant knows about the application comes from the user guide, which it consults on request; the rules on which analyses suit which kinds of variables are written in the application and applied by the suitability gate, not left to the model; each analysis also carries a description of the values and tables it produces, so the model can tell whether a tool computes what you asked for. For the Statistical Assessment, the order of the stages and the rules of what may be run at each of them are fixed in the application; the model chooses within them.

**Validation and reliability safeguards.**

- Requests to run are validated against the dataset (columns, types, minimum rows), the parameters and the methodological suitability of the analysis before anything is calculated; an error stops the remaining steps.
- Numeric parameters come from you, from a default or from a validated result; a one-sided test runs only after you confirm its direction.
- Methods the application does not implement are declared not available, never replaced by a similar method.
- The assistant's text is checked after it is written: numbers absent from the results, causal wording on associations and capability judged without a stable control chart add fixed notes.
- Results stay inspectable: each one is shown with its parameters and warnings and can be added to the report.

These safeguards validate inputs, parameters and numbers; they do not make the model's choices or explanations correct. The quality of the explanations depends on the configured model, and a wrong or poorly chosen analysis can still be requested or proposed.

**LLM provider flexibility.** Provider-specific details are confined to one module (`src/agent/llm_factory.py`), which builds the chat model for OpenAI, Mistral, Gemini, a local Ollama installation or an Ollama cloud endpoint. You can therefore use a remote or a local model, or none: the manual pages never call a model. Models differ in how well they choose analyses and explain results, and the model must support native tool calls.

**Data handling and privacy.** The application runs where you start it, calculations are local, and the language model receives only the limited information listed in [Data Handling, Privacy and Reliability](#data-handling-privacy-and-reliability), never dataset rows.

## Repository Structure

The repository contains the application, its user guide and example data. Development notes and tests are kept outside it.

```text
app.py                  Home page and entry point (streamlit run app.py)
pages/                  Streamlit pages
  00_User_Guide.py        the guide inside the application
  01_Data_Upload.py ...   manual pages 01-14: data, exploration, tests, ANOVA, regression,
  14_Report.py            Pareto, control charts, capability, planning tools, DOE, report
  15_AI_Assistant.py      conversational assistant and Statistical Assessment
src/
  data/                   loading, date recognition, data profiling
  eda/                    descriptive statistics and distribution descriptors
  stats/                  hypothesis tests, ANOVA, normality, regression, logistic regression
  quality/                Pareto, control charts, capability, Cause & Effect Matrix, FMEA
  doe/                    two-level factorial design and analysis
  visualization/          charts for each area
  reporting/              report state, HTML report, Excel export
  utils/                  shared helpers
  agent/                  AI components
    llm_factory.py          provider-neutral model creation
    conversation.py         the conversational workflow (with conversation_*.py, scope_guard.py)
    capabilities/           the 44 registered analyses and charts (contracts and parameters)
    tools/                  executors that call the statistical functions
    validation.py, nodes/   dataset, parameter and suitability checks
    grounding.py, answer_check.py   checks on the model's text
    dmaic_auto/             the Statistical Assessment
assets/                 screenshots used in this README
examples/               synthetic example datasets (CSV and Excel)
USER_GUIDE.md           complete documentation of every page
requirements.txt        Python dependencies with the tested versions
.env.example            template of the AI provider configuration
LICENSE                 MIT License
```

## Requirements

- Python 3.13 (the versions in `requirements.txt` are those tested with Python 3.13.14).
- For the AI Assistant only: an account with a supported AI provider, or a local Ollama installation. The manual pages work without it.

## Installation and Quick Start

Clone the repository and enter its folder:

```bash
git clone https://github.com/AlessioRepetto/Kachi_Statistical_Assistant.git
cd Kachi_Statistical_Assistant
```

From the folder of the project:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS and Linux, activate the environment with `source .venv/bin/activate`.

To try the application, open **01 — Data Upload & Preparation** and load a file, for example `examples/precision_manufacturing.csv`. The manual pages work at once; for the AI Assistant, configure a provider first (next section).

## AI Configuration

Open **AI configuration** on page **15 — AI Assistant** and set provider, model, optional endpoint, temperature and API key. Saving validates the fields and writes them to a local `.env` file, which stays on your computer; it does not call the provider and does not check credentials or quota. An existing key is never shown: choose **Keep the current one**, **Replace** or **Remove**.

Alternatively, copy `.env.example` to `.env` and fill it in:

```dotenv
LLM_PROVIDER=openai
LLM_MODEL=<model-name>
LLM_API_KEY=<key-if-required>
LLM_BASE_URL=
LLM_TEMPERATURE=0
```

Two optional settings, off unless set to `true`:

- `BETA_TEST_CONVERSATION_ENABLED=true` shows diagnostic panels on page 15 (the analysis plan, the investigation, the context and the last request);
- `ASSESSMENT_SHOW_INTERNAL_DIALOGUE=true` shows the internal dialogue of a Statistical Assessment (the questions it sends to the conversation and the answers) in the chat.

Supported providers:

- `openai` — requires `LLM_API_KEY`;
- `mistral` — requires `LLM_API_KEY`;
- `gemini` — Gemini Developer API, requires a Google AI Studio key in `LLM_API_KEY`; leave `LLM_BASE_URL` empty and do not enable `GOOGLE_GENAI_USE_VERTEXAI`;
- `ollama` — local, default URL `http://localhost:11434`;
- `ollama_cloud` — OpenAI-compatible endpoint, default `https://ollama.com/v1`, requires `LLM_API_KEY`.

The model must support native tool calls, and `LLM_MODEL` must be a model identifier available to your account. After editing `.env` by hand, restart Streamlit.

## Data Handling, Privacy and Reliability

### What is sent to the AI provider

Every statistical number is computed by the application's Python functions, never by the language model. The model receives your messages, a limited profile of the dataset (types, missing values, distributions, frequent category labels, minimum, maximum and date range of a column; never rows), the facts you declared and the tables of validated results. It never receives dataset rows, identifier values, figures, the content of the report or credentials. It never generates replacement data, imputes or removes observations, or executes generated code. Details: sections 15 and **Statistical Assessment** of [USER_GUIDE.md](USER_GUIDE.md).

Your data are loaded and processed in the application you run. The `.env` file with the provider settings and the key stays on your computer. With `ollama` the model is a local installation (default URL `http://localhost:11434`); with the other providers the information above is sent to the provider you configured, under that provider's own terms.

### Guarantees

- Numeric parameters come from you, from a default or from a validated result; a one-sided test runs only after you confirm its direction.
- No observation is invented, imputed, removed or modified silently; changes to the dataset or the report wait for your confirmation.
- The assistant's text is checked: numbers absent from the results, causal wording on associations and capability judged without a stable control chart add fixed notes.
- Methods the application does not implement (for example CUSUM and EWMA charts, Kruskal-Wallis, Box-Cox, Weibull or Gage R&R) are explained and declared not available, never replaced by a similar method or simulated.

These guarantees concern what the application does with your data and numbers. They are not a guarantee that an analysis is the right one for your question or that an explanation is correct.

## Methodological Considerations and Limitations

### Known limitations

- Control charts apply only the implemented rules (points beyond the limits, runs on the same side); stability is never assumed.
- Normal capability does not check normality automatically: the methodological warning is part of the result.
- Cause & Effect Matrix and FMEA compute only from the scores you provide.
- The quality of the explanations depends on the configured model; the assistant's memory lasts for the current session.
- The interface and the fixed texts of the application are in English; the assistant answers in the language of your question.

### Methodological note

Kachi supports the analysis; it does not replace the judgement of whoever knows the process. Read every conclusion together with knowledge of the process, the quality and representativeness of the data, the measurement system, the assumptions of each method and the design of the study. A difference supported by the data is an association, not a proof of cause. In saturated DOEs, or without residual degrees of freedom, effects can serve for screening, but p-values and inferential conclusions are not reliable.

## Documentation and Sample Data

- [USER_GUIDE.md](USER_GUIDE.md): the complete documentation of every page, also available on the **User Guide** page of the application.
- The `examples/` folder contains synthetic data for continuous processes, defects, control charts, capability, planning tools and DOE.

`precision_manufacturing.csv` (6,000 synthetic parts from four machines on two lines and three shifts, with a yes/no `nonconforming` outcome, a numeric `dimensional_deviation` and the time of production) suits the AI Assistant and the Statistical Assessment, as well as the chi-square test and logistic regression. A question to start an assessment: *Which conditions are related to nonconforming parts?*

## License

Released under the [MIT License](LICENSE).
