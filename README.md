# Kachi

*Statistical process analysis.*

Kachi is a Python/Streamlit application for process improvement and quality work: guided pages for statistical analysis, quality tools, design of experiments and reporting, plus an AI Assistant that explains, guides and runs the same analyses on your data. No notebooks or code are needed. It is meant as an accessible alternative to common statistical analysis software, not as a replacement for expert methodological judgement.

The complete documentation of every page is in [USER_GUIDE.md](USER_GUIDE.md), also available on the **User Guide** page of the application.

## Screenshots

All pictures use `examples/precision_manufacturing.csv`.

**Home**: the areas of the application, with every page in the side menu.

![Home page](assets/home.png)

**Graphical Analysis**: a histogram of `material_hardness` and a box plot of `vibration_level` by `machine_id`.

![Histogram](assets/histogram.png)

![Box plot](assets/box_plot.png)

**ANOVA**: a two-way ANOVA of `vibration_level` by `machine_id` and `shift`, with its main-effect charts.

![Two-way ANOVA](assets/anova.png)

**AI Assistant**: a methodological question about FMEA, then a Pareto analysis run on the loaded data, ready to add to the report.

![AI Assistant chat](assets/ai_assistant_chat.png)

**Report**: the analyses collected in the Report Builder, with the executive summary, and the preview of the HTML report.

![Report Builder](assets/report_builder.png)

![HTML report preview](assets/report_preview.png)

## Features

Manual pages, working on the dataset you upload:

- loading and preparation of CSV, XLSX and XLS files, with date recognition and derived period columns;
- overview, types, missing values, duplicates, descriptive statistics and IQR outliers;
- exploratory charts;
- Shapiro-Wilk and Anderson-Darling normality;
- parametric, non-parametric and proportion tests, and the chi-square test of independence;
- one-way and two-way ANOVA with Tukey post-hoc;
- correlation, simple and multiple linear regression, logistic regression, and stepwise selection for both;
- Pareto analysis;
- I-MR, Xbar-R, P and C control charts;
- normal capability with Cp/Cpk/Pp/Ppk, DPMO and sigma level;
- Cause & Effect Matrix and FMEA with RPN, from tables you enter;
- two-level full factorial DOE: design generation and analysis;
- Report Builder with comments, preview and HTML/Excel export.

**AI Assistant** (page 15), answering in your language:

- explains statistical and process-improvement concepts and how the application works, helps you frame a problem and plan a DMAIC path;
- runs 44 registered analyses and charts covering the functions of pages 01–14, up to five per request, only after the application has checked dataset, columns, types, parameters and methodological suitability;
- discusses validated results and drafts e-mails, comments and summaries from them;
- manages the report, dataset preparation, summary tables per period and downloads on request;
- **Statistical Assessment**: takes one question about your data and, after a short form and your confirmation of the column roles, runs by itself the analyses of the Define, Measure and Analyze stages and delivers a written review. While it works, the chat shows only its progress; at the end it shows the review and every analysis it ran, each with its parameters.

## Requirements

- Python 3.13 (the versions in `requirements.txt` are those tested with Python 3.13.14).
- For the AI Assistant only: an account with a supported AI provider, or a local Ollama installation. The manual pages work without it.

## Installation and start

From the folder of the project:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS and Linux, activate the environment with `source .venv/bin/activate`.

## AI provider configuration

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

## What is sent to the AI provider

Every statistical number is computed by the application's Python functions, never by the language model. The model receives your messages, a limited profile of the dataset (types, missing values, distributions, frequent category labels, minimum, maximum and date range of a column; never rows), the facts you declared and the tables of validated results. It never receives dataset rows, identifier values, figures, the content of the report or credentials. It never generates replacement data, imputes or removes observations, or executes generated code. Details: sections 15 and **Statistical Assessment** of [USER_GUIDE.md](USER_GUIDE.md).

## Guarantees

- Numeric parameters come from you, from a default or from a validated result; a one-sided test runs only after you confirm its direction.
- No observation is invented, imputed, removed or modified silently; changes to the dataset or the report wait for your confirmation.
- The assistant's text is checked: numbers absent from the results, causal wording on associations and capability judged without a stable control chart add fixed notes.
- Methods the application does not implement (for example CUSUM and EWMA charts, Kruskal-Wallis, Box-Cox, Weibull or Gage R&R) are explained and declared not available, never replaced by a similar method or simulated.

## Known limitations

- Control charts apply only the implemented rules (points beyond the limits, runs on the same side); stability is never assumed.
- Normal capability does not check normality automatically: the methodological warning is part of the result.
- Cause & Effect Matrix and FMEA compute only from the scores you provide.
- The quality of the explanations depends on the configured model; the assistant's memory lasts for the current session.
- The interface and the fixed texts of the application are in English; the assistant answers in the language of your question.

## Example datasets

The `examples/` folder contains synthetic data for continuous processes, defects, control charts, capability, planning tools and DOE.

`precision_manufacturing.csv` (6,000 synthetic parts from four machines on two lines and three shifts, with a yes/no `nonconforming` outcome, a numeric `dimensional_deviation` and the time of production) suits the AI Assistant and the Statistical Assessment, as well as the chi-square test and logistic regression. A question to start an assessment: *Which conditions are related to nonconforming parts?*

## Methodological note

Kachi supports the analysis; it does not replace the judgement of whoever knows the process. Read every conclusion together with knowledge of the process, the quality and representativeness of the data, the measurement system, the assumptions of each method and the design of the study. A difference supported by the data is an association, not a proof of cause. In saturated DOEs, or without residual degrees of freedom, effects can serve for screening, but p-values and inferential conclusions are not reliable.

## License

Released under the [MIT License](LICENSE).
