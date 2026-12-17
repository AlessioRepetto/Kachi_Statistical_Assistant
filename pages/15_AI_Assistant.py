from __future__ import annotations

import pandas as pd
import streamlit as st

from src.agent import summary_table
from src.agent.actions import ActionRefused, add_results, in_summary, left_out_line, summary_block
from src.agent.capability_registry import CAPABILITIES
from src.agent.checks_tables import blank_fmea_template
from src.agent.configuration import (assessment_dialogue_shown, beta_test_conversation_enabled, configuration_values,
                                     save_configuration)
from src.agent.conversation import pending_choices, run_conversation_decision_turn, run_conversation_turn
from src.agent.dataset_actions import (
    SUPPORTED_EXTENSIONS,
    excel_sheets,
    file_kind,
    format_preparation_summary,
    prepare_dataset_with_report,
    read_uploaded_dataset,
)
from src.agent.dmaic_auto import screen as project_screen
from src.agent.dmaic_auto import session as project_mode
from src.agent.dmaic_auto import texts as project_texts
from src.agent.llm_factory import LLMConfigurationError, SUPPORTED_PROVIDERS, get_chat_model, load_llm_settings
from src.agent.investigation import readable_lines as investigation_lines
from src.agent.presentation import plan_view
from src.agent.proposal_check import gives_assessment
from src.agent.rendering import figures_for, panel_details, table_title, tables_for
from src.agent.session_support import (
    build_ports,
    clear_conversation,
    dataset_csv_bytes,
    design_artifacts,
    init_session,
    plan_csv_bytes,
    plan_xlsx_bytes,
    register_table,
    report_exports,
    report_signature,
    sync_dataset,
)
from src.data.loading import clean_column_names
from src.reporting import report_state
from src.utils.date_widgets import column_choice_controls, column_choices, date_options, date_summary, file_identity


PAGE_DOE_KEY = "doe_page_file"  # the DOE page's file, as on page 13

st.set_page_config(page_title="AI Assistant", page_icon="🤖", layout="wide")
report_state.initialize_report_state()
init_session(st.session_state)


@st.cache_resource
def _load_configured_model(settings):
    return get_chat_model(settings)


CATEGORY_LABELS = {"descriptive": "Descriptive and data quality", "statistics": "Statistics", "hypothesis_test": "Hypothesis tests",
                   "quality": "Quality, SPC and capability", "doe": "DOE", "graphics": "Exploratory charts"}

st.title("15 — AI Assistant")
st.markdown(
    """
    Describe what you want to understand about your data, even in colloquial words: the assistant interprets the
    Six Sigma objective, proposes a plan of analytical operations and runs only the steps supported by the registered
    capabilities, after validating the request, data and parameters. It covers the analyses, charts, DOE plans and the
    C&E/FMEA tables of the manual pages; tables and charts of the results stay in the local runtime and the report is managed
    from the **Report** panel. Relevant but unavailable methods are declared as limitations, never replaced by
    similar analyses.
    """
)
st.info("The full guide is available on the **User Guide** page in the side menu.")

with st.expander("Analyses the assistant can run", expanded=False):
    for category, label in CATEGORY_LABELS.items():
        members = [capability for capability in CAPABILITIES if capability.category == category]
        st.markdown(f"**{label}**")
        for capability in members:
            st.markdown(f"- **{capability.name}**: {capability.purpose}")

st.caption("The assistant can also explain all the manual pages using only the approved guide.")
st.caption("You can write in natural language: the answer is given in the language of the question.")

data = st.session_state.get("data")
sync_dataset(st.session_state, data, st.session_state.get("file_name"))
if data is None:
    st.info("No dataset loaded. Help requests are possible, but analyses on data require CSV, XLSX or XLS: "
            "upload them from the “Dataset” panel below or from the Data Upload page. Analyses from counts, DOE plans and "
            "C&E/FMEA tables do not require the dataset.")
else:
    file_name = st.session_state.get("file_name", "dataset in session")
    st.success(f"Dataset available: {file_name} — {len(data)} rows × {len(data.columns)} columns.")

configuration = configuration_values()

if st.session_state.pop("assistant_config_saved", False):
    st.session_state.pop("assistant_config_api_key", None)
    st.session_state.pop("assistant_config_key_action", None)
    st.success("Configuration saved to .env and applied. Verification with the provider will happen at the next request.")

with st.expander("AI configuration", expanded=not configuration.get("LLM_MODEL")):
    st.caption("Shared application settings, saved in the local .env file. "
               "You can also edit an existing configuration; saving does not send requests to the provider.")
    with st.form("assistant_configuration"):
        providers = sorted(SUPPORTED_PROVIDERS)
        current_provider = configuration.get("LLM_PROVIDER", "").strip().lower()
        provider = st.selectbox("Provider", providers, index=providers.index(current_provider) if current_provider in providers else 0,
                                key="assistant_config_provider")
        configured_model = st.text_input("API model", value=configuration.get("LLM_MODEL", ""), key="assistant_config_model")
        base_url = st.text_input("API endpoint (optional)", value=configuration.get("LLM_BASE_URL", ""),
                                 help="Leave empty to use the provider's default endpoint.", key="assistant_config_base_url")
        temperature = st.text_input("Temperature (0–2)", value=configuration.get("LLM_TEMPERATURE", "") or "0",
                                    key="assistant_config_temperature")
        st.caption("API key present: " + ("yes" if configuration.get("LLM_API_KEY") else "no") + ".")
        key_action = st.selectbox("API key handling", ["Keep the current one", "Replace", "Remove"],
                                  key="assistant_config_key_action")
        new_api_key = st.text_input("New API key", type="password", key="assistant_config_api_key",
                                    help="Fill in this field and choose Replace. Local Ollama does not require a key.")
        submitted = st.form_submit_button("Save configuration")
    if submitted:
        try:
            save_configuration({"LLM_PROVIDER": provider, "LLM_MODEL": configured_model, "LLM_BASE_URL": base_url,
                                "LLM_TEMPERATURE": temperature},
                               api_key_action={"Keep the current one": "keep", "Replace": "replace", "Remove": "remove"}[key_action],
                               new_api_key=new_api_key)
        except LLMConfigurationError as exc:
            st.error(str(exc))
        else:
            _load_configured_model.clear()
            st.session_state["assistant_config_saved"] = True
            st.rerun()

try:
    llm_settings = load_llm_settings()
    model = _load_configured_model(llm_settings)
    configuration_error = None
except LLMConfigurationError as exc:
    model = None
    llm_settings = None
    configuration_error = str(exc)
except Exception:
    model = None
    llm_settings = None
    configuration_error = "The configured provider cannot be initialized. Check the LLM variables without sharing the API key."

if configuration_error:
    st.error(
        f"LLM configuration not available: {configuration_error} "
        "Open “AI configuration” to set the provider, model and, for cloud providers, the API key."
    )
elif llm_settings is not None:
    st.caption(
        f"Configured provider: `{llm_settings.provider}` · API model: `{llm_settings.model}`. "
        "The model identifier must be available through the provider's API."
    )


ports = build_ports(st.session_state, report_state)

st.caption("A conversational assistant with a filter for clearly unrelated requests. At most five validated calculations "
           "per turn. Report, dataset preparation and downloads can also be managed in chat (removal, "
           "clearing and applying the preparation ask for confirmation with a button). Proposed analyses run only with "
           "their button.")
st.caption("Statistical Assessment: describe your question, complete the interview and confirm the column roles. "
           "When the assessment can proceed, it writes to the chat for you in Measure and Analyze, runs proposed "
           "analyses and gives you the phase summaries. Stop ends the assessment after the current exchange.")


def _choose(choice: str, token: str) -> None:
    st.session_state["agent_decision"] = {"choice": choice, "token": token}


def _project_button(action, drawn: str) -> None:
    action(st.session_state, drawn)  # a click drawn on another state of the project does nothing


def _submit_answers(drawn: str, keys: list[str]) -> None:
    """Queue an explicit update with the revision of the draft that showed the button."""
    values = [st.session_state.get(key) or "" for key in keys]
    st.session_state["dmaic_auto_submitted"] = {"token": drawn, "answers": values[:-1], "note": values[-1]}


# The chat input and a clicked button are processed before the panels so that they show the state after the request.
# Without a DMAIC project (or after its delivery) the messages and the buttons go to the conversational mode; the
# first message of the interview goes to the project; while Define waits for confirmation and during the work the
# input is off.
project_mode.check_data(st.session_state)
project_phase = project_mode.phase(st.session_state)
prompt = st.chat_input(
    "Ask for information, request an analysis or a report operation",
    disabled=model is None or project_phase in project_mode.NO_CHAT,
)
decision = st.session_state.pop("agent_decision", None)
submitted = st.session_state.pop("dmaic_auto_submitted", None)
if submitted and model is not None:
    with st.spinner("Processing your answers and checks..."):
        project_mode.submit(st.session_state, submitted["token"], submitted["answers"], submitted["note"], model)
    data = st.session_state.get("data")
elif prompt and model is not None:
    st.session_state["agent_messages"].append({"role": "user", "content": prompt})
    with st.spinner("Processing the request and checks..."):
        if project_phase in project_mode.TALKING:
            project_mode.message(st.session_state, prompt, model)
        else:
            work = run_conversation_turn(st.session_state, prompt, model, ports)
            answer = st.session_state["agent_messages"][-1]
            if work.get("summary_draft"):  # a text for the executive summary not saved: its button adds it
                answer["summary_text"] = work["summary_draft"]
            elif gives_assessment(work.get("trace", [])):  # an evaluation or conclusions: the answer as shown
                answer["summary_text"] = answer["content"]
    if project_mode.phase(st.session_state) != project_phase:
        st.rerun()  # the input above was drawn for the earlier phase: on the roles screen it must be off (10 §3)
    data = st.session_state.get("data")
elif decision and model is not None and project_phase not in project_mode.OPEN:
    with st.spinner("Processing your choice and checks..."):
        run_conversation_decision_turn(st.session_state, decision["choice"], decision["token"], model, ports)
    data = st.session_state.get("data")


hint = st.session_state.get("agent_ui_hint")
report_line = st.session_state.pop("agent_report_line", None)  # (place, line) written by the last click on a button


def _add(artifact_ids: list[str], place: str) -> None:
    """The result's button and «Add all», run before the page is drawn (like the chat's buttons), so that the Report
    panel and the buttons show the report after the addition. The same rule as the assistant's (`add_results`)."""
    store = st.session_state["agent_artifacts"]
    entries = [store.get(key) for key in artifact_ids if store.get(key) is not None]
    try:
        outcome = add_results(entries, report_state.get_report_items(),
                              lambda item: report_state.add_analysis_to_report(**item))
    except ActionRefused as exc:
        st.session_state["agent_report_line"] = (place, str(exc))
        return
    line = left_out_line(outcome)
    st.session_state["agent_report_line"] = (place, line) if line else None


def summary_button(message_index: int, text: str) -> None:
    """«Add to executive summary» under the Statistical Assessment's delivery and under a text prepared for the summary
    and not saved: the click adds the text as shown, in plain text, without the model; «In executive summary» (off)
    while the summary holds it, read at every drawing."""
    present = in_summary(text, report_state.get_executive_summary())
    st.button("In executive summary" if present else "Add to executive summary", key=f"exec_summary_{message_index}",
              disabled=present, on_click=lambda: report_state.append_executive_summary(summary_block(text)))


def _weights(columns, prefix):
    values = {}
    cols = st.columns(min(len(columns), 4) or 1)
    for index, column in enumerate(columns):
        with cols[index % len(cols)]:
            values[column] = st.number_input(f"Weight — {column}", min_value=1.0, max_value=10.0, value=None, step=1.0,
                                             key=f"{prefix}_{column}")
    return values


def _save_table(kind, frame, meta, label):
    entry, problems = register_table(st.session_state["agent_tables"], kind, frame, meta, label)
    if entry is None:
        for problem in problems:
            st.error(problem)
    else:
        st.success(f"Table saved: {entry.ref}. The assistant sees only its schema and dimensions.")


def dataset_panel() -> None:
    with st.expander("Dataset", expanded=hint == "dataset_panel"):
        st.caption("Upload a file with the same loaders and the same automatic preparation as the Data Upload page: "
                   "column names are cleaned and types converted (numbers, and dates when one format reads every "
                   "value) unless you untick the boxes, with the same date options. Nothing is used until you press "
                   "“Use as shared dataset”.")
        uploaded = st.file_uploader("Upload a dataset (CSV, XLSX, XLS)", type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
                                    key="assistant_uploader")
        if uploaded is not None:
            options: dict = {}
            if file_kind(uploaded.name) == "csv":
                options = {"sep": st.selectbox("CSV separator", [",", ";", "\t", "|"], key="assistant_sep"),
                           "decimal": st.selectbox("Decimal separator", [".", ","], key="assistant_decimal"),
                           "encoding": st.selectbox("Encoding", ["utf-8", "latin-1", "cp1252"], key="assistant_encoding")}
            else:
                options = {"sheet_name": st.selectbox("Excel sheet", excel_sheets(uploaded), key="assistant_sheet"),
                           "header": st.number_input("Header row (0 = first row)", min_value=0, value=0, step=1,
                                                     key="assistant_header")}
            try:
                frame = read_uploaded_dataset(uploaded, **options)
            except Exception as exc:
                st.error(f"Unable to read the file: {exc}")
                frame = None
            if frame is not None:
                clean = st.checkbox("Clean column names", value=True, key="assistant_clean")
                convert = st.checkbox("Try automatic type conversion", value=True, key="assistant_convert")
                dates = date_options("assistant_") if convert else {}
                if convert:
                    dates["choices"] = column_choices("assistant_", file_identity(uploaded))
                candidate, reports = frame, []
                if clean or convert:
                    candidate, summary, reports = prepare_dataset_with_report(frame, clean_names=clean,
                                                                              convert_types=convert, **dates)
                    st.caption(format_preparation_summary(summary, dates=False))
                st.dataframe(candidate.head(20), use_container_width=True)
                if convert:
                    before = clean_column_names(frame) if clean else frame
                    date_summary(before, candidate, reports)
                    column_choice_controls("assistant_", before, candidate, dates)
                if st.button("Use as shared dataset", key="assistant_use_dataset"):
                    st.session_state["data"] = candidate
                    st.session_state["file_name"] = uploaded.name
                    sync_dataset(st.session_state, candidate, uploaded.name)
                    st.success(f"Shared dataset updated: {len(candidate)} rows × {len(candidate.columns)} columns.")
        prepared = st.session_state.get("agent_prepared")
        if prepared is not None:
            st.markdown("**Prepared copy (from the chat)**")
            st.caption(format_preparation_summary(prepared[1]))
            st.dataframe(prepared[0].head(20), use_container_width=True)
            left, right = st.columns(2)
            if left.button("Apply the prepared copy to the shared dataset", key="assistant_apply_prepared"):
                st.session_state["data"] = prepared[0]
                st.session_state["agent_prepared"] = None
                sync_dataset(st.session_state, prepared[0], st.session_state.get("file_name"))
                st.success("Preparation applied; pending arguments, evidence and previous results have been invalidated.")
            if right.button("Discard the prepared copy", key="assistant_discard_prepared"):
                st.session_state["agent_prepared"] = None
                st.info("Prepared copy discarded: the shared dataset is unchanged.")
        summary_tables_section()


def summary_tables_section() -> None:
    """Tables with one row per period or per unit, computed by the application from the shared dataset, which does not
    change; the analyses of the chat can run on them (also asked directly in the chat)."""
    data, tables = st.session_state.get("data"), st.session_state["agent_tables"]
    name = st.session_state.get("file_name") or "dataset"
    st.markdown("**Summary tables**")
    st.caption("One row per value of one or two columns, or per period of a date column, with statistics computed by "
               "the application from the shared dataset (which does not change). No row is invented and no empty "
               "period is filled. A table goes when the dataset changes. Ask the assistant for an analysis on it, or "
               "ask directly for an analysis per day, week or unit.")
    if data is not None:
        columns = [str(column) for column in data.columns]
        groups = st.multiselect("Group by (one or two columns)", columns, max_selections=summary_table.MAX_BY,
                                key="summary_by")
        by = []
        for column in groups:
            item = {"column": column}
            if pd.api.types.is_datetime64_any_dtype(data[column]):
                period = st.selectbox(f"Period of '{column}'", ["(the values as they are)", *summary_table.PERIOD_PARTS],
                                      key=f"summary_period_{column}")
                if period in summary_table.PERIOD_PARTS:
                    item["period"] = period
            by.append(item)
        values = []
        for index in range(3):
            left, middle, right = st.columns(3)
            statistic = left.selectbox(f"Statistic {index + 1}", ["(none)", *summary_table.STATISTICS],
                                       key=f"summary_stat_{index}")
            if statistic in ("(none)", "rows"):
                values += [{"statistic": "rows"}] if statistic == "rows" else []
                continue
            column = middle.selectbox(f"Column {index + 1}", columns, key=f"summary_col_{index}")
            item = {"statistic": statistic, "column": column}
            if statistic in summary_table.LABELLED:
                found = summary_table.label_levels(data[column], 50)
                label = right.selectbox(f"Value to count {index + 1}", ["(choose)", *found],
                                        key=f"summary_label_{index}")
                if label != "(choose)":
                    item["label"] = label
            values.append(item)
        spec: dict = {"by": by, "values": values}
        if st.checkbox("Two columns per statistic, for two levels of a factor (pairs)", key="summary_wide"):
            left, right = st.columns(2)
            factor = left.selectbox("Column of the levels", columns, key="summary_levels_col")
            chosen = right.multiselect("Two levels", summary_table.label_levels(data[factor], 50), max_selections=2,
                                       key="summary_levels")
            spec["levels"] = {"column": factor, "values": chosen}
        if st.button("Create the summary table", key="summary_create"):
            entry, issues, replaced = summary_table.resolve(spec, data, name, tables)
            if issues:
                st.error(" ".join(issue.message for issue in issues[:3]))
            else:
                st.success(f"Summary table {entry.ref} ready: {len(entry.frame)} rows."
                           + (f" It replaced {replaced}." if replaced else ""))
    for entry in summary_table.summaries(tables):
        st.write(f"`{entry.ref}` — " + summary_table.provenance_sentence(entry).removeprefix("Computed on the summary "
                                                                                             f"table {entry.ref} "))
        st.dataframe(entry.frame.head(20), use_container_width=True)
        left, right = st.columns(2)
        left.download_button(f"Download {entry.ref} (CSV)", data=dataset_csv_bytes(entry.frame),
                             file_name=f"{entry.ref}.csv", mime="text/csv", key=f"summary_dl_{entry.ref}")
        if right.button(f"Remove {entry.ref}", key=f"summary_remove_{entry.ref}"):
            tables.remove(entry.ref)
            st.session_state["agent_artifacts"].retain(st.session_state["agent_dataset_signature"], tables.revisions())
            st.rerun()


def tables_panel() -> None:
    tables = st.session_state["agent_tables"]
    with st.expander("Structured data", expanded=hint == "tables_panel"):
        st.caption("The Cause & Effect matrix and the FMEA table are user forms, separate from the analytical dataset: scores, weights and "
                   "ratings are always entered by you (no default value). The assistant receives only schema and dimensions.")
        ce_tab, fmea_tab, doe_tab = st.tabs(["Cause & Effect", "FMEA", "DOE"])
        with ce_tab:
            ctq_text = st.text_area("CTQ / outputs (one per line)", key="ce_ctq")
            input_text = st.text_area("Process inputs (one per line)", key="ce_inputs")
            if st.button("Create C&E form to fill in", key="ce_create"):
                ctqs = [line.strip() for line in ctq_text.splitlines() if line.strip()]
                inputs = [line.strip() for line in input_text.splitlines() if line.strip()]
                if not ctqs or not inputs or len(set(ctqs)) != len(ctqs):
                    st.error("Specify at least one CTQ and one input; CTQs must be unique.")
                else:
                    form = pd.DataFrame({"input_variable": inputs, **{ctq: pd.array([pd.NA] * len(inputs), dtype="Int64")
                                                                       for ctq in ctqs}})
                    st.session_state["ce_form"] = form
            form = st.session_state.get("ce_form")
            if form is not None:
                st.caption("Fill in the scores with 0, 1, 3 or 9 (no cell may be left empty).")
                edited = st.data_editor(form, use_container_width=True, key="ce_editor", num_rows="fixed",
                                        column_config={column: st.column_config.NumberColumn(column, min_value=0, max_value=9,
                                                                                             step=1)
                                                       for column in form.columns if column != "input_variable"})
                weights = _weights([column for column in form.columns if column != "input_variable"], "ce_w")
                if st.button("Save Cause & Effect table", key="ce_save"):
                    if any(value is None for value in weights.values()):
                        st.error("Enter the weight (1-10) of each CTQ.")
                    else:
                        _save_table("cause_effect", edited, {"ctq_weights": {key: float(value) for key, value in weights.items()}},
                                    "Cause & Effect (form)")
            upload = st.file_uploader("Or import the matrix (CSV/XLSX/XLS) with an input_variable column", key="ce_upload",
                                      type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS])
            if upload is not None:
                try:
                    matrix = read_uploaded_dataset(upload)
                except Exception as exc:
                    st.error(f"Unable to read the file: {exc}")
                else:
                    st.dataframe(matrix.head(20), use_container_width=True)
                    columns = [column for column in matrix.columns if column != "input_variable"]
                    weights = _weights(columns, "ce_up_w")
                    if st.button("Save the imported matrix", key="ce_upload_save"):
                        if any(value is None for value in weights.values()):
                            st.error("Enter the weight (1-10) of each CTQ.")
                        else:
                            _save_table("cause_effect", matrix, {"ctq_weights": {key: float(value) for key, value in weights.items()}},
                                        f"Cause & Effect ({upload.name})")
        with fmea_tab:
            rows = st.number_input("Number of form rows", min_value=1, max_value=50, value=6, step=1, key="fmea_rows")
            if st.button("Create FMEA form to fill in", key="fmea_create"):
                st.session_state["fmea_form"] = blank_fmea_template(int(rows))
            form = st.session_state.get("fmea_form")
            if form is not None:
                st.caption("Severity, occurrence and detection must be entered by you (integers from 1 to 10); the failure mode is required.")
                edited = st.data_editor(
                    form, use_container_width=True, key="fmea_editor", num_rows="fixed",
                    column_config={name: st.column_config.NumberColumn(name, min_value=1, max_value=10, step=1)
                                   for name in ("severity", "occurrence", "detection")} | {"due_date": st.column_config.DateColumn("due_date")})
                if st.button("Save FMEA table", key="fmea_save"):
                    _save_table("fmea", edited, None, "FMEA (form)")
            if st.session_state.get("fmea_template") is not None:
                if st.button("Link the FMEA table of page 12 (as filled in)", key="fmea_link"):
                    _save_table("fmea", st.session_state["fmea_template"], None, "FMEA (page 12)")
            fmea_upload = st.file_uploader("Or import an FMEA table (CSV/XLSX/XLS)", key="fmea_upload",
                                           type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS])
            if fmea_upload is not None:
                try:
                    imported = read_uploaded_dataset(fmea_upload)
                except Exception as exc:
                    st.error(f"Unable to read the file: {exc}")
                else:
                    st.dataframe(imported.head(20), use_container_width=True)
                    if st.button("Save the imported FMEA table", key="fmea_upload_save"):
                        _save_table("fmea", imported, None, f"FMEA ({fmea_upload.name})")
        with doe_tab:
            st.caption("The data of an experiment carried out, kept apart from the analysis dataset, which does not "
                       "change: one column per factor with its two real levels, one column with the response measured "
                       "on each run, one row per run.")
            kept = st.session_state.get(PAGE_DOE_KEY)
            if kept is not None:
                st.caption(f"The DOE page holds the file “{kept.get('name') or 'file'}”.")
            doe_upload = st.file_uploader("Import a DOE table (CSV/XLSX/XLS)", key="doe_table_upload",
                                          type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS])
            if doe_upload is not None:
                try:
                    experiment = read_uploaded_dataset(doe_upload)
                except Exception as exc:
                    st.error(f"Unable to read the file: {exc}")
                else:
                    st.dataframe(experiment.head(20), use_container_width=True)
                    if st.button("Save the DOE table", key="doe_upload_save"):
                        _save_table("doe", experiment, None, f"DOE ({doe_upload.name})")
        st.markdown("**Tables available to the assistant**")
        if not len(tables):
            st.caption("No structured table saved.")
        for payload in tables.metadata_payload():
            entry = tables.get(payload["ref"])
            left, right = st.columns([5, 1])
            left.write(f"`{entry.ref}` — {entry.label}: {payload['kind']}, {payload['rows']} rows")
            if right.button("Remove", key=f"remove_table_{entry.ref}"):
                tables.remove(entry.ref)
                st.session_state["agent_artifacts"].retain(st.session_state["agent_dataset_signature"], tables.revisions())
                st.rerun()


def report_panel() -> None:
    items = report_state.get_report_items()
    with st.expander("Report", expanded=hint == "report_panel"):
        st.caption("The report is the same as on page 14: you can add results with each result's button, with «Add all» "
                   "under an answer or by asking in chat; comments, order and removal are available here via chat or on "
                   "the Report Builder page.")
        if not items:
            st.info("The report is empty.")
        for index, item in enumerate(items, start=1):
            st.write(f"{index}. **{item.get('title', 'Untitled')}** — {item.get('module', '')}"
                     + (f" · comment: {item['user_comment']}" if item.get("user_comment") else ""))
        if items and st.button("Prepare HTML and Excel export", key="assistant_prepare_export"):
            st.session_state["agent_report_exports"] = (*report_exports(report_state), report_signature(report_state))
        exports = st.session_state.get("agent_report_exports")
        if exports and items and exports[2] != report_signature(report_state):
            st.caption("The report changed after the export was prepared: prepare it again to download it.")
        elif exports and items:
            st.download_button("Download HTML report", data=exports[0].encode("utf-8"), file_name="sixsigma_analysis_report.html",
                               mime="text/html", key="assistant_dl_html")
            st.download_button("Download Excel tables", data=exports[1], file_name="sixsigma_analysis_tables.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="assistant_dl_xlsx")
            st.caption("The HTML includes tables (at most 250 rows per table) and charts; the Excel contains the metadata and the "
                       "tables but not the charts. The export must be regenerated after every change to the report.")
        if not items:
            st.session_state["agent_report_exports"] = None


def downloads_panel() -> None:
    plans = design_artifacts(st.session_state["agent_artifacts"])
    with st.expander("Download", expanded=hint == "download_panel"):
        current = st.session_state.get("data")
        if current is None and not plans:
            st.caption("No download available: upload a dataset or generate a DOE plan.")
        if current is not None:
            st.download_button("Download the current dataset (CSV)", data=dataset_csv_bytes(current),
                               file_name="sixsigma_dataset_current.csv", mime="text/csv", key="assistant_dl_dataset")
        for entry in plans:
            plan = entry.native["plan"]
            st.download_button(f"DOE plan {entry.id} (CSV)", data=plan_csv_bytes(plan), file_name=f"doe_plan_{entry.id}.csv",
                               mime="text/csv", key=f"assistant_dl_plan_csv_{entry.id}")
            st.download_button(f"DOE plan {entry.id} (Excel)", data=plan_xlsx_bytes(plan, entry.native["factors"]),
                               file_name=f"doe_plan_{entry.id}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key=f"assistant_dl_plan_xlsx_{entry.id}")
            st.caption("The plan contains experimental settings, not measurements, and does not replace the uploaded dataset.")


def render_results(message_index: int, artifact_ids: list[str], notes: dict[str, list[str]] | None = None) -> None:
    """Each result with its button on the same row, outside the panel: «In report» (off) while the report holds it, read
    from the report at every drawing; «Add all» under an answer with at least two results not in the report."""
    store = st.session_state["agent_artifacts"]
    in_report = {(item.get("metadata") or {}).get("assistant_artifact_id") for item in report_state.get_report_items()}
    for artifact_id in artifact_ids:
        entry = store.get(artifact_id)
        if entry is None:
            st.caption("A result of this answer is no longer available (removed or invalidated).")
            continue
        place = f"{message_index}_{artifact_id}"
        panel, side = st.columns([6, 1])
        side.button("In report" if artifact_id in in_report else "Add to report", key=f"report_{place}",
                    disabled=artifact_id in in_report, on_click=_add, args=([artifact_id], place))
        if report_line and report_line[0] == place:
            side.caption(report_line[1])
        with panel.expander(f"Result: {entry.label}", expanded=False):
            details = panel_details(entry.payload, (notes or {}).get(artifact_id))
            if details:
                st.markdown("\n".join(details))
            for name, frame in tables_for(entry).items():
                st.markdown(f"**{table_title(name)}**")
                st.dataframe(frame.head(200), use_container_width=True)
            for name, figure in figures_for(entry).items():
                st.plotly_chart(figure, use_container_width=True, key=f"figure_{message_index}_{artifact_id}_{name}")
    waiting = [key for key in dict.fromkeys(artifact_ids) if store.get(key) is not None and key not in in_report]
    if len(waiting) >= 2:
        place = f"{message_index}_all"
        st.button("Add all", key=f"report_all_{message_index}", on_click=_add, args=(waiting, place))
        if report_line and report_line[0] == place:
            st.caption(report_line[1])


def roles_screen() -> None:
    """Define: review the draft, any clarifications, and the complete roles together."""
    state = st.session_state
    project = state[project_screen.KEY]
    project_mode.resume_draft(project)
    draft = project.get("draft")
    serial, version = project["serial"], project["draft_revision"]
    widget_version = f"_draft{version}" if version else ""
    st.caption(project_screen.say(state, project_texts.PAGE["define_original"]))
    st.text(project["first"])
    chosen = {}
    if draft is not None:
        chosen["project_question"] = st.text_input(
            project_screen.say(state, project_texts.PAGE["define_question"]), draft["choices"]["project_question"] or "",
            key=f"dmaic_auto_project_question_{serial}{widget_version}")
    choices_panel, questions_panel = st.columns([3, 2])
    form = project_screen.form(state)
    supplied = dict(zip((name for name, _ in form),
                        [*project.get("answers", [""] * (len(form) - 1)), project.get("note", "")], strict=True))
    located = project_screen.form_locations(state) if draft is not None else {}
    values = {}

    def questions(panel, location):
        for name, label in form:
            if name not in values and located.get(name) == location:
                values[name] = panel.text_area(label, value=supplied[name], key=f"dmaic_auto_{name}_{serial}")

    questions(questions_panel, None)
    measure_epoch = (draft or {}).get("measure_epoch", 0)
    associated = {"write_spec_lower": "specs", "write_reference": "reference", "comparison.none": "comparison",
                  "comparison_col": "comparison", "write_target": "target", "worse_group": "comparison"}
    for entry in project_screen.box(state, anchors=True) if draft is not None else ():
        if entry[0] == "line":
            choices_panel.markdown(entry[1])
            if len(entry) > 2:
                questions(choices_panel, associated.get(entry[2], entry[2]))
            continue
        name = entry[1]
        revision = f"_{measure_epoch}" if measure_epoch and name in project_screen.MEASURE_FIELDS else ""
        key = f"dmaic_auto_{name}_{serial}{revision}{widget_version}"
        if entry[0] == "text":  # an item the interview left empty, written by the person (06 §3)
            _, _, label, current, placeholder = entry
            chosen[name] = choices_panel.text_input(label, value=current, placeholder=placeholder, key=key)
        else:
            _, _, label, options, names, current = entry
            if name in ("event", "worse_group", "other_group", "desired"):  # options follow the measure
                key += f"_{options[1:]}"
            if name == "period":  # Python emptied it (another order or measure): the menu is drawn again
                key += f"_p{draft.get('period_epoch', 0)}"
            chosen[name] = choices_panel.selectbox(label, options, index=options.index(current) if current in options else 0,
                                                   format_func=names.get, key=key)
        questions(choices_panel, associated.get(name, name))
    for location in dict.fromkeys(located.values()):
        if location != "role_table":
            questions(choices_panel, location)
    questions(st, "role_table")
    keys = [f"dmaic_auto_{name}_{serial}" for name, _ in form]
    answers = [values[name] for name, _ in form]
    project["clarifications"] = project_mode.new_clarifications(project, answers[:-1], answers[-1])

    def update_button(drawn, pending):
        questions_panel.button(project_screen.say(state, project_texts.PAGE["define_update"]),
                               key=f"dmaic_auto_submit_{drawn}", on_click=_submit_answers,
                               args=(drawn, keys), disabled=not pending or model is None)

    if draft is None:  # an interview left open before the unified panel was installed
        st.dataframe(pd.DataFrame(project_screen.table(state)).rename(
            columns=project_screen.labels(state, project_texts.HEADER)), hide_index=True, use_container_width=True)
        for note in project["notes"]:
            st.warning(note)
        update_button(project_mode.token(state), True)
        return
    if project_screen.choose(state, chosen):
        st.rerun()  # another measure: the box is drawn again for it
    labels = project_screen.labels(state, project_texts.HEADER)
    config = {name: st.column_config.Column(label) for name, label in labels.items()}
    config["role"] = st.column_config.SelectboxColumn(
        labels["role"], options=list(project_screen.labels(state, project_texts.ROLE_LABEL).values()), required=True)
    config["reading"] = st.column_config.SelectboxColumn(
        labels["reading"], options=[project_screen.NO_READING,
                                    *project_screen.labels(state, project_texts.READING_LABEL).values()])
    config["modifiable"] = st.column_config.CheckboxColumn(labels["modifiable"])
    edited = st.data_editor(pd.DataFrame(project_screen.table(state)), num_rows="fixed", hide_index=True,
                            use_container_width=True, column_config=config,
                            disabled=["column", "type", "distinct", "missing", "reason"],
                            key=f"dmaic_auto_roles_{serial}_{project['editor']}{widget_version}")
    if project_screen.edit(state, edited.to_dict("records")):
        st.rerun()  # a value Python put back: the table is drawn again from the draft
    for note in project.get("notes", []):
        st.warning(note)
    counter, off = project_screen.check(state)
    st.caption(counter)
    for line in off:
        st.warning(line)
    drawn = project_mode.token(state)
    pending = project_mode.pending_clarifications(project)
    update_button(drawn, pending)
    if pending:
        st.caption(project_screen.say(state, project_texts.PAGE["define_update_pending"]))
    # The key carries the state it was drawn in: a click drawn on another state finds no button and does nothing.
    if st.button(project_screen.say(state, project_texts.PAGE["define_confirm"]),
                 key=f"dmaic_auto_confirm_{drawn}", type="primary", disabled=bool(off) or pending):
        project_mode.confirm(state, drawn, model, ports)
        st.rerun()


@st.fragment
def chain_stop_button(drawn: str) -> None:
    # A widget in a fragment queues the click until the running full-page exchange has finished.
    st.button("Stop", key="dmaic_auto_stop", on_click=_project_button, args=(project_mode.stop, drawn))


def project_panel() -> None:
    """Under the chat, the Statistical Assessment's controls for its phase (10 §3)."""
    state = st.session_state
    phase, drawn = project_mode.phase(state), project_mode.token(state)
    if phase in ("none", "closed"):
        label, key = ("Start Statistical Assessment", "dmaic_auto_start") if phase == "none" else ("Reset assessment",
                                                                                         "dmaic_auto_reset")
        st.button(label, key=key, on_click=_project_button, args=(project_mode.start, drawn),
                  disabled=model is None or state.get("data") is None)
        return
    project = state[project_screen.KEY]
    if phase == "interview":
        st.info("Describe in the chat what you want to improve or understand: the Statistical Assessment starts from your "
                "first message.")
    elif phase in ("questions", "roles"):
        roles_screen()
        drawn = project_mode.token(state)
    elif project_mode.progress(state):
        st.caption(project_mode.progress(state))
    if phase == "work" and "chain" in project:
        if not project["stop"]:
            chain_stop_button(drawn)
    elif phase != "work" or (not project["stop"] and project["project"].queue):
        st.button("Stop", key="dmaic_auto_stop", on_click=_project_button, args=(project_mode.stop, drawn))


dataset_panel()
tables_panel()
report_panel()
downloads_panel()

# The Statistical Assessment's internal dialogue (its questions to the chat and the answers) is drawn only when
# ASSESSMENT_SHOW_INTERNAL_DIALOGUE is true; the delivery holds every result with its notes. The index stays that of
# the whole list, so that the keys of the buttons do not change with the variable.
dialogue_shown = assessment_dialogue_shown()
for message_index, message in enumerate(st.session_state["agent_messages"]):
    if message.get("internal") and not dialogue_shown:
        continue
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("summary_text"):
            summary_button(message_index, message["summary_text"])
        if message.get("artifact_ids"):
            render_results(message_index, message["artifact_ids"], message.get("artifact_notes"))

# The closed choice the session is waiting for (confirm, run a proposal, direction, column): buttons, never parsed text.
conversation_buttons = project_mode.phase(st.session_state) not in project_mode.OPEN
choices, choice_token = pending_choices(st.session_state, ports) if conversation_buttons else ([], None)
if choices and model is not None:
    # More than three choices (the results of «which result?») are stacked, so that their labels stay readable.
    places = st.columns(len(choices)) if len(choices) <= 3 else [st.container() for _ in choices]
    for column, (choice, label) in zip(places, choices):
        column.button(label, key=f"decision_{choice}_{choice_token[:16]}", on_click=_choose, args=(choice, choice_token),
                      type="primary" if choice != "cancel" else "secondary")

project_panel()

if beta_test_conversation_enabled():
    with st.expander("Analysis plan", expanded=False):
        plan_summary = st.session_state["agent_plan"]
        if plan_summary:
            headline, step_rows = plan_view(plan_summary)
            st.caption(headline)
            st.table(step_rows)
            st.caption(f"Validated evidence kept in session: {len(st.session_state['agent_evidence'])} · "
                       f"Local results: {len(st.session_state['agent_artifacts'])}")
        else:
            st.caption("No plan for the last request.")

    with st.expander("Current investigation", expanded=False):
        conversation = st.session_state.get("agent_conversation")
        lines = investigation_lines(conversation.investigation if conversation is not None else None)
        if lines:
            st.markdown("\n".join(line if line.startswith("  - ") else f"- {line}" for line in lines))
        else:
            st.caption("No investigation information: the problem, hypotheses and checks performed appear here as "
                       "they arise in the conversation.")

    with st.expander("Current context", expanded=False):
        conversation = st.session_state.get("agent_conversation")
        if conversation is not None:
            st.caption(f"Recent messages available: {len(conversation.messages)} · "
                       f"Current evidence: {len(conversation.evidence_keys)} · "
                       f"Steps proposed or pending: {len(conversation.pending)}"
                       + (" · Report or dataset operation awaiting confirmation" if conversation.pending_action else ""))
        else:
            st.caption("No request pending.")

    with st.expander("Last request diagnostics", expanded=False):
        diagnostic = st.session_state.get("agent_diagnostic")
        if diagnostic:
            st.caption("Only stage, category and codes of the last request: no text, value or data from the provider.")
            st.json({"stage": diagnostic["stage"], "category": diagnostic["category"], "error type": diagnostic["error_type"],
                     "codes": diagnostic["codes"]})
        else:
            st.caption("No error recorded for the last request.")

if st.session_state["agent_messages"] and st.button("Clear conversation"):
    clear_conversation(st.session_state)
    st.session_state.pop(project_screen.KEY, None)  # an open DMAIC project closes with the conversation
    st.rerun()

# Run the next exchange only after the page has drawn Stop.
if project_mode.phase(st.session_state) == "work":
    with st.spinner("The Statistical Assessment is running..."):
        project_mode.step(st.session_state, model, ports)
    st.rerun()
