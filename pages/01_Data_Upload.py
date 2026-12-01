import streamlit as st

from src.data.loading import (
    clean_column_names,
    convert_object_columns_with_report,
    get_excel_sheet_names,
    load_csv_file,
    load_excel_file,
)
from src.data.profiling import generate_data_quality_messages, infer_column_types
from src.reporting.report_state import initialize_report_state
from src.utils.date_widgets import column_choice_controls, column_choices, date_options, date_summary, file_identity


st.set_page_config(page_title="Data Upload", page_icon="📁", layout="wide")
initialize_report_state()

st.title("01 — Data Upload & Preparation")
st.markdown("Upload a CSV or Excel dataset and make it available for later analyses.")

uploaded_file = st.file_uploader("Upload file", type=["csv", "xlsx", "xls"])

if uploaded_file is not None:
    file_name = uploaded_file.name.lower()

    with st.sidebar:
        st.header("Upload options")

        clean_names = st.checkbox("Clean column names", value=True)
        auto_convert = st.checkbox("Try automatic type conversion", value=True)

        if file_name.endswith(".csv"):
            sep = st.selectbox("CSV separator", options=[",", ";", "\t", "|"], index=0)
            decimal = st.selectbox("Decimal separator", options=[".", ","], index=0)
            encoding = st.selectbox("Encoding", options=["utf-8", "latin-1", "cp1252"], index=0)
            df = load_csv_file(uploaded_file, sep=sep, decimal=decimal, encoding=encoding)

        else:
            sheet_names = get_excel_sheet_names(uploaded_file)
            sheet_name = st.selectbox("Excel sheet", options=sheet_names)
            header_row = st.number_input("Header row, 0 = first row", min_value=0, value=0, step=1)
            df = load_excel_file(uploaded_file, sheet_name=sheet_name, header=int(header_row))

        options = date_options() if auto_convert else None

    if clean_names:
        df = clean_column_names(df)

    original = df
    reports = []
    if auto_convert:
        choices = column_choices(None, file_identity(uploaded_file))
        df, reports = convert_object_columns_with_report(df, **options, choices=choices)

    st.session_state["data"] = df
    st.session_state["file_name"] = uploaded_file.name

    st.success(f"Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]:,} columns")

    st.subheader("Data preview")
    st.dataframe(df.head(50), use_container_width=True)

    if auto_convert:
        date_summary(original, df, reports)
        column_choice_controls(None, original, df, options)

    st.subheader("Identified column types")
    type_summary = infer_column_types(df)
    st.dataframe(type_summary, use_container_width=True)

    st.subheader("Data quality messages")
    for msg in generate_data_quality_messages(df):
        st.info(msg)

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download current dataset as CSV",
        data=csv_data,
        file_name="sixsigma_dataset_cleaned.csv",
        mime="text/csv",
    )

else:
    st.info("Upload a CSV or Excel file to get started.")

    st.markdown(
        """
        ### Tip

        The project's `examples/` folder contains a synthetic example dataset.
        """
    )
