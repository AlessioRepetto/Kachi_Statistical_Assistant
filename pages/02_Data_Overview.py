import streamlit as st

from src.data.profiling import (
    detect_duplicate_rows,
    detect_iqr_outliers,
    generate_data_quality_messages,
    infer_column_types,
    summarize_missing_values,
)
from src.eda.descriptive import categorical_summary, grouped_numeric_summary, numeric_summary
from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state

st.set_page_config(page_title="Data Overview", page_icon="🔎", layout="wide")
initialize_report_state()

st.title("02 — Data Overview")
st.markdown("Statistical and qualitative overview of the loaded dataset.")

if "data" not in st.session_state:
    st.warning("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]

st.subheader("Dataset")
col1, col2, col3 = st.columns(3)
col1.metric("Rows", f"{df.shape[0]:,}")
col2.metric("Columns", f"{df.shape[1]:,}")
col3.metric("File", st.session_state.get("file_name", "N/A"))

st.subheader("Data quality")
for msg in generate_data_quality_messages(df):
    st.info(msg)

with st.expander("Column types", expanded=True):
    type_summary = infer_column_types(df)
    st.dataframe(type_summary, use_container_width=True)

with st.expander("Missing values", expanded=True):
    missing = summarize_missing_values(df)
    st.dataframe(missing, use_container_width=True)

with st.expander("Duplicates", expanded=True):
    duplicates = detect_duplicate_rows(df)
    st.write(duplicates)

with st.expander("Numeric variable statistics", expanded=True):
    num_summary = numeric_summary(df)
    if num_summary.empty:
        st.info("No numeric column identified.")
    else:
        st.dataframe(num_summary, use_container_width=True)

with st.expander("Categorical variable statistics", expanded=True):
    cat_summary = categorical_summary(df)
    if cat_summary.empty:
        st.info("No categorical column identified.")
    else:
        st.dataframe(cat_summary, use_container_width=True)

with st.expander("Potential outliers — IQR rule", expanded=True):
    outliers = detect_iqr_outliers(df)
    if outliers.empty:
        st.info("No numeric column available for the outlier check.")
    else:
        st.dataframe(outliers, use_container_width=True)

st.subheader("Statistics by group")
numeric_cols = df.select_dtypes(include="number").columns.tolist()
category_cols = df.select_dtypes(exclude="number").columns.tolist()

if numeric_cols and category_cols:
    c1, c2 = st.columns(2)
    selected_numeric = c1.selectbox("Numeric variable", numeric_cols)
    selected_group = c2.selectbox("Group variable", category_cols)

    grouped_summary = grouped_numeric_summary(df, selected_numeric, selected_group)
    st.dataframe(grouped_summary, use_container_width=True)
else:
    st.info("At least one numeric column and one categorical column are required for the group summary.")

if st.button("Add overview to report"):
    add_analysis_to_report(
        title="Data Overview",
        module="Data Overview",
        description="Initial dataset profiling, descriptive statistics and data quality checks.",
        interpretation="The overview makes it possible to identify initial data quality problems, missing values, duplicates, outliers and the structure of the variables.",
        tables={
            "column_types": type_summary,
            "missing_values": missing,
            "numeric_summary": num_summary,
            "categorical_summary": cat_summary,
            "iqr_outliers": outliers,
        },
        metadata={"rows": df.shape[0], "columns": df.shape[1], **page_provenance(st.session_state)},
    )
    st.success("Overview added to the report.")
