import io

import pandas as pd
import streamlit as st

from src.doe.analysis import (
    calculate_main_effects,
    calculate_two_factor_interactions,
    combined_effects_table,
    DOEAnalysisError,
    fit_doe_linear_model,
    infer_two_level_factors,
    interpret_doe_effects,
    optimize_doe_response,
)
from src.doe.design import build_factor_table, generate_full_factorial_2level, summarize_doe_plan
from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.visualization.doe_plots import (
    plot_doe_observed_vs_predicted,
    plot_doe_residuals,
    plot_doe_run_order,
    plot_effects_pareto,
    plot_interaction_effect,
    plot_main_effects,
    plot_optimization_candidates,
)

st.set_page_config(page_title="DOE", page_icon="🧪", layout="wide")
initialize_report_state()

st.title("13 — DOE")
st.markdown(
    """
    DOE module for 2-level full factorial plans: plan generation, effect analysis,
    interactions, OLS model and simple response optimization.
    """
)

tab_design, tab_analysis = st.tabs(["Design generator", "DOE analysis"])

with tab_design:
    st.subheader("DOE Design Generator")
    with st.sidebar:
        st.header("DOE plan options")
        n_factors = st.number_input("Number of factors", min_value=2, max_value=8, value=3, step=1)
        replicates = st.number_input("Replicates", min_value=1, max_value=10, value=2, step=1)
        randomize = st.checkbox("Randomize run order", value=True)
        seed = st.number_input("Randomization seed", min_value=0, max_value=999999, value=42, step=1)

    st.markdown("Define the factors and their low/high levels.")
    factor_table = build_factor_table(int(n_factors))
    edited_factors = st.data_editor(factor_table, use_container_width=True, num_rows="fixed", key="factor_editor")

    try:
        factors = edited_factors.to_dict(orient="records")
        plan = generate_full_factorial_2level(factors, int(replicates), randomize, int(seed))
        summary = summarize_doe_plan(plan)
        fig = plot_doe_run_order(plan)

        st.subheader("Plan summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Factors", summary["n_factors"])
        c2.metric("Total runs", summary["n_runs"])
        c3.metric("Combinations", summary["n_unique_treatment_combinations"])
        c4.metric("Replicates", summary["n_replicates"])

        st.subheader("DOE plan")
        st.dataframe(plan, use_container_width=True)
        st.plotly_chart(fig, use_container_width=True)

        csv = plan.to_csv(index=False).encode("utf-8")
        st.download_button("Download plan CSV", data=csv, file_name="doe_full_factorial_plan.csv", mime="text/csv")

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
            plan.to_excel(writer, sheet_name="DOE Plan", index=False)
            edited_factors.to_excel(writer, sheet_name="Factors", index=False)
        st.download_button(
            "Download plan Excel",
            data=buffer.getvalue(),
            file_name="doe_full_factorial_plan.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        if st.button("Add DOE plan to report"):
            add_analysis_to_report(
                title="DOE full factorial design",
                module="DOE",
                description="Generation of a 2-level full factorial plan.",
                interpretation=(
                    f"Plan generated with {summary['n_factors']} factors, {summary['n_unique_treatment_combinations']} "
                    f"experimental combinations and {summary['n_runs']} total runs."
                ),
                tables={"doe_plan": plan, "factors": edited_factors},
                figures={"run_order": fig},
                metadata={**summary, **page_provenance(st.session_state)},
            )
            st.success("DOE plan added to the report.")
    except Exception as exc:
        st.error(str(exc))

with tab_analysis:
    st.subheader("DOE Analysis")
    st.markdown(
        """
        Use a DOE dataset already loaded from the **Data Upload** page or upload a CSV/Excel file here.
        Factors must have exactly two levels. If they are coded `-1/+1`, the coding is kept.
        """
    )
    st.caption("A file uploaded here is kept in the session, apart from the analysis dataset, until you remove it. A "
               "DOE file loaded from the Data Upload page replaces the analysis dataset instead.")

    source = st.radio("DOE data source", ["Dataset loaded in session", "Upload DOE file"], horizontal=True)
    doe_df = None

    if source == "Dataset loaded in session":
        if "data" in st.session_state:
            doe_df = st.session_state["data"].copy()
        else:
            st.info("No dataset in session. Upload a DOE file or use the Data Upload page.")
    else:
        uploaded = st.file_uploader("Upload DOE file", type=["csv", "xlsx", "xls"], key="doe_upload")
        if uploaded is not None:
            if uploaded.name.lower().endswith(".csv"):
                sep = st.selectbox("CSV separator", [",", ";", "\t", "|"], index=0, key="doe_sep")
                decimal = st.selectbox("Decimal separator", [".", ","], index=0, key="doe_decimal")
                doe_df = pd.read_csv(uploaded, sep=sep, decimal=decimal)
            else:
                xls = pd.ExcelFile(uploaded)
                sheet = st.selectbox("Excel sheet", xls.sheet_names, key="doe_sheet")
                doe_df = pd.read_excel(uploaded, sheet_name=sheet)
            st.session_state["doe_page_file"] = {"frame": doe_df, "name": uploaded.name}
        elif st.session_state.get("doe_page_file") is not None:
            kept = st.session_state["doe_page_file"]
            doe_df = kept["frame"]
            st.caption(f"File kept from your last upload: {kept.get('name') or 'file'}.")
            if st.button("Remove the kept DOE file", key="doe_page_remove"):
                st.session_state["doe_page_file"] = None
                st.rerun()

    if doe_df is not None:
        st.markdown("### DOE data preview")
        st.dataframe(doe_df.head(50), use_container_width=True)

        numeric_cols = [c for c in doe_df.columns if pd.api.types.is_numeric_dtype(doe_df[c])]
        response_col = st.selectbox("Response variable Y", options=numeric_cols if numeric_cols else list(doe_df.columns))
        candidate_factors = infer_two_level_factors(doe_df, response_col=response_col)

        if not candidate_factors:
            st.warning("I did not find columns with exactly two levels. Select factors manually or check the dataset.")
            candidate_factors = [c for c in doe_df.columns if c != response_col]

        factor_cols = st.multiselect(
            "Two-level DOE factors",
            options=[c for c in doe_df.columns if c != response_col],
            default=candidate_factors[: min(5, len(candidate_factors))],
        )
        include_interactions = st.checkbox("Include two-factor interactions in the OLS model", value=True)

        if st.button("Run DOE analysis", type="primary"):
            try:
                main_effects = calculate_main_effects(doe_df, response_col, factor_cols)
                interactions = calculate_two_factor_interactions(doe_df, response_col, factor_cols)
                combined = combined_effects_table(main_effects, interactions)
                model_result = fit_doe_linear_model(doe_df, response_col, factor_cols, include_interactions)
                mappings = model_result["mappings"]
                predictions = model_result["predictions"]
                diagnostics = model_result["diagnostics"]

                st.session_state["last_doe_analysis"] = {
                    "main_effects": main_effects,
                    "interactions": interactions,
                    "combined": combined,
                    "coefficients": model_result["coefficients"],
                    "diagnostics": diagnostics,
                    "predictions": predictions,
                    "mappings": mappings,
                    "response_col": response_col,
                    "factor_cols": factor_cols,
                    "include_interactions": include_interactions,
                }
            except Exception as exc:
                st.error(str(exc))

        analysis = st.session_state.get("last_doe_analysis")
        if analysis is not None:
            main_effects = analysis["main_effects"]
            interactions = analysis["interactions"]
            combined = analysis["combined"]
            coefficients = analysis["coefficients"]
            diagnostics = analysis["diagnostics"]
            predictions = analysis["predictions"]
            mappings = analysis["mappings"]
            response_col = analysis["response_col"]
            factor_cols = analysis["factor_cols"]
            include_interactions = analysis["include_interactions"]

            st.markdown("### DOE model summary")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Observations", diagnostics["n_observations"])
            c2.metric("Residual df", diagnostics["residual_df"])
            c3.metric("R²", f"{diagnostics['r_squared']:.3f}" if pd.notna(diagnostics["r_squared"]) else "n/a")
            c4.metric("RMSE", f"{diagnostics['rmse']:.3f}" if pd.notna(diagnostics["rmse"]) else "n/a")

            if diagnostics["saturated_or_no_error_df"]:
                st.warning(
                    "The model is saturated or does not have sufficient residual degrees of freedom. "
                    "The effects are useful as screening, but p-values and statistical inference are not reliable."
                )

            interpretation = interpret_doe_effects(main_effects, interactions)
            st.info(interpretation)

            st.markdown("### Main effects")
            st.dataframe(main_effects, use_container_width=True)
            fig_main = plot_main_effects(doe_df, response_col, factor_cols, mappings)
            st.plotly_chart(fig_main, use_container_width=True)

            st.markdown("### Two-factor interactions")
            st.dataframe(interactions, use_container_width=True)
            if len(factor_cols) >= 2:
                ia, ib = st.selectbox(
                    "Select the interaction to display",
                    options=[(row["factor_a"], row["factor_b"]) for _, row in interactions.iterrows()],
                    format_func=lambda pair: f"{pair[0]} × {pair[1]}",
                )
                fig_inter = plot_interaction_effect(doe_df, response_col, ia, ib, mappings)
                st.plotly_chart(fig_inter, use_container_width=True)
            else:
                fig_inter = None

            st.markdown("### Effects Pareto")
            st.dataframe(combined, use_container_width=True)
            fig_pareto = plot_effects_pareto(combined)
            st.plotly_chart(fig_pareto, use_container_width=True)

            st.markdown("### DOE OLS model")
            st.dataframe(coefficients, use_container_width=True)
            fig_resid = plot_doe_residuals(predictions)
            fig_pred = plot_doe_observed_vs_predicted(predictions)
            st.plotly_chart(fig_resid, use_container_width=True)
            st.plotly_chart(fig_pred, use_container_width=True)

            st.markdown("### Simple optimization")
            objective_label = st.selectbox("Objective", ["Maximize", "Minimize", "Target"])
            target = None
            if objective_label == "Target":
                target = st.number_input("Response target", value=float(pd.to_numeric(doe_df[response_col], errors="coerce").mean()))
            objective = {"Maximize": "maximize", "Minimize": "minimize", "Target": "target"}[objective_label]

            try:
                opt = optimize_doe_response(doe_df, response_col, factor_cols, objective, target, include_interactions)
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### Best observed combinations")
                    st.dataframe(opt["best_observed"].head(10), use_container_width=True)
                with col2:
                    st.markdown("#### Best predicted combinations")
                    st.dataframe(opt["best_predicted"].head(10), use_container_width=True)
                fig_opt = plot_optimization_candidates(opt["best_predicted"])
                st.plotly_chart(fig_opt, use_container_width=True)
            except Exception as exc:
                opt = None
                fig_opt = None
                st.warning(f"Optimization not available: {exc}")

            if st.button("Add DOE analysis to report"):
                figures = {
                    "main_effects": fig_main,
                    "pareto_effects": fig_pareto,
                    "residuals": fig_resid,
                    "observed_vs_predicted": fig_pred,
                }
                if fig_inter is not None:
                    figures["interaction"] = fig_inter
                if fig_opt is not None:
                    figures["optimization"] = fig_opt
                tables = {
                    "main_effects": main_effects,
                    "interactions": interactions,
                    "combined_effects": combined,
                    "model_coefficients": coefficients,
                    "predictions": predictions,
                }
                if opt is not None:
                    tables["best_observed"] = opt["best_observed"]
                    tables["best_predicted"] = opt["best_predicted"]
                add_analysis_to_report(
                    title="DOE analysis",
                    module="DOE",
                    description="Analysis of main effects, interactions, OLS model and simple optimization.",
                    interpretation=interpretation,
                    tables=tables,
                    figures=figures,
                    metadata={**diagnostics, **page_provenance(st.session_state)},
                )
                st.success("DOE analysis added to the report.")
