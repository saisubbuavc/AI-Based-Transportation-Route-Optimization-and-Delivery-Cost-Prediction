
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from src.pipeline import (
    compare_routes,
    build_training_data,
    train_ann
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Transportation Route Optimizer",
    page_icon="🚚",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #2563eb;
}

.subtitle {
    color: gray;
    font-size: 15px;
}

div[data-testid="stMetric"] {
    background-color: rgba(128,128,128,0.08);
    padding: 15px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<p class="main-title">🚚 AI-Based Transportation '
    'Route Optimization</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">ANN Travel-Time Prediction | '
    'OR-Tools Route Optimization | Delivery Cost Analysis</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Project Controls")

    day = st.selectbox(
        "Select Delivery Day",
        list(range(1, 10)),
        index=0
    )

    st.divider()

    st.subheader("ANN Model")

    train_button = st.button(
        "Train / Retrain ANN",
        use_container_width=True
    )

    st.divider()

    optimize_button = st.button(
        "Optimize Delivery Route",
        type="primary",
        use_container_width=True
    )

    st.divider()

    st.caption("Single-vehicle optimization model")


# --------------------------------------------------
# ANN TRAINING
# --------------------------------------------------

if train_button:

    try:

        with st.spinner(
            "Preparing training data and training ANN..."
        ):

            training_data = build_training_data()

            model, scaler, metrics, history = train_ann(
                training_data,
                epochs=100
            )

            st.session_state["ann_metrics"] = metrics

        st.success("ANN training completed successfully!")

    except Exception as e:

        st.error(f"ANN training failed: {e}")


# --------------------------------------------------
# ANN PERFORMANCE
# --------------------------------------------------

if "ann_metrics" in st.session_state:

    st.subheader("🧠 ANN Model Performance")

    metrics = st.session_state["ann_metrics"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean Absolute Error",
        f'{metrics["MAE_min"]:.2f} min'
    )

    col2.metric(
        "Root Mean Squared Error",
        f'{metrics["RMSE_min"]:.2f} min'
    )

    col3.metric(
        "R² Score",
        f'{metrics["R2"]:.3f}'
    )

    st.divider()


# --------------------------------------------------
# ROUTE OPTIMIZATION
# --------------------------------------------------

if optimize_button:

    try:

        with st.spinner(
            f"Optimizing delivery route for Day {day}..."
        ):

            result = compare_routes(day)

            st.session_state["route_result"] = result
            st.session_state["result_day"] = day

        st.success(
            f"Day {day} route optimization completed!"
        )

    except Exception as e:

        st.error(f"Route optimization failed: {e}")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if (
    "route_result" in st.session_state
    and st.session_state.get("result_day") == day
):

    result = st.session_state["route_result"]

    before = result["baseline"]
    after = result["optimized"]

    st.subheader(
        f"📊 Delivery Analysis — Day {day}"
    )


    # --------------------------------------------------
    # KPI CALCULATIONS
    # --------------------------------------------------

    cost_saving = (
        before["estimated_cost"]
        - after["estimated_cost"]
    )

    distance_saving = (
        before["distance_km"]
        - after["distance_km"]
    )

    time_saving = (
        before["total_time_min"]
        - after["total_time_min"]
    )


    # --------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Optimized Distance",
        f'{after["distance_km"]:.2f} km',
        f'{distance_saving:.2f} km saved'
    )

    col2.metric(
        "Optimized Duration",
        f'{after["total_time_min"]:.2f} min',
        f'{time_saving:.2f} min saved'
    )

    col3.metric(
        "Optimized Cost",
        f'{after["estimated_cost"]:,.2f}',
        f'{cost_saving:,.2f} saved'
    )

    col4.metric(
        "Cost Reduction",
        (
            f'{cost_saving / before["estimated_cost"] * 100:.2f}%'
            if before["estimated_cost"] > 0
            else "N/A"
        )
    )


    st.divider()


    # --------------------------------------------------
    # PREPARE DATAFRAMES
    # --------------------------------------------------

    comparison = pd.DataFrame([
        {
            "Metric": "Distance (km)",
            "Baseline": before["distance_km"],
            "Optimized": after["distance_km"]
        },
        {
            "Metric": "Travel Time (min)",
            "Baseline": before["travel_time_min"],
            "Optimized": after["travel_time_min"]
        },
        {
            "Metric": "Service Time (min)",
            "Baseline": before["service_time_min"],
            "Optimized": after["service_time_min"]
        },
        {
            "Metric": "Total Time (min)",
            "Baseline": before["total_time_min"],
            "Optimized": after["total_time_min"]
        },
        {
            "Metric": "Estimated Cost",
            "Baseline": before["estimated_cost"],
            "Optimized": after["estimated_cost"]
        }
    ])

    route_df = pd.DataFrame({
        "Stop Number": range(
            1,
            len(result["optimized_route"]) - 1
        ),
        "Delivery Node": result["optimized_route"][1:-1]
    })

    schedule_df = pd.DataFrame(result["schedule"])


    # --------------------------------------------------
    # TABS
    # --------------------------------------------------

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Performance Analysis",
        "🚚 Route Details",
        "💰 Cost Analysis",
        "📅 Delivery Schedule",
        "📥 Download Reports"
    ])


    # --------------------------------------------------
    # TAB 1: PERFORMANCE ANALYSIS
    # --------------------------------------------------

    with tab1:

        st.subheader("Baseline vs Optimized Performance")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )


        st.subheader("Distance Comparison")

        fig1 = go.Figure()

        fig1.add_trace(go.Bar(
            x=["Baseline", "Optimized"],
            y=[
                before["distance_km"],
                after["distance_km"]
            ],
            name="Distance"
        ))

        fig1.update_layout(
            title="Total Delivery Distance",
            yaxis_title="Distance (km)",
            height=350
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )


        st.subheader("Travel Time Comparison")

        fig2 = go.Figure()

        fig2.add_trace(go.Bar(
            x=["Baseline", "Optimized"],
            y=[
                before["travel_time_min"],
                after["travel_time_min"]
            ],
            name="Travel Time"
        ))

        fig2.update_layout(
            title="Predicted Travel Time",
            yaxis_title="Minutes",
            height=350
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )


    # --------------------------------------------------
    # TAB 2: ROUTE DETAILS
    # --------------------------------------------------

    with tab2:

        st.subheader("Delivery Route Sequences")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Baseline Route")

            st.code(
                " → ".join(
                    map(str, result["baseline_route"])
                )
            )

        with col2:

            st.markdown("### Optimized Route")

            st.code(
                " → ".join(
                    map(str, result["optimized_route"])
                )
            )


        st.subheader("Optimized Delivery Sequence")

        st.dataframe(
            route_df,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Node 0 represents the depot. Other node numbers "
            "represent anonymized delivery locations."
        )


    # --------------------------------------------------
    # TAB 3: COST ANALYSIS
    # --------------------------------------------------

    with tab3:

        st.subheader("Delivery Cost Comparison")

        cost_df = pd.DataFrame({
            "Route": ["Baseline", "Optimized"],
            "Estimated Cost": [
                before["estimated_cost"],
                after["estimated_cost"]
            ]
        })

        fig3 = go.Figure()

        fig3.add_trace(go.Bar(
            x=cost_df["Route"],
            y=cost_df["Estimated Cost"],
            name="Estimated Cost"
        ))

        fig3.update_layout(
            title="Estimated Delivery Cost",
            yaxis_title="Cost Units",
            height=400
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )


        st.metric(
            "Estimated Cost Savings",
            f'{cost_saving:,.2f}'
        )


        if before["estimated_cost"] > 0:

            saving_percentage = (
                cost_saving
                / before["estimated_cost"]
            ) * 100

            st.write(
                f"Estimated cost reduction: "
                f"{saving_percentage:.2f}%"
            )


    # --------------------------------------------------
    # TAB 4: DELIVERY SCHEDULE
    # --------------------------------------------------

    with tab4:

        st.subheader(
            f"📅 Delivery Schedule — Day {day}"
        )

        if schedule_df.empty:

            st.warning("No delivery schedule is available.")

        else:

            # Delivery performance metrics

            total_deliveries = result.get(
                "total_deliveries",
                len(schedule_df)
            )

            on_time_deliveries = result.get(
                "on_time_deliveries",
                None
            )

            late_deliveries = result.get(
                "late_deliveries",
                None
            )

            on_time_percentage = result.get(
                "on_time_percentage",
                None
            )

            if on_time_deliveries is None:
                st.info(
                    "On-time delivery summary is not available "
                    "in the pipeline result."
                )

            else:

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Deliveries",
                    total_deliveries
                )

                col2.metric(
                    "On-Time Deliveries",
                    on_time_deliveries
                )

                col3.metric(
                    "Late Deliveries",
                    late_deliveries
                )

                col4.metric(
                    "On-Time Percentage",
                    f"{on_time_percentage:.2f}%"
                    if on_time_percentage is not None
                    else "N/A"
                )


            st.divider()

            st.markdown("### Complete Delivery Schedule")

            st.dataframe(
                schedule_df,
                use_container_width=True,
                hide_index=True
            )


            # Download schedule

            schedule_csv = schedule_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Delivery Schedule",
                data=schedule_csv,
                file_name=f"day_{day}_delivery_schedule.csv",
                mime="text/csv",
                use_container_width=True
            )


    # --------------------------------------------------
    # TAB 5: DOWNLOAD REPORTS
    # --------------------------------------------------

    with tab5:

        st.subheader("Download Project Reports")


        st.markdown("### 1. Route Comparison Report")

        st.download_button(
            label="Download Route Comparison CSV",
            data=comparison.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=f"day_{day}_comparison.csv",
            mime="text/csv",
            use_container_width=True
        )


        st.markdown("### 2. Optimized Route Report")

        st.download_button(
            label="Download Optimized Route CSV",
            data=route_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=f"day_{day}_optimized_route.csv",
            mime="text/csv",
            use_container_width=True
        )


        st.markdown("### 3. Delivery Schedule Report")

        st.download_button(
            label="Download Delivery Schedule CSV",
            data=schedule_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=f"day_{day}_delivery_schedule.csv",
            mime="text/csv",
            use_container_width=True
        )


    st.divider()

    st.caption(
        "Note: The dataset uses anonymized delivery nodes and "
        "travel-time matrices. Actual GPS street maps are not "
        "available from these data."
    )


# --------------------------------------------------
# INITIAL MESSAGE
# --------------------------------------------------

else:

    st.info(
        "Select a delivery day from the sidebar and click "
        "'Optimize Delivery Route' to view the results."
    )

    st.markdown("""
    ### About this project

    This application combines:

    - **Artificial Neural Network (ANN):** Predicts travel times.
    - **OR-Tools:** Optimizes the delivery sequence.
    - **Cost Analysis:** Compares estimated baseline and optimized costs.
    - **Delivery Scheduling:** Displays predicted arrival times and delivery status.
    - **Streamlit:** Provides an interactive dashboard.
    """)
