"""
=========================================================
Bayesian Portfolio Optimization Dashboard

Author : Dhruvin Andhariya
=========================================================
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Bayesian Portfolio Optimization",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Bayesian Portfolio Optimization Dashboard")

st.markdown(
"""
Interactive dashboard for Bayesian Portfolio Optimization,
Markowitz Optimization, Monte Carlo Simulation and Backtesting.
"""
)

st.divider()

# ==========================================================
# PATHS
# ==========================================================

TABLES = Path("reports/tables")
FIGURES = Path("reports/figures")

# ==========================================================
# LOAD CSV
# ==========================================================

@st.cache_data
def load_csv(filename):

    file = TABLES / filename

    if file.exists():
        return pd.read_csv(file)

    return None


portfolio = load_csv(
    "maximum_sharpe_portfolio.csv"
)

bayesian = load_csv(
    "bayesian_statistics.csv"
)

backtest = load_csv(
    "backtest_metrics.csv"
)

monte = load_csv(
    "monte_carlo_statistics.csv"
)

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("⚙ Portfolio Settings")

page = st.sidebar.radio(

    "Navigate",

    [

        "🏠 Dashboard",

        "📊 Portfolio",

        "🧠 Bayesian",

        "🎲 Monte Carlo",

        "📉 Backtesting",

        "ℹ About",

    ],

)

st.sidebar.divider()

investment = st.sidebar.number_input(

    "Investment Amount (₹)",

    min_value=10000,

    value=100000,

    step=10000,

)
# ==========================================================
# Scale Factor
# ==========================================================

DEFAULT_INVESTMENT = 100000

SCALE = investment / DEFAULT_INVESTMENT

risk_free = st.sidebar.slider(

    "Risk Free Rate (%)",

    min_value=0.0,

    max_value=15.0,

    value=6.0,

    step=0.5,

)

st.sidebar.divider()

# ==========================================================
# STOCK SELECTION
# ==========================================================

if bayesian is not None:

    available_stocks = sorted(

        bayesian["Symbol"]

        .dropna()

        .unique()

        .tolist()

    )

else:

    available_stocks = []

selected_stocks = st.sidebar.multiselect(

    "Select Stocks",

    available_stocks,

    default=available_stocks,

)

st.sidebar.success(

    f"{len(selected_stocks)} Stocks Selected"

)

st.sidebar.divider()

# ==========================================================
# RUN BUTTON
# ==========================================================

if st.sidebar.button(

    "🚀 Run Optimization",

    use_container_width=True,

):

    st.sidebar.success(

        "Optimization Started"

    )

    st.info(

        """
        Currently the dashboard loads the
        latest generated results.

        Later this button will automatically
        execute the complete pipeline.
        """

    )

st.sidebar.divider()

st.sidebar.caption(

    "Developed by Dhruvin Andhariya"

)

# ==========================================================
# HOME PAGE
# ==========================================================

if page == "🏠 Dashboard":

    st.header("Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    total = len(available_stocks)

    col1.metric(

        "Stocks",

        total,

    )

    if backtest is not None:

        final_value = float(

            backtest.loc[

                backtest["Metric"]

                ==

                "Final Portfolio Value",

                "Value",

            ].values[0]
        
        )
        final_value *= SCALE
        sharpe = float(

            backtest.loc[

                backtest["Metric"]

                ==

                "Sharpe Ratio",

                "Value",

            ].values[0]
            
        )

        cagr = float(

            backtest.loc[

                backtest["Metric"]

                ==

                "CAGR",

                "Value",

            ].values[0]

        )

        col2.metric(

            "Portfolio Value",

            f"₹{final_value:,.0f}"

        )

        col3.metric(

            "Sharpe",

            f"{sharpe:.2f}"

        )

        col4.metric(

            "CAGR",

            f"{cagr*100:.2f}%"

        )

    else:

        col2.metric("Portfolio Value", "--")

        col3.metric("Sharpe", "--")

        col4.metric("CAGR", "--")

    st.divider()

    st.subheader("Current Portfolio")

    if portfolio is not None:

        filtered = portfolio[

            portfolio["Stock"]

            .isin(selected_stocks)

        ]

        st.dataframe(

            filtered,

            use_container_width=True,

        )

    else:

        st.warning(

            "Portfolio file not found."

        )

    st.divider()

    st.subheader("Available Reports")

    files = []

    if TABLES.exists():

        for file in sorted(TABLES.glob("*")):

            files.append(file.name)

    st.dataframe(

        pd.DataFrame(

            files,

            columns=["Report Files"],

        ),

        use_container_width=True,

    )
# ==========================================================
# PORTFOLIO PAGE
# ==========================================================

elif page == "📊 Portfolio":

    st.header("📊 Portfolio Allocation")

    if portfolio is None:

        st.error("maximum_sharpe_portfolio.csv not found.")

    else:

        filtered = portfolio[
            portfolio["Stock"].isin(selected_stocks)
        ]

        if filtered.empty:

            st.warning("No stocks selected.")

        else:

            col1, col2 = st.columns([2, 1])

            with col1:

                st.dataframe(
                    filtered,
                    use_container_width=True,
                    hide_index=True,
                )

            with col2:

                fig = px.pie(
                    filtered,
                    names="Stock",
                    values="Weight",
                    hole=0.45,
                    title="Portfolio Allocation",
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )

            st.subheader("Top Holdings")

            top = filtered.sort_values(
                "Weight",
                ascending=False,
            )

            st.bar_chart(
                top.set_index("Stock")["Weight"]
            )


# ==========================================================
# BAYESIAN PAGE
# ==========================================================

elif page == "🧠 Bayesian":

    st.header("🧠 Bayesian Analysis")

    if bayesian is None:

        st.error("bayesian_statistics.csv not found.")

    else:

        filtered = bayesian[
            bayesian["Symbol"].isin(selected_stocks)
        ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Top Posterior Returns")

        top = filtered.sort_values(
            "Posterior Annual Mean",
            ascending=False,
        ).head(10)

        fig = px.bar(

            top,

            x="Posterior Annual Mean",

            y="Symbol",

            orientation="h",

            color="Posterior Annual Mean",

            title="Top Bayesian Stocks",

        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.subheader("Posterior Return Distribution")

        fig = px.histogram(

            filtered,

            x="Posterior Annual Mean",

            nbins=20,

        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


# ==========================================================
# MONTE CARLO
# ==========================================================

elif page == "🎲 Monte Carlo":

    st.header("🎲 Monte Carlo Simulation")

    if monte is None:

        st.error("monte_carlo_statistics.csv not found.")

    else:

        st.dataframe(
            monte,
            use_container_width=True,
            hide_index=True,
        )

        col1, col2 = st.columns(2)

        with col1:

            value = float(

                monte.loc[
                    monte["Metric"]=="Mean Final Value",
                    "Value"
                ].values[0]

            )

            st.metric(

                "Expected Portfolio Value",

                f"₹{value:,.0f}"

            )

        with col2:

            prob = float(

                monte.loc[
                    monte["Metric"]=="Probability of Profit",
                    "Value"
                ].values[0]

            )

            st.metric(

                "Probability of Profit",

                f"{prob*100:.2f}%"

            )

        img = FIGURES / "portfolio_distribution.png"

        if img.exists():

            st.image(
                str(img),
                use_container_width=True,
            )

        img = FIGURES / "monte_carlo_paths.png"

        if img.exists():

            st.image(
                str(img),
                use_container_width=True,
            )


# ==========================================================
# BACKTESTING
# ==========================================================

elif page == "📉 Backtesting":

    st.header("📉 Portfolio Backtesting")

    if backtest is None:

        st.error("backtest_metrics.csv not found.")

    else:

        st.dataframe(
            backtest,
            use_container_width=True,
            hide_index=True,
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            value = float(

                backtest.loc[
                    backtest["Metric"]=="Final Portfolio Value",
                    "Value"
                ].values[0]

            )

            st.metric(

                "Portfolio Value",

                f"₹{value:,.0f}"

            )

        with col2:

            sharpe = float(

                backtest.loc[
                    backtest["Metric"]=="Sharpe Ratio",
                    "Value"
                ].values[0]

            )

            st.metric(

                "Sharpe Ratio",

                f"{sharpe:.2f}"

            )

        with col3:

            cagr = float(

                backtest.loc[
                    backtest["Metric"]=="CAGR",
                    "Value"
                ].values[0]

            )

            st.metric(

                "CAGR",

                f"{cagr*100:.2f}%"

            )

        img = FIGURES / "equity_curve.png"

        if img.exists():

            st.image(
                str(img),
                caption="Equity Curve",
                use_container_width=True,
            )

        img = FIGURES / "drawdown_curve.png"

        if img.exists():

            st.image(
                str(img),
                caption="Drawdown Curve",
                use_container_width=True,
            )


# ==========================================================
# ABOUT
# ==========================================================

elif page == "ℹ About":

    st.header("About")

    st.markdown("""
## Bayesian Portfolio Optimization

A quantitative finance project that combines:

- Markowitz Portfolio Optimization
- Bayesian Inference (PyMC)
- Monte Carlo Simulation
- Portfolio Backtesting
- Interactive Streamlit Dashboard

---

### Technologies

- Python
- Pandas
- NumPy
- SciPy
- PyMC
- Plotly
- Streamlit

---

### Developed By

**Dhruvin Andhariya**

AI • Machine Learning • Quantitative Finance
""")

    st.success("Project Loaded Successfully")

# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "© 2026 Dhruvin Andhariya | Bayesian Portfolio Optimization Dashboard"
)