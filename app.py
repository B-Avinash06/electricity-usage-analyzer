
import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Electricity Usage Analyzer",
    page_icon="⚡",
    layout="wide"
)


# ==========================================
# 2. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("⚡ Electricity Analyzer")

st.sidebar.write("Dashboard Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Consumption Analysis",
        "ML Predictions",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Electricity Usage Analyzer\n"
    "Built with Python and Streamlit."
)


# ==========================================
# 3. LOAD DATASET
# ==========================================

DATA_PATH = Path(__file__).parent / "data" / "electricity_data.csv"


@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    data["Month_Date"] = pd.to_datetime(
        data["Month"],
        format="%B %Y"
    )

    return data


df = load_data()


# ==========================================
# 4. CONSUMPTION CLASSIFICATION
# ==========================================

def classify_consumption(units):

    if units < 140:
        return "Low"

    elif units <= 170:
        return "Moderate"

    else:
        return "High"


df["Consumption_Level"] = df["Units_Consumed"].apply(
    classify_consumption
)


# ==========================================
# 5. MACHINE LEARNING FEATURES
# ==========================================

df["Month_Number"] = df["Month_Date"].dt.month

df["Time_Index"] = range(1, len(df) + 1)

df["Month_Sin"] = np.sin(
    2 * np.pi * df["Month_Number"] / 12
)

df["Month_Cos"] = np.cos(
    2 * np.pi * df["Month_Number"] / 12
)

X = df[
    ["Time_Index", "Month_Sin", "Month_Cos"]
]

y = df["Units_Consumed"]


# ==========================================
# 6. DASHBOARD HEADER
# ==========================================

st.title("⚡ Electricity Usage Analyzer")

st.write(
    "Analyze electricity consumption and predict future usage "
    "using Machine Learning."
)

st.divider()


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.subheader("Welcome to Your Electricity Dashboard")

    st.info(
        "Explore electricity consumption patterns, "
        "analyze usage and predict future consumption."
    )

    # Dataset

    st.subheader("Electricity Consumption Data")

    st.dataframe(
        df[["Month", "Units_Consumed"]],
        width="stretch"
    )

    # Consumption metrics

    total_units = df["Units_Consumed"].sum()

    average_units = df["Units_Consumed"].mean()

    highest_units = df["Units_Consumed"].max()

    highest_month = df.loc[
        df["Units_Consumed"].idxmax(),
        "Month"
    ]

    st.subheader("Consumption Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Consumption",
        f"{total_units:.0f} kWh"
    )

    col2.metric(
        "Average Consumption",
        f"{average_units:.2f} kWh"
    )

    col3.metric(
        "Highest Consumption",
        f"{highest_units:.0f} kWh"
    )

    st.success(
        f"Highest consumption was recorded in {highest_month}."
    )

    # Monthly bar chart

    st.subheader("Monthly Electricity Consumption")

    st.bar_chart(
        df,
        x="Month",
        y="Units_Consumed",
        x_label="Month",
        y_label="Consumption (kWh)"
    )

    # Consumption trend

    st.subheader("Electricity Consumption Trend")

    st.line_chart(
        df,
        x="Month",
        y="Units_Consumed",
        x_label="Month",
        y_label="Consumption (kWh)"
    )

    # Recent consumption

    st.subheader("Explore Recent Consumption")

    number_of_months = st.slider(
        "Select number of recent months",
        min_value=3,
        max_value=len(df),
        value=min(12, len(df))
    )

    recent_data = df.tail(number_of_months)

    st.write(
        f"Showing the latest {number_of_months} months"
    )

    st.dataframe(
        recent_data[["Month", "Units_Consumed"]],
        width="stretch"
    )

    # Download dataset

    st.subheader("Download Your Data")

    csv_data = df[
        ["Month", "Units_Consumed"]
    ].to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Electricity Data",
        data=csv_data,
        file_name="electricity_consumption.csv",
        mime="text/csv"
    )


# ==========================================
# PAGE 2: CONSUMPTION ANALYSIS
# ==========================================

elif page == "Consumption Analysis":

    st.subheader("Consumption Classification")

    st.write(
        "Electricity consumption is categorized into "
        "Low, Moderate and High levels."
    )

    st.dataframe(
        df[
            ["Month", "Units_Consumed", "Consumption_Level"]
        ],
        width="stretch"
    )

    # Filter records

    st.subheader("Filter Consumption Records")

    selected_level = st.selectbox(
        "Choose Consumption Level",
        ["All", "Low", "Moderate", "High"]
    )

    if selected_level == "All":

        filtered_data = df

    else:

        filtered_data = df[
            df["Consumption_Level"] == selected_level
        ]

    st.write(
        f"Displaying {len(filtered_data)} records"
    )

    st.dataframe(
        filtered_data[
            ["Month", "Units_Consumed", "Consumption_Level"]
        ],
        width="stretch"
    )

    # Download filtered records

    st.subheader("Download Filtered Records")

    filtered_csv = filtered_data[
        ["Month", "Units_Consumed", "Consumption_Level"]
    ].to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Filtered Data",
        data=filtered_csv,
        file_name="filtered_electricity_data.csv",
        mime="text/csv"
    )

    # Category distribution

    st.subheader("Consumption Category Distribution")

    category_counts = (
        df["Consumption_Level"]
        .value_counts()
        .reindex(["Low", "Moderate", "High"], fill_value=0)
        .rename_axis("Consumption Category")
        .reset_index(name="Number of Months")
    )

    st.bar_chart(
        category_counts,
        x="Consumption Category",
        y="Number of Months",
        x_label="Consumption Category",
        y_label="Number of Months"
    )

    st.write("Number of months in each category:")

    st.dataframe(
        category_counts,
        width="stretch"
    )


# ==========================================
# PAGE 3: MACHINE LEARNING PREDICTIONS
# ==========================================

elif page == "ML Predictions":

    st.subheader("🔮 Future Electricity Consumption Prediction")

    st.write(
        "Linear Regression is used to predict electricity "
        "consumption for the next three months."
    )

    # Train model

    model = LinearRegression()

    model.fit(X, y)

    # Generate future dates

    future_dates = pd.date_range(
        start=df["Month_Date"].max() + pd.DateOffset(months=1),
        periods=3,
        freq="MS"
    )

    # Create future features

    future_data = pd.DataFrame({

        "Time_Index": range(
            len(df) + 1,
            len(df) + 4
        ),

        "Month_Number": future_dates.month
    })

    future_data["Month_Sin"] = np.sin(
        2 * np.pi * future_data["Month_Number"] / 12
    )

    future_data["Month_Cos"] = np.cos(
        2 * np.pi * future_data["Month_Number"] / 12
    )

    # Generate predictions

    future_predictions = model.predict(
        future_data[
            ["Time_Index", "Month_Sin", "Month_Cos"]
        ]
    )

    # Prediction results

    prediction_results = pd.DataFrame({

        "Month": future_dates.strftime("%B %Y"),

        "Predicted Consumption (kWh)": future_predictions.round(2)

    })

    st.write(
        "Predicted electricity consumption for the next 3 months:"
    )

    st.dataframe(
        prediction_results,
        width="stretch"
    )

    # Prediction chart

    st.subheader("Future Consumption Forecast")

    st.bar_chart(
        prediction_results,
        x="Month",
        y="Predicted Consumption (kWh)",
        x_label="Future Month",
        y_label="Predicted Consumption (kWh)"
    )

    st.caption(
        "Note: Predictions are estimates based on the historical "
        "sample dataset and Linear Regression model. "
        "Actual electricity consumption may vary."
    )


# ==========================================
# PAGE 4: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.subheader("📊 Model Performance Evaluation")

    st.write(
        "Evaluate the Linear Regression model using "
        "Mean Absolute Error and R² Score."
    )

    # Chronological train-test split

    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]

    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]

    y_test = y.iloc[split_index:]

    # Train evaluation model

    evaluation_model = LinearRegression()

    evaluation_model.fit(X_train, y_train)

    # Predict test data

    test_predictions = evaluation_model.predict(X_test)

    # Calculate metrics

    mae = mean_absolute_error(
        y_test,
        test_predictions
    )

    r2 = r2_score(
        y_test,
        test_predictions
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Mean Absolute Error (MAE)",
        f"{mae:.2f} kWh"
    )

    col2.metric(
        "R² Score",
        f"{r2:.2f}"
    )

    # Actual vs Predicted comparison

    comparison = pd.DataFrame({

        "Month": df["Month"].iloc[split_index:].values,

        "Actual": y_test.values,

        "Predicted": test_predictions.round(2)

    })

    st.subheader("Actual vs Predicted Consumption")

    st.dataframe(
        comparison,
        width="stretch"
    )

    st.line_chart(
        comparison,
        x="Month",
        y=["Actual", "Predicted"],
        x_label="Month",
        y_label="Consumption (kWh)"
    )

    st.caption(
        "Note: Model performance is evaluated using a chronological "
        "80/20 train-test split. Results are based on the sample dataset."
    )


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Electricity Usage Analyzer | Built with Python, "
    "Pandas, NumPy, Scikit-learn and Streamlit"
)

st.caption(
    "Dataset contains illustrative sample electricity consumption "
    "values, not actual meter readings."
)
