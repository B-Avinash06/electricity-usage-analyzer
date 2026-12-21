
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import calendar
import matplotlib.pyplot as plt
import numpy as np

def show_project_info():
    print("\n===== Electricity Usage Analyzer =====")
    print("Language: Python")
    print("ML Algorithm: Linear Regression")
    print("Dataset: 24 months of sample data")
    print("Status: Model development completed")




# Get the project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Define the dataset path
DATA_PATH = BASE_DIR / "data" / "electricity_data.csv"



def load_data():
    """Load electricity consumption data."""

    data = pd.read_csv(DATA_PATH)

    data["Month_Number"] = pd.to_datetime(
        data["Month"], format="%B %Y"
    ).dt.month

    data["Time_Index"] = range(1, len(data) + 1)

    data["Month_Sin"] = np.sin(
        2 * np.pi * data["Month_Number"] / 12
    )

    data["Month_Cos"] = np.cos(
        2 * np.pi * data["Month_Number"] / 12
    )

    return data



def analyze_data(df):
    """Calculate basic electricity consumption statistics."""

    total_consumption = df["Units_Consumed"].sum()
    average_consumption = df["Units_Consumed"].mean()
    highest_consumption = df["Units_Consumed"].max()

    highest_month = df.loc[
        df["Units_Consumed"].idxmax(), "Month"
    ]

    print("\nElectricity Consumption Analysis")
    print("--------------------------------")
    print(f"Total Consumption: {total_consumption} kWh")
    print(f"Average Consumption: {average_consumption:.2f} kWh")
    print(f"Highest Consumption: {highest_consumption} kWh")
    print(f"Highest Consumption Month: {highest_month}")


def visualize_data(df):
    """Visualize monthly electricity consumption."""

    import matplotlib.pyplot as plt

    highest_consumption = df["Units_Consumed"].max()

    colors = [
        "orange" if value == highest_consumption else "skyblue"
        for value in df["Units_Consumed"]
    ]

    plt.figure(figsize=(12, 5))

    plt.bar(
        df["Month"],
        df["Units_Consumed"],
        color=colors
    )

    plt.title("Monthly Electricity Consumption")
    plt.xlabel("Month")
    plt.ylabel("Electricity Consumption (kWh)")

    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.show()



def predict_consumption(df):
    """Predict electricity consumption for the next 3 months."""

    X = df[["Time_Index", "Month_Sin", "Month_Cos"]]
    y = df["Units_Consumed"]

    model = LinearRegression()
    model.fit(X, y)

    future_month_numbers = [
        (len(df) + i) % 12 + 1
        for i in range(1, 4)
    ]

    next_months = pd.DataFrame({
        "Time_Index": [
            len(df) + 1,
            len(df) + 2,
            len(df) + 3
        ],
        "Month_Sin": np.sin(
            2 * np.pi * np.array(future_month_numbers) / 12
        ),
        "Month_Cos": np.cos(
            2 * np.pi * np.array(future_month_numbers) / 12
        )
    })

    predictions = model.predict(next_months)

    print("\nElectricity Consumption Prediction")
    print("----------------------------------")

    for i, prediction in enumerate(predictions):
        month_number = future_month_numbers[i]
        month = calendar.month_name[month_number]
        print(f"{month}: {prediction:.2f} kWh")



def evaluate_model(df):
    """Evaluate Linear Regression using time-based split."""

    X = df[["Time_Index", "Month_Sin", "Month_Cos"]]
    y = df["Units_Consumed"]

    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    comparison = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": predictions
    })

    print("\nActual vs Predicted Consumption")
    print("--------------------------------")
    print(comparison)    

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\nModel Evaluation (Time-Based Split)")
    print("-----------------------------------")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"R2 Score: {r2:.2f}")
    

    plt.figure(figsize=(10, 5))

    plt.plot(
        y_test.values,
        marker="o",
        label="Actual Consumption"
    )

    plt.plot(
        predictions,
        marker="o",
        label="Predicted Consumption"
    )

    plt.title("Actual vs Predicted Electricity Consumption")
    plt.xlabel("Test Data Month")
    plt.xticks(
        range(len(y_test)),
        df["Month"].iloc[split_index:],
        rotation=45
    )    
    plt.ylabel("Electricity Consumption (kWh)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()    


def compare_models(df):
    """Compare Linear Regression with and without cyclical features."""

    y = df["Units_Consumed"]

    # Model 1: Without cyclical encoding
    X_old = df[["Time_Index", "Month_Number"]]

    # Model 2: With cyclical encoding
    X_new = df[["Time_Index", "Month_Sin", "Month_Cos"]]

    split_index = int(len(df) * 0.8)

    X_old_train = X_old.iloc[:split_index]
    X_old_test = X_old.iloc[split_index:]

    X_new_train = X_new.iloc[:split_index]
    X_new_test = X_new.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    old_model = LinearRegression()
    new_model = LinearRegression()

    old_model.fit(X_old_train, y_train)
    new_model.fit(X_new_train, y_train)

    old_predictions = old_model.predict(X_old_test)
    new_predictions = new_model.predict(X_new_test)

    old_mae = mean_absolute_error(y_test, old_predictions)
    new_mae = mean_absolute_error(y_test, new_predictions)

    old_r2 = r2_score(y_test, old_predictions)
    new_r2 = r2_score(y_test, new_predictions)

    print("\nModel Comparison")
    print("----------------")
    print(f"Old Model MAE: {old_mae:.2f}")
    print(f"New Model MAE: {new_mae:.2f}")
    print(f"Old Model R2 Score: {old_r2:.2f}")
    print(f"New Model R2 Score: {new_r2:.2f}")




if __name__ == "__main__":
    df = load_data()
    show_project_info()

    print("Electricity Consumption Data:")
    print(df)

    analyze_data(df)
    visualize_data(df)
    predict_consumption(df)
    evaluate_model(df)
    compare_models(df)
