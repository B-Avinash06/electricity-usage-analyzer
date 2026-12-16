
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression

# Get the project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Define the dataset path
DATA_PATH = BASE_DIR / "data" / "electricity_data.csv"


def load_data():
    """Load electricity consumption data."""
    data = pd.read_csv(DATA_PATH)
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

    # Highlight the month with the highest consumption
    highest_consumption = df["Units_Consumed"].max()

    colors = [
        "orange" if value == highest_consumption else "skyblue"
        for value in df["Units_Consumed"]
    ]

    plt.figure(figsize=(10, 5))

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
    """Predict electricity consumption using Linear Regression."""

    X = [[i] for i in range(1, len(df) + 1)]
    y = df["Units_Consumed"]

    model = LinearRegression()
    model.fit(X, y)

    
    next_month = len(df) + 1
    prediction = model.predict([[next_month]])


    print("\nElectricity Consumption Prediction")
    print("----------------------------------")
    print(f"Predicted July Consumption: {prediction[0]:.2f} kWh")

if __name__ == "__main__":
    df = load_data()
    print("Electricity Consumption Data:")
    print(df)
    analyze_data(df)
    visualize_data(df)
    predict_consumption(df)
