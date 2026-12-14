
import pandas as pd
from pathlib import Path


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


if __name__ == "__main__":
    df = load_data()

    print("Electricity Consumption Data:")
    print(df)

    analyze_data(df)
