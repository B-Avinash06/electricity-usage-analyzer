# Electricity Usage Analyzer

A Python-based electricity consumption analysis and prediction system that uses Machine Learning to analyze historical electricity usage, visualize consumption patterns, and predict future electricity consumption.

## Features

- Load electricity consumption data using Pandas.
- Calculate total, average, and highest electricity consumption.
- Visualize monthly electricity consumption using Matplotlib.
- Predict electricity consumption for the next three months using Linear Regression.
- Evaluate model performance using Mean Absolute Error (MAE) and R² Score.
- Apply cyclical feature engineering using sine and cosine transformations.
- Compare models with and without cyclical encoding.
- Visualize actual vs predicted electricity consumption.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Linear Regression

## Project Structure

```text
electricity-usage-analyzer/
│
├── data/
│   └── electricity_data.csv
│
├── notebooks/
│
├── src/
│   ├── __init__.py
│   └── analyzer.py
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/B-Avinash06/electricity-usage-analyzer.git
```

2. Navigate to the project directory:

```bash
cd electricity-usage-analyzer
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate the virtual environment (Git Bash):

```bash
source .venv/Scripts/activate
```

5. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python src/analyzer.py
```

## Machine Learning Approach

The project uses Linear Regression to predict future electricity consumption.

Feature engineering includes:

- Time Index: Represents the chronological order of observations.
- Month Sine: Captures the cyclical nature of months.
- Month Cosine: Complements the sine feature to represent the yearly cycle.

Model performance is evaluated using:

- MAE (Mean Absolute Error)
- R² Score

The project also compares the performance of models with and without cyclical feature encoding.

## Dataset

The project uses a sample dataset containing 24 months of electricity consumption values.

**Note:** The current dataset contains synthetic sample values for educational purposes and does not represent actual electricity meter readings.

## Future Improvements

- Use real-world electricity consumption data.
- Explore advanced time-series forecasting models.
- Improve prediction accuracy using more historical data.
- Develop an interactive dashboard.

## Author

**B Avinash**

GitHub: [B-Avinash06](https://github.com/B-Avinash06)

## Current Development

Core Python and Machine Learning implementation completed.

Next Step: Developing an interactive Streamlit dashboard to make the project accessible through a web browser.