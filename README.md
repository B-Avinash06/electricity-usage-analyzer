# ⚡ Electricity Usage Analyzer

A Python-based electricity consumption analysis and prediction system built using Machine Learning and Streamlit.

This project analyzes historical electricity consumption, identifies usage patterns, classifies consumption levels, and predicts future electricity usage through an interactive dashboard.

## 🚀 Live Demo

**Try the application online:**

[⚡ Electricity Usage Analyzer – Live Dashboard](https://electricity-usage-analyzer-qfqdhpa3lbsf3w9xzcvr5a.streamlit.app/)

## ✨ Features

- **Consumption Analysis:** Calculates total, average, and highest electricity consumption.
- **Data Visualization:** Displays monthly electricity consumption using bar and line charts.
- **Consumption Classification:** Categorizes electricity usage into Low, Moderate, and High.
- **Interactive Filtering:** Filters electricity records based on consumption levels.
- **Machine Learning Prediction:** Uses Linear Regression to forecast electricity consumption for the next three months.
- **Model Evaluation:** Evaluates predictions using Mean Absolute Error (MAE) and R² Score.
- **Interactive Dashboard:** Provides a multi-page dashboard using Streamlit.
- **CSV Downloads:** Allows users to download complete and filtered datasets.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Git and GitHub

## 📂 Project Structure

```text
electricity-usage-analyzer/
│
├── data/
│   └── electricity_data.csv
│
├── src/
│   ├── __init__.py
│   └── analyzer.py
│
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/B-Avinash06/electricity-usage-analyzer.git
```

### 2. Navigate to the Project Folder

```bash
cd electricity-usage-analyzer
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Git Bash on Windows:

```bash
source .venv/Scripts/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

The application will open in your browser at:

`http://localhost:8501`

## 🤖 Machine Learning Approach

The project uses **Linear Regression** to predict future electricity consumption.

The model uses the following input features:

- Time Index
- Month Number
- Month Sin
- Month Cos

Cyclical month features help represent seasonal patterns in electricity consumption.

Model performance is evaluated using:

- Mean Absolute Error (MAE)
- R² Score

## 📊 Dashboard Pages

The application contains four interactive pages:

1. **Overview:** Displays consumption statistics, charts, and recent records.
2. **Consumption Analysis:** Provides consumption classification, filtering, and category distribution.
3. **ML Predictions:** Forecasts electricity consumption for the next three months.
4. **Model Performance:** Displays model evaluation metrics and actual-versus-predicted comparisons.

## 📌 Dataset Note

The included dataset contains illustrative sample electricity consumption values. It is intended for demonstrating data analysis and machine learning functionality, not for representing actual electricity meter readings.

## 🔮 Future Improvements

- Allow users to upload their own electricity consumption datasets.
- Improve prediction accuracy using additional historical data and machine learning models.
- Add more interactive visualizations.
- Develop personalized electricity-saving recommendations.
- Explore advanced forecasting algorithms.

## 👨‍💻 Author

**B. Avinash**

AI & ML Student | Generative AI Enthusiast | Python Developer

GitHub: [B-Avinash06](https://github.com/B-Avinash06)

---

⭐ If you find this project interesting, consider giving the repository a star!