# Maternal Health Risk Assessment

A machine learning-powered web application that predicts maternal health risk levels (Low, Mid, or High) based on clinical indicators.

## 📊 Project Overview

This project analyzes maternal health data to build a predictive model for assessing health risks during pregnancy. The model classifies patients into three risk categories:

- **Low Risk**: No immediate clinical concern
- **Mid Risk**: Moderate concern, clinical monitoring recommended
- **High Risk**: Immediate clinical evaluation strongly advised

## 📈 Features Used

The model uses the following clinical features:

| Feature | Description |
|---------|-------------|
| Age | Patient age (years) |
| DiastolicBP | Diastolic Blood Pressure (mmHg) |
| BS | Blood Sugar (mmol/L) |
| BodyTemp | Body Temperature (°F) |
| HeartRate | Heart Rate (bpm) |

## 🤖 Machine Learning Models Evaluated

| Model | Test Accuracy |
|-------|---------------|
| Logistic Regression | ~63.55% |
| K-Nearest Neighbors | ~84.24% |
| Random Forest | ~83.74% |
| **Gradient Boosting Classifier** | **~84.73%** |

The **Gradient Boosting Classifier** was selected as the final model due to its best performance.

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Jupyter Notebook
- Streamlit

### Installation

1. Clone or download this repository
2. Install required dependencies:

```
bash
pip install streamlit numpy pandas scikit-learn joblib matplotlib seaborn
```

### Running the Web Application

```
bash
cd maternalPred
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

### Using the Application

1. Enter patient clinical values in the input form:
   - Age (years)
   - Diastolic Blood Pressure (mmHg)
   - Blood Sugar (mmol/L)
   - Body Temperature (°F)
   - Heart Rate (bpm)

2. Click **"Predict Risk Level"** to get the risk assessment

3. View the predicted risk level along with confidence percentages for each category

## 📋 Key Findings from Analysis

### Feature Importance

1. **Blood Pressure (DiastolicBP)**: Strongest predictor - high risk cases cluster toward elevated readings
2. **Blood Sugar (BS)**: High-risk cases appear at elevated BS values (consistent with gestational diabetes)
3. **Age**: Maternal health risk increases with age, peaking around 30-50 years
4. **Body Temperature & HeartRate**: Weaker discriminators but still contribute to the model

### Data Preprocessing Steps

1. Removed `SystolicBP` due to multicollinearity with `DiastolicBP` (VIF analysis)
2. Removed outliers in HeartRate feature
3. Applied StandardScaler for feature normalization
4. Split data: 80% training, 20% testing with stratification

## ⚠️ Disclaimer

This tool is intended to assist clinical decision-making and **does not replace professional medical judgment**. Always consult with healthcare professionals for medical decisions.

## 📝 License

This project is for educational and demonstration purposes.

## 🔧 Technologies Used

- **Python** - Programming language
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning
- **Seaborn & Matplotlib** - Data visualization
- **Streamlit** - Web application framework
- **Joblib** - Model serialization
