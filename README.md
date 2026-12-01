# 📊 ChurnLens – Customer Churn Analytics & Prediction

An interactive machine learning dashboard built with **Python** and **Machine Learning** to analyze customer churn patterns, visualize business insights, evaluate a Random Forest model, and predict churn probability for new customer profiles.

**Tech Stack:** Python · Pandas · NumPy · Scikit-learn · Plotly · Streamlit

---

## ✨ Features

| Section | Description |
|---------|-------------|
| **📈 Overview** | Business KPIs (total customers, churn rate, avg charges, avg tenure) + interactive charts |
| **🎯 Predict a Customer** | Interactive form to simulate churn risk for any customer profile |
| **🔍 Explore Data** | Filter by contract, internet type, churn status & tenure + download filtered data |
| **🤖 Model Insights** | Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, Classification Report, Feature Importance |
| **🧹 Data Quality** | Missing values analysis, duplicates, data types, cleaning pipeline explanation |

---

## 🚀 Quick Start

### 1. Clone / Download
```bash
git clone <your-repo-url>
cd ChurnLens_Streamlit_Project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

The app will open in your browser (usually at `http://localhost:8501`).

---

## 📁 Project Structure

```
ChurnLens_Streamlit_Project/
├── app.py                  # Complete Streamlit application
├── customer_churn.csv      # Dataset (2000 customers)
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── .gitignore
```

---

## 🧠 Model Details

- **Algorithm:** Random Forest Classifier (150 trees, max depth 12, class_weight="balanced")
- **Preprocessing Pipeline:**
  - Median imputation for numeric features
  - Mode imputation for categorical features
  - StandardScaler for numeric features
  - One-Hot Encoding for categorical features
- All steps are packaged in a single `sklearn.Pipeline` so the same transformations are applied at prediction time.

### Key Features Used
- Age, Tenure, MonthlyCharges, SupportCalls
- Contract, InternetService, Gender, Partner, Dependents, PaymentMethod

---

## 📊 Dataset

Synthetic but realistic telecom-style customer data with ~31.5% churn rate.

| Column | Description |
|--------|-------------|
| CustomerID | Unique identifier |
| Age | Customer age |
| Gender | Male / Female |
| Tenure | Months with the company |
| MonthlyCharges | Monthly bill amount |
| Contract | Month-to-month / One year / Two year |
| InternetService | DSL / Fiber optic / No |
| SupportCalls | Number of support calls |
| Partner | Yes / No |
| Dependents | Yes / No |
| PaymentMethod | Payment method |
| Churn | 0 = Retained, 1 = Churned |

---

## 🌐 Deploy on Streamlit Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your GitHub account and select this repo.
4. Set the main file path to `app.py`.
5. Deploy!

Anyone can then open and use your live dashboard without installing Python.

---

## 💡 Why this project is good for your portfolio

- Full ML pipeline (preprocessing + model) inside a clean Pipeline
- Interactive frontend instead of static notebook outputs
- Data storytelling with business-oriented charts
- Proper model evaluation (Confusion Matrix, ROC-AUC, Classification Report)
- Live prediction simulator
- Data quality section showing real cleaning steps
- Modern, professional UI that works in both light & dark mode

---

## 🛠️ Built With

- [Streamlit](https://streamlit.io/)
- [Scikit-learn](https://scikit-learn.org/)
- [Plotly](https://plotly.com/python/)
- [Pandas](https://pandas.pydata.org/)

---

Made with ❤️ for showcasing practical ML skills.
