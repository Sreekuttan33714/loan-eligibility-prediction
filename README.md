# 🏦 LoanIQ — Loan Eligibility Prediction System

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-2.x-black?style=for-the-badge&logo=flask)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)
![HTML](https://img.shields.io/badge/HTML-CSS-JS-green?style=for-the-badge&logo=html5)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

> An end-to-end Machine Learning web application that predicts loan eligibility based on applicant details — built as **Task 1** of the **HexSoftwares Internship**.

---

## 📸 Screenshots

| Home Page | Loan Form | Result |
|-----------|-----------|--------|
| Select from 8 loan types | Dynamic step-by-step form | Color-coded prediction result |

---

## ✨ Features

- 🏠 **8 Loan Types** — Home, Gold, Education, Plot, Vehicle, Personal, Business, Medical
- 📋 **Dynamic Forms** — Each loan type shows specific required fields
- 🤖 **ML Prediction** — Random Forest Classifier trained on Kaggle dataset
- 🎨 **3-Color Result System**
  - 🟢 **Green** — Loan Approved (Score ≥ 65)
  - 🟡 **Yellow** — Under Review (Score 52–64)
  - 🔴 **Red** — Not Approved (Score < 52)
- 📊 **Factor Analysis** — Animated bars showing each factor's impact
- 🎯 **Eligibility Score** — Gauge chart with animated score (0–100)
- 💡 **Smart Tips** — Personalized suggestions based on result
- 📈 **Step Progress Tracker** — Visual guide through the application

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| Backend | Flask |
| ML Library | Scikit-learn |
| Frontend | HTML5, CSS3, JavaScript |
| Dataset | Kaggle Loan Prediction Dataset |
| Version Control | Git & GitHub |

---

## 📁 Project Structure

```
loan-eligibility-prediction/
│
├── backend/
│   ├── app.py               ← Flask backend server
│   └── train_model.py       ← ML model training script
│
├── frontend/
│   └── index.html           ← Main web application
│
├── data/
│   └── loan_data.csv        ← Kaggle dataset (add manually)
│
├── loan_model.pkl           ← Trained model (auto-generated)
├── feature_names.pkl        ← Feature names (auto-generated)
├── requirements.txt         ← Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 How to Run Locally

### Step 1: Clone the Repository
```bash
git clone https://github.com/Sreekuttan33714/loan-eligibility-prediction.git
cd loan-eligibility-prediction
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Add Dataset
- Download **Loan Prediction Dataset** from [Kaggle](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
- Save as `data/loan_data.csv`

### Step 4: Train the Model
```bash
python backend/train_model.py
```
Output:
```
✅ Dataset loaded   : 614 rows, 13 columns
✅ Missing values cleaned!
✅ Feature engineering done!
🏆 Best Model : Random Forest  (85.37%)
✅ loan_model.pkl saved!
```

### Step 5: Run the Flask App
```bash
python backend/app.py
```

### Step 6: Open in Browser
```
http://127.0.0.1:5000
```

---

## 📊 ML Model Details

| Property | Details |
|----------|---------|
| Algorithm | Random Forest Classifier |
| Dataset | Kaggle Loan Prediction Dataset |
| Training Split | 80% Train / 20% Test |
| Cross Validation | 5-Fold CV |
| Test Accuracy | ~85% |
| Features Used | 11 + 4 engineered features |

### Features Used
- Applicant Income, Co-applicant Income
- Loan Amount, Loan Term
- Credit History *(most important factor)*
- Education, Gender, Married, Dependents
- Self Employed, Property Area
- **Engineered:** Total Income, EMI-Income Ratio, Log transforms

---

## 📦 Requirements

```
flask
scikit-learn
pandas
numpy
joblib
```

Install all:
```bash
pip install -r requirements.txt
```

---

## 🎯 How It Works

```
User selects Loan Type
        ↓
Fills Loan-specific Details (Step 2)
        ↓
Enters Financial Information (Step 3)
        ↓
Enters Personal Information (Step 4)
        ↓
ML Model Predicts Eligibility
        ↓
Result: ✅ Approved / 🟡 Review / ❌ Rejected
        ↓
Shows Score, Factor Analysis & Smart Tips
```

---

## 🏆 Model Comparison

| Algorithm | Accuracy |
|-----------|---------|
| Decision Tree | ~78% |
| Logistic Regression | ~80% |
| **Random Forest** ✅ | **~85%** |

---

## 👤 Author

**Sreekuttan S**
- 🎓 B.Sc Computer Science (Data Science)
- 🏫 Nehru Arts and Science College
- 💼 HexSoftwares Intern
- 🔗 GitHub: [@Sreekuttan33714](https://github.com/Sreekuttan33714)

---

## 🙏 Acknowledgements

- **HexSoftwares** — For the internship opportunity
- **Kaggle** — For the Loan Prediction Dataset
- **Scikit-learn** — ML library
- **Flask** — Web framework

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use and modify!

---

⭐ **If you found this project helpful, please give it a star!** ⭐
