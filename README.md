# 🎓 Student Performance Analysis & Prediction

A complete Machine Learning project that analyzes student academic performance and predicts performance categories using multiple ML models.

## Live Demo👉
https://studentperformanceanalysis-brfrbyucrljaz9appdt7mv7.streamlit.app/

## 📁 Project Structure

```
Student Performance Analysis/
├── data/
│   └── Student_Performance.csv      # Raw dataset
├── notebook/
│   └── student_performance_ml.py    # Complete ML pipeline script
├── model/
│   └── best_model.pkl               # Saved trained model (generated)
├── app/
│   └── app.py                       # Streamlit prediction UI
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

## 🔧 Setup & Installation

```bash
pip install -r requirements.txt
```

## 🚀 Running the ML Pipeline

```bash
cd notebook
python student_performance_ml.py
```

## 🌐 Running the Streamlit App

```bash
cd app
streamlit run app.py
```

## 📊 Features

- Full EDA with professional visualizations
- Data preprocessing & feature engineering
- Multiple ML models (Logistic Regression, Random Forest, SVM, KNN, XGBoost)
- Hyperparameter tuning with GridSearchCV
- Model comparison & automatic best model selection
- Confusion matrix, classification report, and all metrics
- Interactive Streamlit prediction UI
- Saved model with pickle

## 🛠️ Tech Stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Streamlit

## 👤 Author

Final Year College Project - Student Performance Analysis
