"""
=============================================================================
 STUDENT PERFORMANCE ANALYSIS & PREDICTION - Complete ML Pipeline
 Final Year College Project
=============================================================================
"""

# ============================================================================
# SECTION 1: IMPORT LIBRARIES
# ============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import pickle
import os

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'figure.figsize': (10, 6), 'font.size': 12})

print("=" * 70)
print("   STUDENT PERFORMANCE ANALYSIS & PREDICTION")
print("=" * 70)

# ============================================================================
# SECTION 2: LOAD AND EXPLORE DATA
# ============================================================================
print("\n>>> STEP 1: Loading Dataset...")

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'Student_Performance.csv')
df = pd.read_csv(DATA_PATH)

print(f"Original shape: {df.shape}")
print(f"\nColumn Names:\n{list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nData Types:\n{df.dtypes}")
print(f"\nBasic Statistics:")
print(df.describe())

# ============================================================================
# SECTION 3: DATA CLEANING & PREPROCESSING
# ============================================================================
print("\n>>> STEP 2: Data Cleaning...")

# Drop completely empty rows (trailing empty rows in the CSV)
df = df.dropna(how='all')
# Drop the second row which is empty
df = df.dropna(subset=['Branch'])
print(f"Shape after removing empty rows: {df.shape}")

# Check missing values
print(f"\nMissing values per column:\n{df.isnull().sum()}")
print(f"\nMissing value percentages:\n{(df.isnull().sum() / len(df) * 100).round(2)}")

# Fill numerical missing values with median
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print(f"  Filled '{col}' missing values with median: {median_val}")

# Fill categorical missing values with mode
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        print(f"  Filled '{col}' missing values with mode: {mode_val}")

# Standardize Board names - group rare boards into 'Other'
# Standardize Board names - group rare boards into 'Other'
def standardize_board(val):
    val_upper = str(val).upper().strip()

    # CBSE
    if (
        'CBSE' in val_upper or
        'C.B.S.E' in val_upper or
        'CENTRAL BOARD' in val_upper
    ):
        return 'CBSE'

    # STATE BOARD
    elif (
        'STATE' in val_upper or
        'STATE BOARD' in val_upper or
        'KSEEB' in val_upper or
        'SSLC' in val_upper or
        'PUC' in val_upper or
        'KARNATAKA' in val_upper
    ):
        return 'STATE'

    # ICSE / ISC
    elif (
        'ICSE' in val_upper or
        'I.C.S.E' in val_upper or
        'ISC' in val_upper or
        'I.S.C' in val_upper or
        'ISCE' in val_upper
    ):
        return 'ICSE'

    # BSEB
    elif (
        'BSEB' in val_upper or
        'B.S.E.B' in val_upper or
        'BIHAR' in val_upper
    ):
        return 'BSEB'

    # Others
    else:
        return 'OTHER'

df['Board[10th]'] = df['Board[10th]'].apply(standardize_board)
df['Board[12th]'] = df['Board[12th]'].apply(standardize_board)
print(f"\nStandardized Board[10th] values: {df['Board[10th]'].unique()}")
print(f"Standardized Board[12th] values: {df['Board[12th]'].unique()}")

# Fix outlier in PROD row (GPA 1 = 74.70 should be 7.47)
df.loc[df['GPA 1'] > 10, 'GPA 1'] = df.loc[df['GPA 1'] > 10, 'GPA 1'] / 10
gpa_cols_fix = ['GPA 2', 'GPA 3', 'GPA 4', 'GPA 5', 'GPA 6']
for col in gpa_cols_fix:
    df.loc[df[col] > 10, col] = df.loc[df[col] > 10, col] / 10

print(f"\nFinal missing values: {df.isnull().sum().sum()}")
print(f"Cleaned dataset shape: {df.shape}")

# ============================================================================
# SECTION 4: FEATURE ENGINEERING
# ============================================================================
print("\n>>> STEP 3: Feature Engineering...")

# Create average GPA across all semesters
gpa_columns = ['GPA 1', 'GPA 2', 'GPA 3', 'GPA 4', 'GPA 5', 'GPA 6']
df['Avg_GPA'] = df[gpa_columns].mean(axis=1)

# Create total extracurricular score
extra_cols = ['Olympiads Qualified', 'Technical Projects', 'Tech Quiz',
              'Engg. Coaching', 'NTSE Scholarships', 'Miscellany Tech Events']
df['Total_Extra'] = df[extra_cols].sum(axis=1)

# Average of 10th and 12th marks
df['Avg_School_Marks'] = (df['Marks[10th]'] + df['Marks[12th]']) / 2

# GPA trend (improvement or decline from GPA1 to GPA6)
df['GPA_Trend'] = df['GPA 6'] - df['GPA 1']

# Create target variable: Performance Category based on CGPA
def categorize_performance(cgpa):
    if cgpa >= 8.0:
        return 'Excellent'
    elif cgpa >= 7.0:
        return 'Good'
    else:
        return 'Average'

df['Performance'] = df['CGPA'].apply(categorize_performance)
print(f"\nTarget variable distribution:\n{df['Performance'].value_counts()}")
print(f"\nNew engineered features: Avg_GPA, Total_Extra, Avg_School_Marks, GPA_Trend")

# ============================================================================
# SECTION 5: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n>>> STEP 4: Generating EDA Visualizations...")

# Set up output dir for plots
PLOTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

# 5.1 Target Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = ['#2ecc71', '#3498db', '#f39c12']
order = ['Excellent', 'Good', 'Average']
sns.countplot(data=df, x='Performance', order=order, palette=colors, ax=axes[0],
              edgecolor='black', linewidth=0.8)
axes[0].set_title('Student Performance Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Performance Category')
axes[0].set_ylabel('Count')
for p in axes[0].patches:
    axes[0].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontweight='bold')

df['Performance'].value_counts().plot.pie(autopct='%1.1f%%', colors=colors, ax=axes[1],
                                           startangle=90, explode=[0.05]*len(df['Performance'].unique()))
axes[1].set_title('Performance Category Proportions', fontsize=14, fontweight='bold')
axes[1].set_ylabel('')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '01_target_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5.2 CGPA Distribution
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(df['CGPA'], kde=True, bins=20, color='#3498db', edgecolor='black', ax=ax)
ax.axvline(df['CGPA'].mean(), color='red', linestyle='--', label=f"Mean: {df['CGPA'].mean():.2f}")
ax.axvline(df['CGPA'].median(), color='green', linestyle='--', label=f"Median: {df['CGPA'].median():.2f}")
ax.legend()
ax.set_title('CGPA Distribution', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '02_cgpa_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5.3 Branch-wise Performance
fig, ax = plt.subplots(figsize=(12, 5))
sns.boxplot(data=df, x='Branch', y='CGPA', palette='Set2', ax=ax)
ax.set_title('Branch-wise CGPA Distribution', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '03_branch_cgpa.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5.4 Gender-wise Performance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(data=df, x='Gender', y='CGPA', palette=['#3498db', '#e74c3c'], ax=axes[0])
axes[0].set_title('Gender vs CGPA', fontsize=14, fontweight='bold')
sns.countplot(data=df, x='Gender', hue='Performance', hue_order=order,
              palette=colors, ax=axes[1], edgecolor='black')
axes[1].set_title('Gender vs Performance Category', fontsize=14, fontweight='bold')
axes[1].legend(title='Performance')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '04_gender_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5.5 10th & 12th Marks vs CGPA
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=df, x='Marks[10th]', y='CGPA', hue='Performance',
                hue_order=order, palette=colors, alpha=0.7, ax=axes[0])
axes[0].set_title('10th Marks vs CGPA', fontsize=14, fontweight='bold')
sns.scatterplot(data=df, x='Marks[12th]', y='CGPA', hue='Performance',
                hue_order=order, palette=colors, alpha=0.7, ax=axes[1])
axes[1].set_title('12th Marks vs CGPA', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '05_marks_vs_cgpa.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5.6 Correlation Heatmap
fig, ax = plt.subplots(figsize=(16, 12))
corr_cols = numerical_cols + ['Avg_GPA', 'Total_Extra', 'Avg_School_Marks', 'GPA_Trend']
corr_cols = [c for c in corr_cols if c in df.columns]
corr_matrix = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, linewidths=0.5, ax=ax, annot_kws={'size': 8})
ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '06_correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5.7 Extracurricular Impact
fig, ax = plt.subplots(figsize=(10, 5))
sns.scatterplot(data=df, x='Total_Extra', y='CGPA', hue='Performance',
                hue_order=order, palette=colors, s=60, alpha=0.7, ax=ax)
ax.set_title('Extracurricular Activities vs CGPA', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '07_extra_vs_cgpa.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5.8 Category-wise Performance
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, x='Category', y='CGPA', palette='viridis', ax=ax)
ax.set_title('Category-wise CGPA Distribution', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '08_category_cgpa.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5.9 Backlogs Impact
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=df, x='Ever Back', y='CGPA', hue='Performance',
                hue_order=order, palette=colors, alpha=0.7, ax=axes[0])
axes[0].set_title('Total Backlogs vs CGPA', fontsize=14, fontweight='bold')
sns.boxplot(data=df, x='Current Back', y='CGPA', palette='coolwarm', ax=axes[1])
axes[1].set_title('Current Backlogs vs CGPA', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '09_backlogs_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5.10 Pairplot of key features
key_features = ['Marks[10th]', 'Marks[12th]', 'CGPA', 'Avg_GPA', 'Performance']
g = sns.pairplot(df[key_features], hue='Performance', hue_order=order,
                 palette=colors, diag_kind='kde', plot_kws={'alpha': 0.6})
g.figure.suptitle('Pairplot of Key Features', y=1.02, fontsize=16, fontweight='bold')
plt.savefig(os.path.join(PLOTS_DIR, '10_pairplot.png'), dpi=150, bbox_inches='tight')
plt.close()

print(f"  All plots saved to: {PLOTS_DIR}")

# ============================================================================
# SECTION 6: ENCODE CATEGORICAL FEATURES & PREPARE DATA
# ============================================================================
print("\n>>> STEP 5: Encoding & Preparing Data...")

le_dict = {}
encode_cols = ['Branch', 'Gender', 'Board[10th]', 'Board[12th]', 'Category']
df_ml = df.copy()

for col in encode_cols:
    le = LabelEncoder()
    df_ml[col] = le.fit_transform(df_ml[col])
    le_dict[col] = le
    print(f"  Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Encode target
le_target = LabelEncoder()
le_target.fit(['Average', 'Good', 'Excellent'])
df_ml['Performance_Encoded'] = le_target.transform(df_ml['Performance'])
le_dict['Performance'] = le_target

# Select features for modeling
feature_cols = ['Branch', 'Marks[10th]', 'Marks[12th]', 'Gender', 'Board[10th]',
                'Board[12th]', 'Category', 'GPA 1', 'Rank', 'Normalized Rank',
                'Current Back', 'Ever Back', 'GPA 2', 'GPA 3', 'GPA 4',
                'GPA 5', 'GPA 6', 'Olympiads Qualified', 'Technical Projects',
                'Tech Quiz', 'Engg. Coaching', 'NTSE Scholarships',
                'Miscellany Tech Events', 'Avg_GPA', 'Total_Extra',
                'Avg_School_Marks', 'GPA_Trend']

X = df_ml[feature_cols]
y = df_ml['Performance_Encoded']

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target distribution:\n{pd.Series(le_target.inverse_transform(y)).value_counts()}")

# ============================================================================
# SECTION 7: TRAIN-TEST SPLIT & SCALING
# ============================================================================
print("\n>>> STEP 6: Train-Test Split & Scaling...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train_scaled.shape[0]} samples")
print(f"Test set:     {X_test_scaled.shape[0]} samples")

# ============================================================================
# SECTION 8: TRAIN MULTIPLE MODELS & COMPARE
# ============================================================================
print("\n>>> STEP 7: Training Multiple ML Models...")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    results[name] = {
        'Accuracy': acc, 'Precision': prec, 'Recall': rec,
        'F1-Score': f1, 'CV Mean': cv_scores.mean(), 'CV Std': cv_scores.std()
    }
    print(f"\n  {name}:")
    print(f"    Accuracy:  {acc:.4f}")
    print(f"    Precision: {prec:.4f}")
    print(f"    Recall:    {rec:.4f}")
    print(f"    F1-Score:  {f1:.4f}")
    print(f"    CV Score:  {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Model Comparison Table
results_df = pd.DataFrame(results).T.sort_values('Accuracy', ascending=False)
print(f"\n{'='*70}")
print("MODEL COMPARISON TABLE")
print(f"{'='*70}")
print(results_df.to_string())

# Model Comparison Plot
fig, ax = plt.subplots(figsize=(12, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(results_df))
width = 0.2
metric_colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']
for i, metric in enumerate(metrics):
    ax.bar(x + i * width, results_df[metric], width, label=metric,
           color=metric_colors[i], edgecolor='black', linewidth=0.5)
ax.set_xlabel('Models', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(results_df.index, rotation=30, ha='right')
ax.legend()
ax.set_ylim(0, 1.1)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '11_model_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()

# ============================================================================
# SECTION 9: SELECT BEST MODEL & SHOW DETAILED METRICS
# ============================================================================
best_model_name = results_df.index[0]
print(f"\n>>> STEP 8: Best Model = {best_model_name}")

best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test_scaled)

# Classification Report
print(f"\nClassification Report ({best_model_name}):")
target_names = le_target.classes_
print(classification_report(y_test, y_pred_best, target_names=target_names, zero_division=0))

# Confusion Matrix
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names,
            yticklabels=target_names, ax=ax, linewidths=1, linecolor='black')
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
ax.set_title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '12_confusion_matrix.png'), dpi=150, bbox_inches='tight')
plt.close()

# ============================================================================
# SECTION 10: HYPERPARAMETER TUNING (GridSearchCV)
# ============================================================================
print(f"\n>>> STEP 9: Hyperparameter Tuning with GridSearchCV...")

# Tune Random Forest (reliable across datasets)
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=0
)
grid_search.fit(X_train_scaled, y_train)

print(f"  Best Parameters: {grid_search.best_params_}")
print(f"  Best CV Score:   {grid_search.best_score_:.4f}")

tuned_model = grid_search.best_estimator_
y_pred_tuned = tuned_model.predict(X_test_scaled)
tuned_acc = accuracy_score(y_test, y_pred_tuned)
print(f"  Tuned Test Accuracy: {tuned_acc:.4f}")

print(f"\nTuned Model Classification Report:")
print(classification_report(y_test, y_pred_tuned, target_names=target_names, zero_division=0))

# Tuned Confusion Matrix
fig, ax = plt.subplots(figsize=(8, 6))
cm_tuned = confusion_matrix(y_test, y_pred_tuned)
sns.heatmap(cm_tuned, annot=True, fmt='d', cmap='Greens', xticklabels=target_names,
            yticklabels=target_names, ax=ax, linewidths=1, linecolor='black')
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
ax.set_title('Confusion Matrix - Tuned Random Forest', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '13_tuned_confusion_matrix.png'), dpi=150, bbox_inches='tight')
plt.close()

# Feature Importance
fig, ax = plt.subplots(figsize=(12, 8))
importances = tuned_model.feature_importances_
feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=True)
feat_imp.plot(kind='barh', color='#3498db', edgecolor='black', ax=ax)
ax.set_title('Feature Importance (Tuned Random Forest)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '14_feature_importance.png'), dpi=150, bbox_inches='tight')
plt.close()

# ============================================================================
# SECTION 11: SAVE MODEL WITH PICKLE
# ============================================================================
print(f"\n>>> STEP 10: Saving Model...")

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'model')
os.makedirs(MODEL_DIR, exist_ok=True)

# Save best model, scaler, label encoders, and feature columns
model_data = {
    'model': tuned_model,
    'scaler': scaler,
    'label_encoders': le_dict,
    'feature_columns': feature_cols,
    'target_names': list(target_names)
}
model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(model_data, f)
print(f"  Model saved to: {model_path}")

# ============================================================================
# SECTION 12: PREDICTION EXAMPLES
# ============================================================================
print(f"\n>>> STEP 11: Prediction Examples...")

# Take 5 random samples from test set
sample_indices = np.random.choice(len(X_test), min(5, len(X_test)), replace=False)
for i, idx in enumerate(sample_indices):
    sample = X_test_scaled[idx].reshape(1, -1)
    pred = tuned_model.predict(sample)[0]
    actual = y_test.iloc[idx]
    print(f"\n  Example {i+1}:")
    print(f"    Predicted: {le_target.inverse_transform([pred])[0]}")
    print(f"    Actual:    {le_target.inverse_transform([actual])[0]}")
    print(f"    Match:     {'YES' if pred == actual else 'NO'}")

# ============================================================================
# SECTION 13: FINAL CONCLUSION
# ============================================================================
print(f"\n{'='*70}")
print("FINAL CONCLUSION")
print(f"{'='*70}")
print(f"""
Dataset: Student Performance Analysis ({len(df)} records, {len(df.columns)} features)

Key Findings:
1. CGPA is strongly correlated with semester-wise GPAs (GPA 1-6)
2. Students with fewer backlogs tend to have higher CGPA
3. Extracurricular activities show moderate positive correlation with performance
4. {best_model_name} achieved the best accuracy among all models tested

Models Evaluated: {', '.join(models.keys())}

Best Model (before tuning): {best_model_name}
  - Accuracy:  {results[best_model_name]['Accuracy']:.4f}
  - F1-Score:  {results[best_model_name]['F1-Score']:.4f}

Tuned Model (Random Forest with GridSearchCV):
  - Best Params: {grid_search.best_params_}
  - Test Accuracy: {tuned_acc:.4f}

All visualizations saved in: {PLOTS_DIR}
Trained model saved in: {model_path}

This model can be used via the Streamlit app (app/app.py) for real-time predictions.
""")
print("=" * 70)
print("   PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 70)
