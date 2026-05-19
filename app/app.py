"""
=============================================================================
 Student Performance Prediction - Streamlit Web Application
 Frontend + Backend for real-time predictions
=============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.graph_objects as go
import plotly.express as px

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS FOR PREMIUM UI
# ============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    .main { background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%); }

    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }

    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
        letter-spacing: -1px;
    }

    .hero-subtitle {
        font-size: 1.1rem;
        color: #a0aec0;
        text-align: center;
        margin-top: 5px;
        margin-bottom: 30px;
    }

    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(102,126,234,0.2), rgba(118,75,162,0.2));
        border: 1px solid rgba(102,126,234,0.3);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #a0aec0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .result-excellent {
        background: linear-gradient(135deg, rgba(16,185,129,0.2), rgba(5,150,105,0.2));
        border: 2px solid rgba(16,185,129,0.5);
        border-radius: 16px;
        padding: 30px;
        text-align: center;
    }

    .result-good {
        background: linear-gradient(135deg, rgba(59,130,246,0.2), rgba(37,99,235,0.2));
        border: 2px solid rgba(59,130,246,0.5);
        border-radius: 16px;
        padding: 30px;
        text-align: center;
    }

    .result-average {
        background: linear-gradient(135deg, rgba(245,158,11,0.2), rgba(217,119,6,0.2));
        border: 2px solid rgba(245,158,11,0.5);
        border-radius: 16px;
        padding: 30px;
        text-align: center;
    }

    .result-poor {
        background: linear-gradient(135deg, rgba(239,68,68,0.2), rgba(220,38,38,0.2));
        border: 2px solid rgba(239,68,68,0.5);
        border-radius: 16px;
        padding: 30px;
        text-align: center;
    }

    .result-emoji { font-size: 3rem; }
    .result-text {
        font-size: 1.8rem;
        font-weight: 700;
        margin-top: 10px;
    }

    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 15px;
        padding-bottom: 8px;
        border-bottom: 2px solid rgba(102,126,234,0.3);
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(255,255,255,0.05);
    }

    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 40px !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102,126,234,0.4) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 25px rgba(102,126,234,0.6) !important;
    }

    .stSelectbox > div > div,
    .stNumberInput > div > div > input {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 8px !important;
        color: white !important;
    }

    h1, h2, h3, h4, h5, h6, p, label, span {
        color: #e2e8f0 !important;
    }

    .footer {
        text-align: center;
        color: #64748b;
        padding: 20px;
        font-size: 0.85rem;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# BACKEND: LOAD MODEL
# ============================================================================
@st.cache_resource
def load_model():
    """Load the trained model, scaler, and encoders from pickle file."""
    model_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'best_model.pkl')
    if not os.path.exists(model_path):
        return None
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    return model_data


def standardize_board(val):
    """Standardize board names to match training data."""
    val_upper = str(val).upper().strip()
    if 'CBSE' in val_upper or 'C.B.S.E' in val_upper:
        return 'CBSE'
    elif 'ICSE' in val_upper or 'I.C.S.E' in val_upper or 'ISC' in val_upper:
        return 'ICSE'
    elif 'BSEB' in val_upper or 'B.S.E.B' in val_upper or 'BIHAR' in val_upper:
        return 'BSEB'
    else:
        return 'OTHER'


def predict_performance(model_data, inputs):
    """Run prediction using the loaded model."""
    model = model_data['model']
    scaler = model_data['scaler']
    le_dict = model_data['label_encoders']
    feature_cols = model_data['feature_columns']

    # Build feature vector
    gpa_vals = [inputs['gpa1'], inputs['gpa2'], inputs['gpa3'],
                inputs['gpa4'], inputs['gpa5'], inputs['gpa6']]
    avg_gpa = np.mean(gpa_vals)
    extra_vals = [inputs['olympiads'], inputs['tech_projects'], inputs['tech_quiz'],
                  inputs['engg_coaching'], inputs['ntse'], inputs['miscellany']]
    total_extra = sum(extra_vals)
    avg_school = (inputs['marks_10'] + inputs['marks_12']) / 2
    gpa_trend = inputs['gpa6'] - inputs['gpa1']

    # Encode categoricals
    branch_enc = le_dict['Branch'].transform([inputs['branch']])[0]
    gender_enc = le_dict['Gender'].transform([inputs['gender']])[0]
    board10_enc = le_dict['Board[10th]'].transform([standardize_board(inputs['board_10'])])[0]
    board12_enc = le_dict['Board[12th]'].transform([standardize_board(inputs['board_12'])])[0]
    cat_enc = le_dict['Category'].transform([inputs['category']])[0]

    feature_values = [
        branch_enc, inputs['marks_10'], inputs['marks_12'], gender_enc,
        board10_enc, board12_enc, cat_enc, inputs['gpa1'], inputs['rank'],
        inputs['norm_rank'], inputs['current_back'], inputs['ever_back'],
        inputs['gpa2'], inputs['gpa3'], inputs['gpa4'], inputs['gpa5'],
        inputs['gpa6'], inputs['olympiads'], inputs['tech_projects'],
        inputs['tech_quiz'], inputs['engg_coaching'], inputs['ntse'],
        inputs['miscellany'], avg_gpa, total_extra, avg_school, gpa_trend
    ]

    X = np.array(feature_values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0] if hasattr(model, 'predict_proba') else None

    result = le_dict['Performance'].inverse_transform([prediction])[0]
    return result, proba


# ============================================================================
# FRONTEND: UI LAYOUT
# ============================================================================
def main():
    # Hero Header
    st.markdown('<p class="hero-title">🎓 Student Performance Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">AI-Powered Academic Performance Analysis & Prediction System</p>',
                unsafe_allow_html=True)

    # Load model
    model_data = load_model()

    if model_data is None:
        st.error("⚠️ Model not found! Please run `notebook/student_performance_ml.py` first to train and save the model.")
        st.info("Run: `python notebook/student_performance_ml.py`")
        return

    # Sidebar Navigation
    st.sidebar.markdown("## 🧭 Navigation")
    page = st.sidebar.radio("", ["🔮 Predict Performance", "📊 Data Explorer", "ℹ️ About"],
                            label_visibility="collapsed")

    if page == "🔮 Predict Performance":
        render_prediction_page(model_data)
    elif page == "📊 Data Explorer":
        render_explorer_page()
    else:
        render_about_page()

    # Footer
    st.markdown('<div class="footer">Built with ❤️ | Student Performance Analysis Project | 2026</div>',
                unsafe_allow_html=True)


def render_prediction_page(model_data):
    """Render the prediction input form and results."""
    st.markdown('<div class="section-header">📝 Enter Student Details</div>', unsafe_allow_html=True)

    le_dict = model_data['label_encoders']
    branches = list(le_dict['Branch'].classes_)
    categories = list(le_dict['Category'].classes_)

    # Input Form
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("**🏫 Academic Background**")
        branch = st.selectbox("Branch", branches)
        gender = st.selectbox("Gender", ["Male", "Female"])
        category = st.selectbox("Category", categories)
        board_10 = st.selectbox("Board (10th)", ["CBSE", "ICSE", "STATE","BSEB", "OTHER"])
        board_12 = st.selectbox("Board (12th)", ["CBSE", "ICSE", "STATE","BSEB", "OTHER"])
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("**📊 Marks & Rank**")
        marks_10 = st.number_input("10th Marks (%)", 30.0, 100.0, 80.0, 0.5)
        marks_12 = st.number_input("12th Marks (%)", 30.0, 100.0, 75.0, 0.5)
        rank = st.number_input("Entrance Rank", 1000, 280000, 30000, 500)
        norm_rank = st.number_input("Normalized Rank", 0.5, 100.0, 10.0, 0.5)
        current_back = st.number_input("Current Backlogs", 0, 10, 0)
        ever_back = st.number_input("Total Backlogs (Ever)", 0, 20, 0)
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("**📈 Semester GPAs**")
        gpa1 = st.number_input("GPA Semester 1", 4.0, 10.0, 7.0, 0.1)
        gpa2 = st.number_input("GPA Semester 2", 4.0, 10.0, 7.0, 0.1)
        gpa3 = st.number_input("GPA Semester 3", 4.0, 10.0, 7.0, 0.1)
        gpa4 = st.number_input("GPA Semester 4", 4.0, 10.0, 7.0, 0.1)
        gpa5 = st.number_input("GPA Semester 5", 4.0, 10.0, 7.0, 0.1)
        gpa6 = st.number_input("GPA Semester 6", 4.0, 10.0, 7.0, 0.1)
        st.markdown('</div>', unsafe_allow_html=True)

    # Extracurriculars
    st.markdown('<div class="section-header">🏆 Extracurricular Activities</div>', unsafe_allow_html=True)
    ec1, ec2, ec3, ec4, ec5, ec6 = st.columns(6)
    olympiads = ec1.number_input("Olympiads", 0, 10, 2)
    tech_projects = ec2.number_input("Tech Projects", 0, 10, 2)
    tech_quiz = ec3.number_input("Tech Quiz", 0, 10, 1)
    engg_coaching = ec4.number_input("Engg Coaching", 0, 10, 2)
    ntse = ec5.number_input("NTSE Scholarships", 0, 10, 0)
    miscellany = ec6.number_input("Misc Events", 0, 10, 0)

    st.markdown("---")

    # Predict Button
    if st.button("🚀 Predict Performance"):
        inputs = {
            'branch': branch, 'gender': gender, 'category': category,
            'board_10': board_10, 'board_12': board_12,
            'marks_10': marks_10, 'marks_12': marks_12,
            'rank': rank, 'norm_rank': norm_rank,
            'current_back': current_back, 'ever_back': ever_back,
            'gpa1': gpa1, 'gpa2': gpa2, 'gpa3': gpa3,
            'gpa4': gpa4, 'gpa5': gpa5, 'gpa6': gpa6,
            'olympiads': olympiads, 'tech_projects': tech_projects,
            'tech_quiz': tech_quiz, 'engg_coaching': engg_coaching,
            'ntse': ntse, 'miscellany': miscellany,
        }

        result, proba = predict_performance(model_data, inputs)

        # Result Display
        emoji_map = {'Excellent': '🌟', 'Good': '👍', 'Average': '📚'}
        color_map = {'Excellent': '#10b981', 'Good': '#3b82f6', 'Average': '#f59e0b'}
        css_class = f"result-{result.lower()}"

        st.markdown("---")
        st.markdown('<div class="section-header">🎯 Prediction Result</div>', unsafe_allow_html=True)

        r1, r2 = st.columns([1, 2])
        with r1:
            st.markdown(f"""
            <div class="{css_class}">
                <div class="result-emoji">{emoji_map.get(result, '📊')}</div>
                <div class="result-text" style="color: {color_map.get(result, '#fff')}">{result}</div>
                <p style="color: #a0aec0; margin-top: 8px;">Predicted Performance Category</p>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            if proba is not None:
                target_names = model_data['target_names']
                fig = go.Figure(go.Bar(
                    x=[p * 100 for p in proba],
                    y=target_names,
                    orientation='h',
                    marker=dict(
                        color=['#f59e0b', '#3b82f6', '#10b981'][:len(target_names)],
                        line=dict(width=0)
                    ),
                    text=[f"{p*100:.1f}%" for p in proba],
                    textposition='auto',
                    textfont=dict(color='white', size=14)
                ))
                fig.update_layout(
                    title=dict(text="Prediction Confidence", font=dict(size=16, color='#e2e8f0')),
                    xaxis=dict(title="Probability (%)", color='#a0aec0', gridcolor='rgba(255,255,255,0.05)'),
                    yaxis=dict(color='#a0aec0'),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    height=300, margin=dict(l=20, r=20, t=50, b=30)
                )
                st.plotly_chart(fig, use_container_width=True)

        # GPA Trend Chart
        st.markdown('<div class="section-header">📈 GPA Trend Analysis</div>', unsafe_allow_html=True)
        gpas = [gpa1, gpa2, gpa3, gpa4, gpa5, gpa6]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=[f"Sem {i+1}" for i in range(6)], y=gpas,
            mode='lines+markers+text', text=[f"{g:.1f}" for g in gpas],
            textposition='top center', textfont=dict(color='#e2e8f0'),
            line=dict(color='#667eea', width=3),
            marker=dict(size=10, color='#764ba2', line=dict(width=2, color='#667eea'))
        ))
        fig2.update_layout(
            xaxis=dict(color='#a0aec0', gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(title="GPA", color='#a0aec0', range=[4, 10], gridcolor='rgba(255,255,255,0.05)'),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            height=300, margin=dict(l=20, r=20, t=20, b=30)
        )
        st.plotly_chart(fig2, use_container_width=True)


def render_explorer_page():
    """Render the data exploration page."""
    st.markdown('<div class="section-header">📊 Dataset Explorer</div>', unsafe_allow_html=True)

    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'Student_Performance.csv')
    if not os.path.exists(data_path):
        st.error("Dataset not found!")
        return

    df = pd.read_csv(data_path)
    df = df.dropna(how='all').dropna(subset=['Branch'])

    # Quick Stats
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📋 Total Records", len(df))
    c2.metric("📊 Features", len(df.columns))
    c3.metric("📈 Avg CGPA", f"{df['CGPA'].mean():.2f}")
    c4.metric("🏆 Max CGPA", f"{df['CGPA'].max():.2f}")

    # Data Table
    st.markdown("### 📄 Raw Data (First 50 rows)")
    st.dataframe(df.head(50), use_container_width=True, height=400)

    # Branch Distribution
    st.markdown("### 🏫 Branch Distribution")
    fig = px.pie(df, names='Branch', color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(color='#e2e8f0'))
    st.plotly_chart(fig, use_container_width=True)

    # CGPA Distribution
    st.markdown("### 📈 CGPA Distribution")
    fig2 = px.histogram(df, x='CGPA', nbins=25, color_discrete_sequence=['#667eea'])
    fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                       font=dict(color='#e2e8f0'),
                       xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                       yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
    st.plotly_chart(fig2, use_container_width=True)


def render_about_page():
    """Render the about page."""
    st.markdown('<div class="section-header">ℹ️ About This Project</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card">
        <h3 style="color: #667eea !important;">🎓 Student Performance Analysis & Prediction</h3>
        <p>This project uses Machine Learning to analyze and predict student academic performance
        based on various features including academic scores, entrance rank, semester GPAs,
        and extracurricular activities.</p>

        <h4 style="color: #764ba2 !important;">🔬 ML Models Used</h4>
        <ul>
            <li>Logistic Regression</li>
            <li>Random Forest Classifier (Tuned with GridSearchCV)</li>
            <li>Support Vector Machine (SVM)</li>
            <li>K-Nearest Neighbors (KNN)</li>
            <li>XGBoost Classifier</li>
            <li>Gradient Boosting Classifier</li>
        </ul>

        <h4 style="color: #764ba2 !important;">📊 Performance Categories</h4>
        <ul>
            <li>🌟 <b>Excellent</b> — CGPA ≥ 8.0</li>
            <li>👍 <b>Good</b> — CGPA ≥ 7.0</li>
            <li>📚 <b>Average</b> — CGPA < 7.0</li>
        </ul>

        <h4 style="color: #764ba2 !important;">🛠️ Tech Stack</h4>
        <p>Python • Scikit-learn • XGBoost • Pandas • NumPy • Streamlit • Plotly</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
