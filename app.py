import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import base64

st.set_page_config(page_title="AI Data Classification | DecodeLabs", page_icon="🚀", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #e6edf3; }
    h1, h2, h3, h4, h5, h6, p, span, div, label, li, td, th { color: #e6edf3 !important; }
    .main-header { background: linear-gradient(90deg, #1a1a2e, #16213e, #0f3460); padding: 25px; border-radius: 12px; color: #ffffff; text-align: center; margin-bottom: 30px; box-shadow: 0 4px 15px rgba(0, 150, 255, 0.15); border: 1px solid #1f3460; }
    .main-header h1 { color: #ffffff !important; font-size: 2.2rem; }
    .main-header p { color: #58a6ff !important; }
    .sub-header { background: linear-gradient(90deg, #0d2137, #0a1929); padding: 12px; border-radius: 8px; color: #58a6ff; text-align: center; margin-bottom: 20px; border: 1px solid #1f3460; }
    .card { background-color: #161b22; border-radius: 10px; padding: 20px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4); margin-bottom: 20px; border: 1px solid #30363d; }
    .metric-card { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%); border-radius: 10px; padding: 18px; color: #ffffff; text-align: center; box-shadow: 0 4px 15px rgba(0, 150, 255, 0.1); margin-bottom: 10px; border: 1px solid #1f3460; }
    .metric-card h3 { color: #58a6ff !important; font-size: 2rem; }
    .metric-card p { color: #8b949e !important; }
    .prediction-result { background: linear-gradient(135deg, #0d2137 0%, #162447 50%, #1f4068 100%); border-radius: 12px; padding: 25px; color: #ffffff; text-align: center; box-shadow: 0 4px 20px rgba(0, 150, 255, 0.2); margin-top: 20px; border: 1px solid #1f3460; }
    .prediction-result h3 { color: #58a6ff !important; }
    .prediction-result strong { color: #58a6ff !important; }
    .stButton > button { background: linear-gradient(90deg, #1f4068, #1a1a2e); color: #58a6ff !important; border-radius: 8px; padding: 10px 24px; font-weight: bold; border: 1px solid #1f3460 !important; }
    .stButton > button:hover { background: #0f3460; color: #ffffff !important; border-color: #58a6ff !important; }
    section[data-testid="stSidebar"] { background-color: #0d1117 !important; border-right: 1px solid #30363d !important; }
    section[data-testid="stSidebar"] * { color: #e6edf3 !important; }
    .stDataFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; }
    .stSuccess { background-color: #0d2818 !important; border: 1px solid #238636 !important; border-radius: 8px; color: #3fb950 !important; }
    .stWarning { background-color: #2d1f00 !important; border: 1px solid #9e6a03 !important; border-radius: 8px; color: #d29922 !important; }
    .stError { background-color: #2d0b0b !important; border: 1px solid #da3633 !important; border-radius: 8px; color: #f85149 !important; }
    .info { color: #58a6ff !important; font-weight: bold; }
    .warning { color: #d29922 !important; font-weight: bold; }
    .footer { text-align: center; margin-top: 50px; padding: 20px; color: #484f58 !important; font-size: 14px; border-top: 1px solid #21262d; }
    .footer a { color: #58a6ff !important; }
</style>
""", unsafe_allow_html=True)

def generate_sample_dataset():
    np.random.seed(42)
    n_samples = 200
    age = np.random.randint(18, 65, n_samples)
    income = np.random.randint(20000, 120000, n_samples)
    education_years = np.random.randint(8, 22, n_samples)
    credit_score = np.random.randint(300, 850, n_samples)
    risk_score = (age * 0.3 + income * 0.0005 + education_years * 0.2 + credit_score * 0.01) / 100
    loan_approval = (risk_score > 1.5).astype(int)
    return pd.DataFrame({'Age': age, 'Income': income, 'Education_Years': education_years, 'Credit_Score': credit_score, 'Loan_Approval': loan_approval})

def preprocess_data(df, target_column):
    data = df.copy()
    data = data.fillna(data.median(numeric_only=True))
    le = LabelEncoder()
    for column in data.select_dtypes(include=['object']).columns:
        data[column] = le.fit_transform(data[column])
    X = data.drop(target_column, axis=1)
    y = data[target_column]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return pd.DataFrame(X_scaled, columns=X.columns), y, scaler

def train_and_evaluate(X_train, X_test, y_train, y_test, algorithms):
    results = {}
    for name, model in algorithms.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {'model': model, 'accuracy': accuracy_score(y_test, y_pred), 'confusion_matrix': confusion_matrix(y_test, y_pred), 'classification_report': classification_report(y_test, y_pred, output_dict=True)}
    return results

def plot_confusion_matrix(cm, classes, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#161b22'); ax.set_facecolor('#161b22')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, ax=ax, linewidths=0.5, linecolor='#30363d')
    ax.set_xlabel('Predicted', color='#c9d1d9'); ax.set_ylabel('True', color='#c9d1d9'); ax.set_title(title, color='#58a6ff'); ax.tick_params(colors='#c9d1d9')
    return fig

def main():
    if 'dataset' not in st.session_state: st.session_state.dataset = None
    if 'results' not in st.session_state: st.session_state.results = None
    if 'preprocessed' not in st.session_state: st.session_state.preprocessed = False

    st.markdown("""<div class="main-header"><h1>🚀 AI Data Classification | DecodeLabs</h1><p>Project 2: Data Classification Using AI</p></div>""", unsafe_allow_html=True)
    st.sidebar.markdown("""<div class="sub-header"><h3>Navigation</h3></div>""", unsafe_allow_html=True)
    menu = st.sidebar.radio("Go to", ["🏠 Home", "📊 Data Upload", "🔍 Exploration", "⚙️ Preprocessing", "🤖 Training", "📈 Evaluation", "🔮 Predictions"], index=0)

    if menu == "🏠 Home":
        st.markdown("""<div class="card"><h2>Welcome to AI Data Classification! 🚀</h2><p>Step into the role of an AI Engineer at DecodeLabs. This app guides you through Supervised Learning.</p><br><p class="info">👉 Follow the sidebar to proceed step by step.</p></div>""", unsafe_allow_html=True)
    elif menu == "📊 Data Upload":
        if st.button("Generate Sample Dataset"): st.session_state.dataset = generate_sample_dataset(); st.success("✅ Dataset generated!")
        if st.session_state.dataset is not None: st.dataframe(st.session_state.dataset.head(10))
    elif menu == "🔍 Exploration":
        if st.session_state.dataset is None: return st.warning("Upload data first!")
        df = st.session_state.dataset
        col1, col2 = st.columns(2)
        with col1: st.markdown(f'<div class="metric-card"><h3>{df.shape[0]}</h3><p>Rows</p></div>', unsafe_allow_html=True)
        with col2: st.markdown(f'<div class="metric-card"><h3>{df.shape[1]}</h3><p>Columns</p></div>', unsafe_allow_html=True)
        st.dataframe(df.describe())
    elif menu == "⚙️ Preprocessing":
        if st.session_state.dataset is None: return st.warning("Upload data first!")
        target = st.selectbox("Target", st.session_state.dataset.columns)
        if st.button("Preprocess"):
            X, y, scaler = preprocess_data(st.session_state.dataset, target)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
            st.session_state.X_train, st.session_state.X_test, st.session_state.y_train, st.session_state.y_test = X_tr, X_te, y_tr, y_te
            st.session_state.target, st.session_state.scaler, st.session_state.preprocessed = target, scaler, True
            st.success("✅ Preprocessed!")
    elif menu == "🤖 Training":
        if not st.session_state.preprocessed: return st.warning("Preprocess first!")
        algos = {"KNN": KNeighborsClassifier(n_neighbors=5), "Logistic Regression": LogisticRegression(max_iter=1000)}
        if st.button("Train Models"):
            st.session_state.results = train_and_evaluate(st.session_state.X_train, st.session_state.X_test, st.session_state.y_train, st.session_state.y_test, algos)
            st.success("✅ Trained!")
    elif menu == "📈 Evaluation":
        if not st.session_state.results: return st.warning("Train first!")
        for name, res in st.session_state.results.items():
            st.markdown(f'<div class="metric-card"><h3>{res["accuracy"]:.4f}</h3><p>{name}</p></div>', unsafe_allow_html=True)
            st.pyplot(plot_confusion_matrix(res['confusion_matrix'], [str(c) for c in np.unique(st.session_state.y_test)], name))
    elif menu == "🔮 Predictions":
        if not st.session_state.results: return st.warning("Train first!")
        inputs = {f: st.number_input(f, value=0.0) for f in st.session_state.X_train.columns}
        if st.button("Predict"):
            scaled = st.session_state.scaler.transform(pd.DataFrame([inputs]))
            pred = list(st.session_state.results.values())[0]['model'].predict(scaled)[0]
            st.markdown(f'<div class="prediction-result"><h3>Prediction</h3><p><strong>Value:</strong> {pred}</p></div>', unsafe_allow_html=True)
    
    st.markdown("""<div class="footer"><p>© 2024 DecodeLabs | AI Training Program</p><p>GREATER LUCKNOW, INDIA</p></div>""", unsafe_allow_html=True)

if __name__ == "__main__": main()