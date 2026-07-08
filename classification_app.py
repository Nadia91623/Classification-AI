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

# Set page configuration
st.set_page_config(
    page_title="AI Data Classification | DecodeLabs",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark theme CSS
st.markdown("""
<style>
    /* ===== GLOBAL DARK THEME ===== */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }

    /* ===== HEADERS ===== */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
    }

    p, span, div, label, li, td, th {
        color: #e6edf3 !important;
    }

    /* ===== MAIN HEADER ===== */
    .main-header {
        background: linear-gradient(90deg, #1a1a2e, #16213e, #0f3460);
        padding: 25px;
        border-radius: 12px;
        color: #ffffff;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 4px 15px rgba(0, 150, 255, 0.15);
        border: 1px solid #1f3460;
    }
    .main-header h1 {
        color: #ffffff !important;
        font-size: 2.2rem;
        margin-bottom: 5px;
    }
    .main-header p {
        color: #58a6ff !important;
        font-size: 1.1rem;
    }

    /* ===== SUB HEADER ===== */
    .sub-header {
        background: linear-gradient(90deg, #0d2137, #0a1929);
        padding: 12px;
        border-radius: 8px;
        color: #58a6ff;
        text-align: center;
        margin-bottom: 20px;
        border: 1px solid #1f3460;
    }
    .sub-header h3 {
        color: #58a6ff !important;
        margin: 0;
    }

    /* ===== CARD ===== */
    .card {
        background-color: #161b22;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
        margin-bottom: 20px;
        border: 1px solid #30363d;
    }
    .card h2, .card h3, .card h4 {
        color: #ffffff !important;
    }
    .card p, .card li, .card span {
        color: #c9d1d9 !important;
    }

    /* ===== METRIC CARD ===== */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 10px;
        padding: 18px;
        color: #ffffff;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 150, 255, 0.1);
        margin-bottom: 10px;
        border: 1px solid #1f3460;
    }
    .metric-card h3 {
        color: #58a6ff !important;
        font-size: 2rem;
        margin-bottom: 5px;
    }
    .metric-card p {
        color: #8b949e !important;
        font-size: 0.95rem;
    }

    /* ===== PREDICTION RESULT ===== */
    .prediction-result {
        background: linear-gradient(135deg, #0d2137 0%, #162447 50%, #1f4068 100%);
        border-radius: 12px;
        padding: 25px;
        color: #ffffff;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 150, 255, 0.2);
        margin-top: 20px;
        border: 1px solid #1f3460;
    }
    .prediction-result h3 {
        color: #58a6ff !important;
        font-size: 1.5rem;
        margin-bottom: 15px;
    }
    .prediction-result p {
        color: #e6edf3 !important;
        font-size: 1.1rem;
    }
    .prediction-result strong {
        color: #58a6ff !important;
    }

    /* ===== BUTTONS ===== */
    .stButton > button {
        background: linear-gradient(90deg, #1f4068, #1a1a2e);
        color: #58a6ff !important;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        border: 1px solid #1f3460 !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #1a1a2e, #0f3460);
        border-color: #58a6ff !important;
        box-shadow: 0 6px 18px rgba(0, 150, 255, 0.2);
        color: #ffffff !important;
    }

    /* ===== SIDEBAR ===== */
    section[data-testid="stSidebar"] {
        background-color: #0d1117 !important;
        border-right: 1px solid #30363d !important;
    }
    section[data-testid="stSidebar"] * {
        color: #e6edf3 !important;
    }
    section[data-testid="stSidebar"] .stRadio > label > div > span {
        color: #c9d1d9 !important;
    }
    section[data-testid="stSidebar"] .stRadio > label {
        color: #c9d1d9 !important;
        background-color: #161b22;
        border-radius: 6px;
        padding: 8px 12px;
        margin-bottom: 4px;
        border: 1px solid transparent;
        transition: all 0.2s ease;
    }
    section[data-testid="stSidebar"] .stRadio > label:hover {
        border-color: #1f3460;
        background-color: #1a1f29;
    }

    /* ===== TABS ===== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #0d1117;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        background-color: #161b22;
        color: #8b949e !important;
        font-weight: bold;
        border: 1px solid #30363d;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0f3460 !important;
        color: #58a6ff !important;
        border-color: #1f3460 !important;
    }

    /* ===== DATAFRAMES ===== */
    .stDataFrame {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
    }
    .stDataFrame table {
        background-color: #161b22 !important;
        color: #e6edf3 !important;
    }
    .stDataFrame th {
        background-color: #0d1117 !important;
        color: #58a6ff !important;
        border-bottom: 1px solid #30363d !important;
    }
    .stDataFrame td {
        background-color: #161b22 !important;
        color: #c9d1d9 !important;
        border-bottom: 1px solid #21262d !important;
    }
    .stDataFrame tr:hover td {
        background-color: #1a1f29 !important;
    }

    /* ===== SELECTBOX / SLIDER / INPUT ===== */
    .stSelectbox > div > div {
        background-color: #161b22 !important;
        color: #e6edf3 !important;
        border-color: #30363d !important;
    }
    .stSlider > div > div > div {
        background-color: #0f3460 !important;
    }
    .stNumberInput > div > div > div > input {
        background-color: #161b22 !important;
        color: #e6edf3 !important;
        border-color: #30363d !important;
    }
    .stCheckbox > label {
        color: #c9d1d9 !important;
    }

    /* ===== SUCCESS / WARNING / ERROR / INFO ===== */
    .stSuccess {
        background-color: #0d2818 !important;
        border: 1px solid #238636 !important;
        border-radius: 8px;
        color: #3fb950 !important;
    }
    .stWarning {
        background-color: #2d1f00 !important;
        border: 1px solid #9e6a03 !important;
        border-radius: 8px;
        color: #d29922 !important;
    }
    .stError {
        background-color: #2d0b0b !important;
        border: 1px solid #da3633 !important;
        border-radius: 8px;
        color: #f85149 !important;
    }
    .stInfo {
        background-color: #0d2137 !important;
        border: 1px solid #1f6feb !important;
        border-radius: 8px;
        color: #58a6ff !important;
    }

    /* ===== COLOR CLASSES ===== */
    .success { color: #3fb950 !important; font-weight: bold; }
    .warning { color: #d29922 !important; font-weight: bold; }
    .error  { color: #f85149 !important; font-weight: bold; }
    .info   { color: #58a6ff !important; font-weight: bold; }

    /* ===== SPINNER ===== */
    .stSpinner > div {
        border-top-color: #58a6ff !important;
    }

    /* ===== MATPLOTLIB FIGURE ===== */
    .stPlotlyChart, .stMatplotlib {
        background-color: #161b22;
        border-radius: 8px;
        border: 1px solid #30363d;
        padding: 10px;
    }

    /* ===== FOOTER ===== */
    .footer {
        text-align: center;
        margin-top: 50px;
        padding: 20px;
        color: #484f58 !important;
        font-size: 14px;
        border-top: 1px solid #21262d;
    }
    .footer a {
        color: #58a6ff !important;
        text-decoration: none;
    }
    .footer a:hover {
        text-decoration: underline;
    }

    /* ===== RADIO IN MAIN AREA ===== */
    .stRadio > label > div > span {
        color: #c9d1d9 !important;
    }
    .stRadio > label {
        color: #c9d1d9 !important;
    }

    /* ===== FILE UPLOADER ===== */
    .stFileUploader > div > div {
        background-color: #161b22 !important;
        border: 2px dashed #30363d !important;
        border-radius: 8px;
    }
    .stFileUploader > div > div > span {
        color: #8b949e !important;
    }

    /* ===== CHECKBOX ===== */
    .stCheckbox > label > div > div {
        background-color: #161b22 !important;
        border-color: #30363d !important;
    }
</style>
""", unsafe_allow_html=True)


# ===== FUNCTION: Generate Sample Dataset =====
def generate_sample_dataset():
    np.random.seed(42)
    n_samples = 200
    age = np.random.randint(18, 65, n_samples)
    income = np.random.randint(20000, 120000, n_samples)
    education_years = np.random.randint(8, 22, n_samples)
    credit_score = np.random.randint(300, 850, n_samples)
    risk_score = (age * 0.3 + income * 0.0005 + education_years * 0.2 + credit_score * 0.01) / 100
    loan_approval = (risk_score > 1.5).astype(int)
    df = pd.DataFrame({
        'Age': age,
        'Income': income,
        'Education_Years': education_years,
        'Credit_Score': credit_score,
        'Loan_Approval': loan_approval
    })
    return df


# ===== FUNCTION: Preprocess Data =====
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
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    return X_scaled, y, scaler


# ===== FUNCTION: Train and Evaluate =====
def train_and_evaluate(X_train, X_test, y_train, y_test, algorithms):
    results = {}
    for name, model in algorithms.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'classification_report': report,
            'predictions': y_pred
        }
    return results


# ===== FUNCTION: Plot Confusion Matrix =====
def plot_confusion_matrix(cm, classes, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#161b22')
    ax.set_facecolor('#161b22')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=ax,
                linewidths=0.5, linecolor='#30363d')
    ax.set_xlabel('Predicted labels', color='#c9d1d9')
    ax.set_ylabel('True labels', color='#c9d1d9')
    ax.set_title(title, color='#58a6ff', fontsize=14)
    ax.tick_params(colors='#c9d1d9')
    return fig


# ===== FUNCTION: Plot Feature Importance =====
def plot_feature_importance(model, X_train, title):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')
        bars = ax.bar(range(X_train.shape[1]), importances[indices], align='center', color='#1f6feb')
        ax.set_xticks(range(X_train.shape[1]))
        ax.set_xticklabels(X_train.columns[indices], rotation=90, color='#c9d1d9')
        ax.set_title(title, color='#58a6ff', fontsize=14)
        ax.tick_params(colors='#c9d1d9')
        ax.spines['bottom'].set_color('#30363d')
        ax.spines['left'].set_color('#30363d')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        return fig
    return None


# ===== FUNCTION: Download CSV =====
def download_csv(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="dataset.csv" style="display:inline-block;background:linear-gradient(90deg,#1f4068,#1a1a2e);color:#58a6ff;padding:10px 24px;border-radius:8px;font-weight:bold;border:1px solid #1f3460;text-decoration:none;">⬇ Download Dataset as CSV</a>'
    return href


# ===== MAIN FUNCTION =====
def main():
    # Initialize session state
    if 'dataset' not in st.session_state:
        st.session_state.dataset = None
    if 'results' not in st.session_state:
        st.session_state.results = None
    if 'preprocessed' not in st.session_state:
        st.session_state.preprocessed = False

    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🚀 AI Data Classification | DecodeLabs</h1>
        <p>Project 2: Data Classification Using AI</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar Navigation
    st.sidebar.markdown("""
    <div class="sub-header">
        <h3>Navigation</h3>
    </div>
    """, unsafe_allow_html=True)

    menu = st.sidebar.radio(
        "Go to",
        ["🏠 Home", "📊 Data Upload", "🔍 Data Exploration", "⚙️ Data Preprocessing",
         "🤖 Model Training", "📈 Model Evaluation", "🔮 Predictions"],
        index=0
    )

    # ==================== HOME ====================
    if menu == "🏠 Home":
        st.markdown("""
        <div class="card">
            <h2>Welcome to AI Data Classification Project! 🚀</h2>
            <p>This application will guide you through the complete process of building a classification model using AI.</p>
            <br>
            <h3>Project Overview</h3>
            <p>The goal of this project is to build a basic classification model using a small dataset. You'll learn how to:</p>
            <ul>
                <li>Load and understand a dataset</li>
                <li>Split data into training and testing sets</li>
                <li>Apply simple classification algorithms</li>
                <li>Evaluate model performance</li>
            </ul>
            <br>
            <h3>How to Use This App</h3>
            <ol>
                <li>Upload your own dataset or use the sample dataset provided</li>
                <li>Explore the data to understand its structure and characteristics</li>
                <li>Preprocess the data to prepare it for modeling</li>
                <li>Train different classification algorithms</li>
                <li>Evaluate the models and compare their performance</li>
                <li>Make predictions on new data</li>
            </ol>
            <br>
            <p class="info">👉 Follow the navigation menu on the left to proceed step by step.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <h3>About DecodeLabs</h3>
            <p>DecodeLabs is a technology company focused on AI and machine learning solutions. This project is part of the Artificial Intelligence training program designed to help you develop practical skills in AI engineering.</p>
            <br>
            <p>For more information, visit <a href="https://www.decodelabs.tech" target="_blank">www.decodelabs.tech</a></p>
        </div>
        """, unsafe_allow_html=True)

    # ==================== DATA UPLOAD ====================
    elif menu == "📊 Data Upload":
        st.markdown("""
        <div class="sub-header">
            <h3>Step 1: Data Upload</h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <p>Upload your dataset in CSV format or use the sample dataset provided. The dataset should have a clear target variable for classification.</p>
            <br>
            <p class="warning">⚠️ Note: If you upload your own dataset, make sure it has a clear target variable (the column you want to predict).</p>
        </div>
        """, unsafe_allow_html=True)

        upload_option = st.radio(
            "Choose an option:",
            ["Use Sample Dataset", "Upload Your Own Dataset"],
            index=0
        )

        if upload_option == "Use Sample Dataset":
            st.markdown("""
            <div class="card">
                <h3>Sample Dataset: Loan Approval Prediction</h3>
                <p>This sample dataset contains information about loan applicants and whether their loan was approved or not.</p>
                <br>
                <p><strong style="color:#58a6ff;">Features:</strong> Age, Income, Education Years, Credit Score</p>
                <p><strong style="color:#58a6ff;">Target:</strong> Loan Approval (0 = Not Approved, 1 = Approved)</p>
            </div>
            """, unsafe_allow_html=True)

            if st.button("Generate Sample Dataset", key="generate"):
                st.session_state.dataset = generate_sample_dataset()
                st.session_state.preprocessed = False
                st.session_state.results = None
                st.success("✅ Sample dataset generated successfully!")

        else:
            st.markdown("""
            <div class="card">
                <h3>Upload Your Dataset</h3>
                <p>Upload a CSV file with your dataset. The file should have a header row with column names.</p>
            </div>
            """, unsafe_allow_html=True)

            uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

            if uploaded_file is not None:
                try:
                    st.session_state.dataset = pd.read_csv(uploaded_file)
                    st.session_state.preprocessed = False
                    st.session_state.results = None
                    st.success("✅ Dataset uploaded successfully!")
                except Exception as e:
                    st.error(f"❌ Error uploading file: {str(e)}")

        if st.session_state.dataset is not None:
            st.markdown("""
            <div class="card">
                <h3>Dataset Preview</h3>
            </div>
            """, unsafe_allow_html=True)

            st.dataframe(st.session_state.dataset.head(10))
            st.markdown(download_csv(st.session_state.dataset), unsafe_allow_html=True)

    # ==================== DATA EXPLORATION ====================
    elif menu == "🔍 Data Exploration":
        if st.session_state.dataset is None:
            st.warning("⚠️ Please upload a dataset first!")
            return

        st.markdown("""
        <div class="sub-header">
            <h3>Step 2: Data Exploration</h3>
        </div>
        """, unsafe_allow_html=True)

        df = st.session_state.dataset

        st.markdown("""
        <div class="card">
            <h3>Dataset Information</h3>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{df.shape[0]}</h3>
                <p>Rows (Samples)</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{df.shape[1]}</h3>
                <p>Columns (Features + Target)</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <h3>Data Types</h3>
        </div>
        """, unsafe_allow_html=True)
        st.dataframe(df.dtypes.to_frame().reset_index().rename(columns={'index': 'Column', 0: 'Data Type'}))

        st.markdown("""
        <div class="card">
            <h3>Statistical Summary</h3>
        </div>
        """, unsafe_allow_html=True)
        st.dataframe(df.describe())

        st.markdown("""
        <div class="card">
            <h3>Missing Values</h3>
        </div>
        """, unsafe_allow_html=True)
        missing_values = df.isnull().sum()
        if missing_values.sum() == 0:
            st.success("✅ No missing values found in the dataset!")
        else:
            st.dataframe(missing_values.to_frame().reset_index().rename(columns={'index': 'Column', 0: 'Missing Values'}))

        st.markdown("""
        <div class="card">
            <h3>Target Variable Distribution</h3>
            <p>Select the target variable for classification:</p>
        </div>
        """, unsafe_allow_html=True)

        target_column = st.selectbox("Target Variable", df.columns)

        if st.button("Show Distribution", key="distribution"):
            fig, ax = plt.subplots(figsize=(10, 6))
            fig.patch.set_facecolor('#161b22')
            ax.set_facecolor('#161b22')
            if df[target_column].nunique() <= 10:
                sns.countplot(x=target_column, data=df, ax=ax, palette='cool')
                ax.set_title(f"Distribution of {target_column}", color='#58a6ff', fontsize=14)
            else:
                sns.histplot(x=target_column, data=df, ax=ax, kde=True, color='#1f6feb')
                ax.set_title(f"Distribution of {target_column}", color='#58a6ff', fontsize=14)
            ax.tick_params(colors='#c9d1d9')
            ax.xaxis.label.set_color('#c9d1d9')
            ax.yaxis.label.set_color('#c9d1d9')
            for spine in ax.spines.values():
                spine.set_color('#30363d')
            plt.tight_layout()
            st.pyplot(fig)

    # ==================== DATA PREPROCESSING ====================
    elif menu == "⚙️ Data Preprocessing":
        if st.session_state.dataset is None:
            st.warning("⚠️ Please upload a dataset first!")
            return

        st.markdown("""
        <div class="sub-header">
            <h3>Step 3: Data Preprocessing</h3>
        </div>
        """, unsafe_allow_html=True)

        df = st.session_state.dataset

        st.markdown("""
        <div class="card">
            <p>Data preprocessing is a crucial step in the machine learning pipeline. It involves cleaning and transforming the raw data into a format suitable for modeling.</p>
            <br>
            <h4>Steps included:</h4>
            <ul>
                <li>Handling missing values</li>
                <li>Encoding categorical variables</li>
                <li>Scaling numerical features</li>
                <li>Splitting data into training and testing sets</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        target_column = st.selectbox("Select Target Variable", df.columns, key="preprocess_target")
        test_size = st.slider("Test Set Size (%)", 10, 40, 20, 5) / 100
        random_state = st.number_input("Random State (for reproducibility)", value=42)

        if st.button("Preprocess Data", key="preprocess"):
            with st.spinner("⏳ Preprocessing data..."):
                try:
                    X, y, scaler = preprocess_data(df, target_column)
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=random_state
                    )
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_train = y_train
                    st.session_state.y_test = y_test
                    st.session_state.target_column = target_column
                    st.session_state.scaler = scaler
                    st.session_state.preprocessed = True
                    st.session_state.results = None
                    st.success("✅ Data preprocessed successfully!")
                except Exception as e:
                    st.error(f"❌ Error preprocessing data: {str(e)}")

        if st.session_state.preprocessed:
            st.markdown("""
            <div class="card">
                <h3>Preprocessing Results</h3>
            </div>
            """, unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{len(st.session_state.X_train)}</h3>
                    <p>Training Samples</p>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{len(st.session_state.X_test)}</h3>
                    <p>Testing Samples</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div class="card">
                <h3>Training Data (Preprocessed)</h3>
            </div>
            """, unsafe_allow_html=True)
            st.dataframe(st.session_state.X_train.head())

    # ==================== MODEL TRAINING ====================
    elif menu == "🤖 Model Training":
        if not st.session_state.preprocessed:
            st.warning("⚠️ Please preprocess the data first!")
            return

        st.markdown("""
        <div class="sub-header">
            <h3>Step 4: Model Training</h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <p>Select the classification algorithms you want to train and compare. Each algorithm has its own strengths and weaknesses.</p>
            <br>
            <h4>Available Algorithms:</h4>
            <ul>
                <li><strong style="color:#58a6ff;">Decision Tree:</strong> Simple, interpretable, but can overfit</li>
                <li><strong style="color:#58a6ff;">K-Nearest Neighbors:</strong> Instance-based, simple but computationally expensive</li>
                <li><strong style="color:#58a6ff;">Logistic Regression:</strong> Simple, fast, but assumes linear relationship</li>
                <li><strong style="color:#58a6ff;">Support Vector Machine:</strong> Effective in high-dimensional spaces</li>
                <li><strong style="color:#58a6ff;">Random Forest:</strong> Ensemble method, reduces overfitting</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        algorithms = {}
        if st.checkbox("Decision Tree", value=True):
            max_depth = st.slider("Max Depth (Decision Tree)", 2, 20, 5, 1, key="dt_depth")
            algorithms["Decision Tree"] = DecisionTreeClassifier(max_depth=max_depth, random_state=42)

        if st.checkbox("K-Nearest Neighbors", value=True):
            n_neighbors = st.slider("Number of Neighbors (KNN)", 1, 20, 5, 1, key="knn_neighbors")
            algorithms["K-Nearest Neighbors"] = KNeighborsClassifier(n_neighbors=n_neighbors)

        if st.checkbox("Logistic Regression", value=True):
            C = st.slider("Regularization Parameter (Logistic Regression)", 0.01, 10.0, 1.0, 0.01, key="lr_c")
            algorithms["Logistic Regression"] = LogisticRegression(C=C, max_iter=1000, random_state=42)

        if st.checkbox("Support Vector Machine", value=False):
            C = st.slider("Regularization Parameter (SVM)", 0.01, 10.0, 1.0, 0.01, key="svm_c")
            algorithms["Support Vector Machine"] = SVC(C=C, random_state=42)

        if st.checkbox("Random Forest", value=True):
            n_estimators = st.slider("Number of Trees (Random Forest)", 10, 100, 50, 5, key="rf_trees")
            max_depth = st.slider("Max Depth (Random Forest)", 2, 20, 5, 1, key="rf_depth")
            algorithms["Random Forest"] = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)

        if st.button("Train Models", key="train"):
            if not algorithms:
                st.warning("⚠️ Please select at least one algorithm!")
                return
            with st.spinner("⏳ Training models..."):
                try:
                    results = train_and_evaluate(
                        st.session_state.X_train,
                        st.session_state.X_test,
                        st.session_state.y_train,
                        st.session_state.y_test,
                        algorithms
                    )
                    st.session_state.results = results
                    st.success("✅ Models trained successfully!")
                except Exception as e:
                    st.error(f"❌ Error training models: {str(e)}")

    # ==================== MODEL EVALUATION ====================
    elif menu == "📈 Model Evaluation":
        if st.session_state.results is None:
            st.warning("⚠️ Please train models first!")
            return

        st.markdown("""
        <div class="sub-header">
            <h3>Step 5: Model Evaluation</h3>
        </div>
        """, unsafe_allow_html=True)

        results = st.session_state.results

        st.markdown("""
        <div class="card">
            <h3>Model Accuracy Comparison</h3>
        </div>
        """, unsafe_allow_html=True)

        accuracy_data = {name: result['accuracy'] for name, result in results.items()}
        accuracy_df = pd.DataFrame(list(accuracy_data.items()), columns=['Model', 'Accuracy'])
        accuracy_df = accuracy_df.sort_values('Accuracy', ascending=False)

        cols = st.columns(len(results))
        for i, (name, result) in enumerate(results.items()):
            with cols[i]:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{result['accuracy']:.4f}</h3>
                    <p>{name}</p>
                </div>
                """, unsafe_allow_html=True)

        # Plot accuracy comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')
        bars = sns.barplot(x='Model', y='Accuracy', data=accuracy_df, ax=ax, palette='cool')
        ax.set_ylim(0, 1.1)
        ax.set_title('Model Accuracy Comparison', color='#58a6ff', fontsize=14)
        ax.tick_params(colors='#c9d1d9')
        ax.xaxis.label.set_color('#c9d1d9')
        ax.yaxis.label.set_color('#c9d1d9')
        plt.xticks(rotation=45, color='#c9d1d9')
        plt.yticks(color='#c9d1d9')
        for spine in ax.spines.values():
            spine.set_color('#30363d')
        # Add value labels on bars
        for bar in bars.patches:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{height:.3f}', ha='center', va='bottom', color='#58a6ff', fontsize=11, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("""
        <div class="card">
            <h3>Detailed Model Evaluation</h3>
            <p>Select a model to view detailed evaluation metrics:</p>
        </div>
        """, unsafe_allow_html=True)

        selected_model = st.selectbox("Select Model", list(results.keys()))

        if selected_model:
            result = results[selected_model]

            st.markdown("""
            <div class="card">
                <h4>Confusion Matrix</h4>
            </div>
            """, unsafe_allow_html=True)

            class_names = [str(c) for c in np.unique(st.session_state.y_test)]
            cm_fig = plot_confusion_matrix(result['confusion_matrix'], class_names, f"Confusion Matrix - {selected_model}")
            st.pyplot(cm_fig)

            st.markdown("""
            <div class="card">
                <h4>Classification Report</h4>
            </div>
            """, unsafe_allow_html=True)

            report_data = []
            for class_name, metrics in result['classification_report'].items():
                if class_name in ['accuracy', 'macro avg', 'weighted avg']:
                    continue
                report_data.append({
                    'Class': class_name,
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1-score'],
                    'Support': metrics['support']
                })

            report_df = pd.DataFrame(report_data)
            st.dataframe(report_df)

            feature_importance_fig = plot_feature_importance(
                result['model'],
                st.session_state.X_train,
                f"Feature Importance - {selected_model}"
            )

            if feature_importance_fig:
                st.markdown("""
                <div class="card">
                    <h4>Feature Importance</h4>
                </div>
                """, unsafe_allow_html=True)
                st.pyplot(feature_importance_fig)

    # ==================== PREDICTIONS ====================
    elif menu == "🔮 Predictions":
        if st.session_state.results is None:
            st.warning("⚠️ Please train models first!")
            return

        st.markdown("""
        <div class="sub-header">
            <h3>Step 6: Make Predictions</h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <p>Use the trained models to make predictions on new data. Enter the feature values below and select a model to see the prediction.</p>
        </div>
        """, unsafe_allow_html=True)

        selected_model = st.selectbox("Select Model for Prediction", list(st.session_state.results.keys()))
        feature_names = st.session_state.X_train.columns.tolist()

        st.markdown("""
        <div class="card">
            <h4>Enter Feature Values</h4>
        </div>
        """, unsafe_allow_html=True)

        input_values = {}
        for feature in feature_names:
            if feature in st.session_state.dataset.columns:
                min_val = st.session_state.dataset[feature].min()
                max_val = st.session_state.dataset[feature].max()
                if st.session_state.dataset[feature].dtype in ['int64', 'int32']:
                    input_values[feature] = st.number_input(
                        feature,
                        value=int((min_val + max_val) / 2),
                        min_value=int(min_val),
                        max_value=int(max_val)
                    )
                else:
                    input_values[feature] = st.number_input(
                        feature,
                        value=float((min_val + max_val) / 2),
                        min_value=float(min_val),
                        max_value=float(max_val)
                    )
            else:
                input_values[feature] = st.number_input(feature, value=0.0)

        if st.button("Make Prediction", key="predict"):
            try:
                input_df = pd.DataFrame([input_values])
                input_scaled = st.session_state.scaler.transform(input_df)
                input_scaled = pd.DataFrame(input_scaled, columns=feature_names)

                model = st.session_state.results[selected_model]['model']
                prediction = model.predict(input_scaled)[0]
                prediction_proba = model.predict_proba(input_scaled)[0] if hasattr(model, 'predict_proba') else None

                target_column = st.session_state.target_column
                st.markdown(f"""
                <div class="prediction-result">
                    <h3>🔮 Prediction Result</h3>
                    <p><strong>Model:</strong> {selected_model}</p>
                    <p><strong>Target Variable:</strong> {target_column}</p>
                    <p><strong>Predicted Value:</strong> {prediction}</p>
                </div>
                """, unsafe_allow_html=True)

                if prediction_proba is not None:
                    st.markdown("""
                    <div class="card">
                        <h4>Prediction Probabilities</h4>
                    </div>
                    """, unsafe_allow_html=True)

                    class_names = model.classes_
                    proba_df = pd.DataFrame({
                        'Class': class_names,
                        'Probability': prediction_proba
                    })

                    fig, ax = plt.subplots(figsize=(8, 5))
                    fig.patch.set_facecolor('#161b22')
                    ax.set_facecolor('#161b22')
                    bars = sns.barplot(x='Class', y='Probability', data=proba_df, ax=ax, palette='cool')
                    ax.set_ylim(0, 1.1)
                    ax.set_title('Prediction Probabilities', color='#58a6ff', fontsize=14)
                    ax.tick_params(colors='#c9d1d9')
                    ax.xaxis.label.set_color('#c9d1d9')
                    ax.yaxis.label.set_color('#c9d1d9')
                    plt.xticks(color='#c9d1d9')
                    plt.yticks(color='#c9d1d9')
                    for spine in ax.spines.values():
                        spine.set_color('#30363d')
                    for bar in bars.patches:
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                                f'{height:.3f}', ha='center', va='bottom', color='#58a6ff', fontsize=11, fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig)

                    st.dataframe(proba_df)

            except Exception as e:
                st.error(f"❌ Error making prediction: {str(e)}")

    # ===== FOOTER =====
    st.markdown("""
    <div class="footer">
        <p>© 2026 DecodeLabs | Artificial Intelligence Training Program</p>
        <p>📞 +91 89330 06408 &nbsp;|&nbsp; ✉ decodelabs.tech@gmail.com</p>
        <p>🌎 <a href="https://www.decodelabs.tech" target="_blank">www.decodelabs.tech</a> &nbsp;|&nbsp; 📍 GREATER LUCKNOW, INDIA</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()