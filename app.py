import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config for a premium feel
st.set_page_config(
    page_title="EduPro Predictive Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern, premium look (Dark Mode / Glassmorphism)
st.markdown("""
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
        
        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif;
        }
        
        .main {
            background-color: #0d1117;
            color: #c9d1d9;
        }
        
        /* Metric Cards */
        div[data-testid="metric-container"] {
            background-color: rgba(30, 35, 45, 0.7);
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
            transition: transform 0.2s ease-in-out;
        }
        div[data-testid="metric-container"]:hover {
            transform: translateY(-5px);
            box-shadow: 0 8px 15px rgba(0,0,0,0.4);
        }
        
        h1, h2, h3 {
            color: #58a6ff !important;
            font-weight: 600;
        }
        
        .stButton>button {
            background: linear-gradient(90deg, #238636 0%, #2ea043 100%);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 2rem;
            font-weight: 600;
            transition: opacity 0.2s;
        }
        .stButton>button:hover {
            opacity: 0.8;
            color: white;
        }
        
        .premium-header {
            text-align: center;
            padding: 2rem 0;
            background: linear-gradient(90deg, #1f2937 0%, #111827 100%);
            border-radius: 12px;
            margin-bottom: 2rem;
            border: 1px solid #374151;
        }
        .premium-header h1 {
            font-size: 3rem;
            margin-bottom: 0.5rem;
            background: -webkit-linear-gradient(0deg, #3b82f6, #8b5cf6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .premium-header p {
            font-size: 1.2rem;
            color: #9ca3af;
        }
    </style>
""", unsafe_allow_html=True)

# Load data and models
@st.cache_data
def load_data():
    try:
        return pd.read_csv('data/processed_data.csv')
    except Exception as e:
        return None

@st.cache_resource
def load_models():
    try:
        enroll_model = joblib.load('models/enrollment_model.pkl')
        rev_model = joblib.load('models/revenue_model.pkl')
        return enroll_model, rev_model
    except Exception as e:
        return None, None

@st.cache_data
def load_feature_importances():
    try:
        enroll_fi = pd.read_csv('models/enrollment_feature_importance.csv')
        rev_fi = pd.read_csv('models/revenue_feature_importance.csv')
        return enroll_fi, rev_fi
    except Exception as e:
        return None, None
        
df = load_data()
enroll_model, rev_model = load_models()
enroll_fi, rev_fi = load_feature_importances()

# --- Header Section ---
st.markdown("""
<div class="premium-header">
    <h1>EduPro Predictive Intelligence</h1>
    <p>Strategic Course Planning and Revenue Forecasting Dashboard</p>
</div>
""", unsafe_allow_html=True)

if df is None or enroll_model is None:
    st.error("Data or Models not found. Please run the data generation and model training scripts first.")
    st.stop()

# --- Sidebar Configuration ---
st.sidebar.markdown("### ⚙️ Simulator Configuration")
st.sidebar.markdown("Adjust parameters to forecast future demand.")

# User Inputs
st.sidebar.subheader("Course Details")
c_category = st.sidebar.selectbox("Category", df['CourseCategory'].unique())
c_type = st.sidebar.selectbox("Course Type", df['CourseType'].unique())
c_level = st.sidebar.selectbox("Course Level", df['CourseLevel'].unique())
c_price = st.sidebar.slider("Price ($)", min_value=0.0, max_value=500.0, value=99.99, step=1.0)
c_duration = st.sidebar.slider("Duration (Hours)", min_value=1, max_value=100, value=20)
c_rating = st.sidebar.slider("Course Rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1)

st.sidebar.subheader("Instructor Details")
t_experience = st.sidebar.slider("Instructor Experience (Years)", min_value=1, max_value=30, value=5)
t_rating = st.sidebar.slider("Instructor Rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1)
t_expertise = st.sidebar.selectbox("Instructor Expertise", df['Expertise'].unique(), index=list(df['Expertise'].unique()).index(c_category) if c_category in df['Expertise'].unique() else 0)

# Calculate derived features for prediction
expertise_match = 1 if c_category == t_expertise else 0
# Use median values for past metrics for a generic new course, or based on category
past_enrollment = df[df['CourseCategory'] == c_category]['PastEnrollmentCount'].median()
past_revenue = df[df['CourseCategory'] == c_category]['PastCourseRevenue'].median()
revenue_per_enrollment = past_revenue / past_enrollment if past_enrollment > 0 else c_price

input_data = pd.DataFrame({
    'CourseCategory': [c_category],
    'CourseType': [c_type],
    'CourseLevel': [c_level],
    'CoursePrice': [c_price],
    'CourseDuration': [c_duration],
    'CourseRating': [c_rating],
    'YearsOfExperience': [t_experience],
    'TeacherRating': [t_rating],
    'ExpertiseMatch': [expertise_match],
    'PastEnrollmentCount': [past_enrollment],
    'PastCourseRevenue': [past_revenue],
    'RevenuePerEnrollment': [revenue_per_enrollment]
})

# --- Main Dashboard ---
tab1, tab2, tab3 = st.tabs(["🚀 Demand Predictor", "📊 Feature Explorer", "📈 Category Insights"])

with tab1:
    st.markdown("### Forecast Results")
    st.markdown("Based on the simulator configuration, here are the AI-driven predictions for your course.")
    
    # Prediction
    pred_enrollment = max(0, int(enroll_model.predict(input_data)[0]))
    pred_revenue = max(0, float(rev_model.predict(input_data)[0]))
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Predicted Enrollments", value=f"{pred_enrollment:,}")
    with col2:
        st.metric(label="Predicted Revenue", value=f"${pred_revenue:,.2f}")
    with col3:
        roi = (pred_revenue / c_price) if c_price > 0 else 0
        st.metric(label="Expected ROI Index", value=f"{roi:.1f}x")
        
    st.markdown("---")
    st.markdown("### Scenario Analysis")
    st.markdown("See how price changes affect predicted enrollments and revenue.")
    
    # Generate price curve
    prices = np.linspace(max(10, c_price - 50), c_price + 50, 10)
    scenario_data = pd.concat([input_data]*10, ignore_index=True)
    scenario_data['CoursePrice'] = prices
    
    scenario_enrollments = np.maximum(0, enroll_model.predict(scenario_data))
    scenario_revenues = np.maximum(0, rev_model.predict(scenario_data))
    
    fig, ax1 = plt.subplots(figsize=(10, 4))
    sns.set_style("darkgrid", {"axes.facecolor": "#1e232d", "grid.color": "#374151", "text.color": "#c9d1d9"})
    fig.patch.set_facecolor('#0d1117')
    ax1.set_facecolor('#1e232d')
    ax1.tick_params(colors='#c9d1d9')
    ax1.xaxis.label.set_color('#c9d1d9')
    ax1.yaxis.label.set_color('#c9d1d9')
    ax1.title.set_color('#c9d1d9')

    ax2 = ax1.twinx()
    ax2.tick_params(colors='#c9d1d9')
    ax2.yaxis.label.set_color('#c9d1d9')

    ax1.plot(prices, scenario_enrollments, 'b-', label='Enrollments', marker='o')
    ax2.plot(prices, scenario_revenues, 'g-', label='Revenue', marker='s')

    ax1.set_xlabel('Course Price ($)')
    ax1.set_ylabel('Predicted Enrollments', color='b')
    ax2.set_ylabel('Predicted Revenue ($)', color='g')
    plt.title('Price Sensitivity Analysis')
    
    st.pyplot(fig)

with tab2:
    st.markdown("### Feature Importance Explorer")
    st.markdown("Discover which factors are most critical for driving enrollments and revenue according to the Random Forest / Gradient Boosting models.")
    
    if enroll_fi is not None and rev_fi is not None:
        col_fi1, col_fi2 = st.columns(2)
        
        with col_fi1:
            st.markdown("#### Demand (Enrollment) Drivers")
            fig_e, ax_e = plt.subplots(figsize=(8, 6))
            fig_e.patch.set_facecolor('#0d1117')
            ax_e.set_facecolor('#1e232d')
            ax_e.tick_params(colors='#c9d1d9')
            sns.barplot(data=enroll_fi.head(10), x='Importance', y='Feature', palette='viridis', ax=ax_e)
            ax_e.set_xlabel('Importance Score', color='#c9d1d9')
            ax_e.set_ylabel('')
            st.pyplot(fig_e)
            
        with col_fi2:
            st.markdown("#### Revenue Drivers")
            fig_r, ax_r = plt.subplots(figsize=(8, 6))
            fig_r.patch.set_facecolor('#0d1117')
            ax_r.set_facecolor('#1e232d')
            ax_r.tick_params(colors='#c9d1d9')
            sns.barplot(data=rev_fi.head(10), x='Importance', y='Feature', palette='magma', ax=ax_r)
            ax_r.set_xlabel('Importance Score', color='#c9d1d9')
            ax_r.set_ylabel('')
            st.pyplot(fig_r)

with tab3:
    st.markdown("### Category-Level Demand Comparison")
    st.markdown("Historical performance across different course categories.")
    
    cat_agg = df.groupby('CourseCategory').agg({
        'EnrollmentCount': 'sum',
        'CourseRevenue': 'sum',
        'CourseID': 'count'
    }).reset_index()
    
    cat_agg['AvgRevenuePerCourse'] = cat_agg['CourseRevenue'] / cat_agg['CourseID']
    
    col_c1, col_c2 = st.columns(2)
    
    with col_c1:
        fig_cat_e, ax_cat_e = plt.subplots(figsize=(8, 5))
        fig_cat_e.patch.set_facecolor('#0d1117')
        ax_cat_e.set_facecolor('#1e232d')
        ax_cat_e.tick_params(colors='#c9d1d9')
        sns.barplot(data=cat_agg.sort_values('EnrollmentCount', ascending=False), x='EnrollmentCount', y='CourseCategory', palette='Blues_r', ax=ax_cat_e)
        ax_cat_e.set_xlabel('Total Enrollments', color='#c9d1d9')
        ax_cat_e.set_ylabel('')
        st.pyplot(fig_cat_e)
        
    with col_c2:
        fig_cat_r, ax_cat_r = plt.subplots(figsize=(8, 5))
        fig_cat_r.patch.set_facecolor('#0d1117')
        ax_cat_r.set_facecolor('#1e232d')
        ax_cat_r.tick_params(colors='#c9d1d9')
        sns.barplot(data=cat_agg.sort_values('CourseRevenue', ascending=False), x='CourseRevenue', y='CourseCategory', palette='Greens_r', ax=ax_cat_r)
        ax_cat_r.set_xlabel('Total Revenue ($)', color='#c9d1d9')
        ax_cat_r.set_ylabel('')
        st.pyplot(fig_cat_r)
        
    st.markdown("### Summary Statistics")
    st.dataframe(cat_agg.rename(columns={
        'CourseCategory': 'Category',
        'CourseID': 'Total Courses',
        'EnrollmentCount': 'Total Enrollments',
        'CourseRevenue': 'Total Revenue',
        'AvgRevenuePerCourse': 'Avg Revenue / Course'
    }).style.format({
        'Total Enrollments': '{:,.0f}',
        'Total Revenue': '${:,.2f}',
        'Avg Revenue / Course': '${:,.2f}'
    }))
