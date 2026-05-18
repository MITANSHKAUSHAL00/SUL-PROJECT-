import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Student Outlier Analysis",
    page_icon="🎓",
    layout="wide"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>

.stApp {
    background-color: #0d1117;
    color: white;
}

.main-title {
    font-size: 42px;
    font-weight: bold;
    color: #7fffd4;
}

.sub-title {
    color: #9aa4b2;
    margin-bottom: 30px;
}

.metric-card {
    background: #161b22;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #30363d;
}

.metric-value {
    font-size: 30px;
    font-weight: bold;
    color: #7fffd4;
}

.metric-label {
    color: #9aa4b2;
    font-size: 14px;
}

.section-header {
    font-size: 24px;
    font-weight: bold;
    color: #7fffd4;
    margin-top: 30px;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA GENERATION (ORIGINAL DATASET)
# ─────────────────────────────────────────────
@st.cache_data
def generate_student_data(n=300, seed=42):

    np.random.seed(seed)

    n_main = int(n * 0.88)
    n_out = n - n_main

    math = np.clip(np.random.normal(68, 13, n_main), 0, 100)
    reading = np.clip(math + np.random.normal(3, 8, n_main), 0, 100)
    writing = np.clip(reading + np.random.normal(-2, 7, n_main), 0, 100)
    study = np.clip(np.random.normal(5.5, 2.0, n_main), 0, 14)
    attend = np.clip(np.random.normal(82, 9, n_main), 40, 100)

    o_math = np.concatenate([
        np.random.uniform(0, 25, n_out // 2),
        np.random.uniform(95, 100, n_out - n_out // 2)
    ])

    o_reading = np.clip(
        o_math + np.random.normal(0, 15, n_out),
        0,
        100
    )

    o_writing = np.clip(
        o_reading + np.random.normal(0, 12, n_out),
        0,
        100
    )

    o_study = np.random.uniform(0, 14, n_out)

    o_attend = np.random.uniform(40, 100, n_out)

    gender = np.random.choice(
        ['Male', 'Female'],
        n
    )

    lunch = np.random.choice(
        ['Standard', 'Free/Reduced'],
        n
    )

    prep = np.random.choice(
        ['None', 'Completed'],
        n
    )

    df = pd.DataFrame({

        'Math_Score':
            np.round(np.concatenate([math, o_math]), 1),

        'Reading_Score':
            np.round(np.concatenate([reading, o_reading]), 1),

        'Writing_Score':
            np.round(np.concatenate([writing, o_writing]), 1),

        'Study_Hours':
            np.round(np.concatenate([study, o_study]), 1),

        'Attendance':
            np.round(np.concatenate([attend, o_attend]), 1),

        'Gender':
            gender,

        'Lunch_Type':
            lunch,

        'Test_Prep':
            prep
    })

    df['Average_Score'] = df[
        ['Math_Score', 'Reading_Score', 'Writing_Score']
    ].mean(axis=1).round(1)

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)

# Load Dataset
df = generate_student_data()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown(
    '<div class="main-title">🎓 Student Outlier Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Z-Score Based Outlier Detection and Performance Comparison</div>',
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.header("Settings")

numeric_cols = [
    'Math_Score',
    'Reading_Score',
    'Writing_Score',
    'Study_Hours',
    'Attendance',
    'Average_Score'
]

selected_col = st.sidebar.selectbox(
    "Select Column for Z-Score",
    numeric_cols
)

threshold = st.sidebar.slider(
    "Z-Score Threshold",
    1.0,
    5.0,
    3.0,
    0.1
)

# ─────────────────────────────────────────────
# Z-SCORE DETECTION
# ─────────────────────────────────────────────
df['Z_Score'] = np.abs(
    stats.zscore(df[selected_col])
)

df['Outlier'] = df['Z_Score'] > threshold

outliers = df[df['Outlier']]
clean_df = df[~df['Outlier']]

# ─────────────────────────────────────────────
# TOP METRICS
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{len(df)}</div>
        <div class="metric-label">Total Students</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{len(outliers)}</div>
        <div class="metric-label">Outliers Detected</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{len(clean_df)}</div>
        <div class="metric-label">Clean Records</div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATASET PREVIEW
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">Dataset Preview</div>',
    unsafe_allow_html=True
)

st.dataframe(df.head())

# ─────────────────────────────────────────────
# DISTRIBUTION PLOT
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">Distribution Plot</div>',
    unsafe_allow_html=True
)

fig = px.scatter(
    df,
    x=df.index,
    y=selected_col,
    color=df['Outlier'].map({
        True: 'Outlier',
        False: 'Normal'
    }),
    title=f"{selected_col} Outlier Detection"
)

st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# BOX PLOT
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">Box Plot</div>',
    unsafe_allow_html=True
)

fig2 = px.box(
    df,
    y=selected_col,
    points="all",
    title=f"Box Plot of {selected_col}"
)

st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────
# DETECTED OUTLIERS
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">Detected Outliers</div>',
    unsafe_allow_html=True
)

st.dataframe(outliers)

# ─────────────────────────────────────────────
# METHOD COMPARISON
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">Method Comparison</div>',
    unsafe_allow_html=True
)

# IQR METHOD
Q1 = df[selected_col].quantile(0.25)
Q3 = df[selected_col].quantile(0.75)

IQR = Q3 - Q1

iqr_outliers = df[
    (df[selected_col] < (Q1 - 1.5 * IQR)) |
    (df[selected_col] > (Q3 + 1.5 * IQR))
]

comparison_df = pd.DataFrame({
    'Method': ['Z-Score', 'IQR'],
    'Outliers Detected': [
        len(outliers),
        len(iqr_outliers)
    ]
})

st.table(comparison_df)

# ─────────────────────────────────────────────
# CATEGORY-WISE BREAKDOWN
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">Category-wise Outlier Breakdown</div>',
    unsafe_allow_html=True
)

category_col = st.selectbox(
    "Select Category Column",
    ['Gender', 'Lunch_Type', 'Test_Prep']
)

breakdown = (
    df.groupby(category_col)['Outlier']
    .mean() * 100
).reset_index()

breakdown.columns = [
    category_col,
    'Outlier Percentage'
]

fig3 = px.bar(
    breakdown,
    x=category_col,
    y='Outlier Percentage',
    title="Outlier Percentage by Category",
    text_auto=True
)

st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────────
# MSE & RMSE COMPARISON
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">MSE & RMSE Comparison</div>',
    unsafe_allow_html=True
)

target_col = st.selectbox(
    "Select Target Column",
    numeric_cols,
    index=len(numeric_cols) - 1
)

feature_cols = [
    col for col in numeric_cols
    if col != target_col
]

# WITH OUTLIERS
X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse_with = mean_squared_error(
    y_test,
    y_pred
)

rmse_with = np.sqrt(mse_with)

# WITHOUT OUTLIERS
X_clean = clean_df[feature_cols]
y_clean = clean_df[target_col]

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_clean,
    y_clean,
    test_size=0.2,
    random_state=42
)

model2 = LinearRegression()

model2.fit(X_train2, y_train2)

y_pred2 = model2.predict(X_test2)

mse_without = mean_squared_error(
    y_test2,
    y_pred2
)

rmse_without = np.sqrt(mse_without)

# RESULTS TABLE
result_df = pd.DataFrame({
    'Condition': [
        'With Outliers',
        'Without Outliers'
    ],
    'MSE': [
        round(mse_with, 4),
        round(mse_without, 4)
    ],
    'RMSE': [
        round(rmse_with, 4),
        round(rmse_without, 4)
    ]
})

st.table(result_df)

# ─────────────────────────────────────────────
# COMPARISON GRAPH
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">Performance Comparison Graph</div>',
    unsafe_allow_html=True
)

fig4 = go.Figure()

fig4.add_trace(go.Bar(
    x=['With Outliers', 'Without Outliers'],
    y=[mse_with, mse_without],
    name='MSE'
))

fig4.add_trace(go.Bar(
    x=['With Outliers', 'Without Outliers'],
    y=[rmse_with, rmse_without],
    name='RMSE'
))

fig4.update_layout(
    barmode='group',
    title='MSE and RMSE Comparison'
)

st.plotly_chart(fig4, use_container_width=True)

# ─────────────────────────────────────────────
# FINAL CONCLUSION
# ─────────────────────────────────────────────
st.markdown(
    '<div class="section-header">Final Conclusion</div>',
    unsafe_allow_html=True
)

if rmse_without < rmse_with:

    st.success(
        f"After removing outliers, RMSE decreased "
        f"from {round(rmse_with,2)} to "
        f"{round(rmse_without,2)} which improved model accuracy."
    )

else:

    st.warning(
        "Outlier removal did not significantly improve the model."
    )

# ─────────────────────────────────────────────
# DOWNLOAD CLEAN DATA
# ─────────────────────────────────────────────
csv = clean_df.to_csv(index=False).encode('utf-8')

st.download_button(
    "Download Clean Dataset",
    csv,
    "clean_dataset.csv",
    "text/csv"
)