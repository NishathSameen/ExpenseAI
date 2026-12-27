import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ml_pipeline import train_categorizer, categorize_transactions, detect_anomalies
from sample_data import generate_sample_statement

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="ExpenseAI | Categorizer & Anomaly Detector",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-card {
        background-color: #1E2130;
        border: 1px solid #2E344E;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
    }
    .stDownloadButton button {
        width: 100%;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Cache Model Loading
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    return train_categorizer()

model = load_model()

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.title("💳 ExpenseAI Settings")
st.sidebar.markdown("Upload your raw UPI / bank statement CSV or explore with demo data.")

data_source = st.sidebar.radio(
    "Choose Data Source",
    ["Use Sample UPI Statement", "Upload My Own CSV"]
)

uploaded_file = None
if data_source == "Upload My Own CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV Statement", type=["csv"])
    st.sidebar.info("Expected columns: **Date**, **Description**, **Amount** (auto-mapped below if names differ).")

sensitivity = st.sidebar.slider(
    "Anomaly Sensitivity (%)",
    min_value=2,
    max_value=20,
    value=7,
    step=1,
    help="Controls the expected proportion of unusual spending spikes for the Isolation Forest."
) / 100.0

# ---------------------------------------------------------
# Load & Standardize Data
# ---------------------------------------------------------
raw_df = None
if data_source == "Use Sample UPI Statement":
    raw_df = generate_sample_statement(80)
elif uploaded_file is not None:
    try:
        temp_df = pd.read_csv(uploaded_file)
        st.sidebar.subheader("Map Your CSV Columns")
        cols = list(temp_df.columns)
        date_col = st.sidebar.selectbox("Date Column", cols, index=0)
        desc_col = st.sidebar.selectbox("Description Column", cols, index=min(1, len(cols)-1))
        amt_col = st.sidebar.selectbox("Amount Column", cols, index=min(2, len(cols)-1))
        
        raw_df = pd.DataFrame({
            "Date": pd.to_datetime(temp_df[date_col], errors="coerce").dt.strftime("%Y-%m-%d"),
            "Description": temp_df[desc_col].astype(str),
            "Amount": pd.to_numeric(
                temp_df[amt_col].astype(str).str.replace(r"[^0-9.]", "", regex=True),
                errors="coerce"
            )
        }).dropna(subset=["Amount"])
    except Exception as e:
        st.error(f"Error reading CSV file: {e}")

# ---------------------------------------------------------
# Main Dashboard
# ---------------------------------------------------------
st.title("💳 Personal Expense Categorizer & Anomaly Detector")
st.markdown("Automated **TF-IDF + Random Forest** classification and **Isolation Forest** spending spike detection.")

if raw_df is None or raw_df.empty:
    st.info("👈 Upload a CSV file in the sidebar or switch to **Use Sample UPI Statement** to see the dashboard.")
    st.stop()

# Run ML Pipeline
df = categorize_transactions(raw_df, model)
df = detect_anomalies(df, contamination=sensitivity)
df["Date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.sort_values("Date_dt", ascending=True)

# Top Filter Row
all_categories = ["All"] + sorted(df["Category"].unique().tolist())
selected_cat = st.selectbox("Filter Dashboard by Category", all_categories)
filtered_df = df if selected_cat == "All" else df[df["Category"] == selected_cat]

# KPI Row
total_spend = filtered_df["Amount"].sum()
txn_count = len(filtered_df)
avg_txn = filtered_df["Amount"].mean() if txn_count > 0 else 0
anomalies_df = filtered_df[filtered_df["Anomaly"] == "Anomaly"]
anomaly_count = len(anomalies_df)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Spending", f"₹{total_spend:,.2f}")
col2.metric("Transactions", f"{txn_count}")
col3.metric("Avg. Transaction", f"₹{avg_txn:,.2f}")
col4.metric("Flagged Anomalies", f"{anomaly_count}", delta=f"{(anomaly_count/max(txn_count,1)*100):.1f}% of txns", delta_color="inverse")

st.divider()

# Charts Row 1
c1, c2 = st.columns([1.1, 1.4])

with c1:
    st.subheader("Spending by Category")
    cat_summary = filtered_df.groupby("Category", as_index=False)["Amount"].sum().sort_values("Amount", ascending=False)
    fig_pie = px.pie(
        cat_summary,
        values="Amount",
        names="Category",
        hole=0.48,
        color_discrete_sequence=px.colors.qualitative.Prism
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
    st.plotly_chart(fig_pie, use_container_width=True)

with c2:
    st.subheader("Spending Timeline & Anomaly Spikes")
    fig_scatter = px.scatter(
        filtered_df,
        x="Date_dt",
        y="Amount",
        color="Anomaly",
        size="Amount",
        hover_data=["Description", "Category", "Confidence", "Anomaly_Score"],
        color_discrete_map={"Normal": "#38BDF8", "Anomaly": "#EF4444"},
        labels={"Date_dt": "Date", "Amount": "Amount (₹)"}
    )
    fig_scatter.update_layout(margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fig_scatter, use_container_width=True)

# Charts Row 2
st.subheader("Category Totals Breakdown")
fig_bar = px.bar(
    cat_summary,
    x="Category",
    y="Amount",
    text_auto=".2s",
    color="Category",
    color_discrete_sequence=px.colors.qualitative.Prism,
    labels={"Amount": "Total Spent (₹)"}
)
fig_bar.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
st.plotly_chart(fig_bar, use_container_width=True)

# Anomaly Alert Table
st.subheader("🚨 Flagged Unusual Spending Spikes")
if anomaly_count > 0:
    st.dataframe(
        anomalies_df[["Date", "Description", "Category", "Amount", "Anomaly_Score", "Category_ZScore"]]
        .sort_values("Amount", ascending=False)
        .style.format({"Amount": "₹{:,.2f}", "Anomaly_Score": "{:.1f}%", "Category_ZScore": "{:.2f}"}),
        use_container_width=True,
        hide_index=True
    )
else:
    st.success("No unusual spending spikes detected at the current sensitivity level!")

# Full Ledger + Download
with st.expander("📄 View Full Categorized Transaction Ledger"):
    display_cols = ["Date", "Description", "Clean_Description", "Category", "Confidence", "Amount", "Anomaly"]
    st.dataframe(
        filtered_df[display_cols]
        .sort_values("Date", ascending=False)
        .style.format({"Amount": "₹{:,.2f}", "Confidence": "{:.1f}%"}),
        use_container_width=True,
        hide_index=True
    )

csv_bytes = df[display_cols].to_csv(index=False).encode("utf-8")
st.sidebar.divider()
st.sidebar.download_button(
    label="⬇️ Download Categorized CSV",
    data=csv_bytes,
    file_name="categorized_expenses.csv",
    mime="text/csv"
)
