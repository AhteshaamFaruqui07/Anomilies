import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import glob
import warnings
import streamlit as st  # <--- THIS IS THE CRITICAL LINE YOU WERE MISSING

# ==========================================
# CONFIGURATION
# ==========================================
sns.set_theme(style="whitegrid")
warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="Aadhaar Enrolment Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 1. DATA LOADING (AUTO-DETECT VERSION)
# ==========================================
@st.cache_data
def load_data(uploaded_file=None):
    print("Scanning for CSV files...")
    
    dfs = []
    
    # 1. Handle File Input
    if uploaded_file is not None:
        # User uploaded a file
        # --- THE FIX: sep=None forces Pandas to "sniff" the delimiter ---
        # It will check if it's a pipe, comma, tab, or semicolon automatically.
        try:
            df = pd.read_csv(uploaded_file, sep=None, engine='python', on_bad_lines='skip')
            dfs.append(df)
        except Exception as e:
            st.error(f"Error reading uploaded file: {e}")
            return None
    else:
        # Scan local folder
        # Note: Fixed spelling to 'enrolment' to match your file exactly if needed
        files = glob.glob("api_data_aadhar_enrolment*.csv") 
        if not files:
            files = glob.glob("*.csv")
            
        if not files:
            st.error("Error: No CSV files found. Please check filenames/path.")
            return None

        for file in files:
            try:
                # --- THE FIX: sep=None forces Pandas to "sniff" the delimiter ---
                df = pd.read_csv(file, sep=None, engine='python', on_bad_lines='skip')
                dfs.append(df)
            except Exception as e:
                print(f"Skipping {file}: {e}")
                pass

    if not dfs:
        return None

    # Combine files
    df = pd.concat(dfs, ignore_index=True)

    # --- CLEANING STEPS ---
    
    # 1. Check for the "One Giant Column" error
    if len(df.columns) == 1:
        st.error("⚠️ Warning: The file was read as a single column. This usually means the separator (Pipe | or Comma ,) was not detected.")
        st.write("Attempting to fix using standard pipe separator...")
        
        # Fallback: Try forcing Pipe Separator manually
        try:
            df = pd.read_csv(uploaded_file if uploaded_file else files[0], sep='|', on_bad_lines='skip', low_memory=False)
        except:
            # Fallback 2: Try Comma
            try:
                uploaded_file.seek(0) if uploaded_file else None
                df = pd.read_csv(uploaded_file if uploaded_file else files[0], sep=',', on_bad_lines='skip', low_memory=False)
            except:
                return None

    # 2. Standardize Headers (Lowercase & Strip)
    df.columns = [c.strip().lower() for c in df.columns]
    
    # 3. Print columns for Debugging
    print(f"DEBUG: Columns found -> {list(df.columns)}")

    # 4. Dynamic Renaming (Fixes variations like 'Date' vs 'date')
    column_mapping = {
        'date': 'date',
        'state': 'state',
        'district': 'district',
        'pincode': 'pincode',
        'age_0_5': 'age_0_5',
        'age_5_17': 'age_5_17',
        'age_18_greater': 'age_18_greater'
    }
    
    df.rename(columns={k: column_mapping.get(k, k) for k in df.columns}, inplace=True)

    # 5. Check Required Columns
    required_cols = ['date', 'state', 'age_0_5', 'age_5_17', 'age_18_greater']
    missing_cols = [c for c in required_cols if c not in df.columns]
    
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}. Found: {list(df.columns)}")
        # This usually triggers if the delimiter detection failed completely.
        return None

    # 6. Convert Dates
    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')

    # 7. Numeric Conversion
    for col in ['age_0_5', 'age_5_17', 'age_18_greater']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        else:
            df[col] = 0

    # 8. Total Column
    df['total_enrolments'] = df['age_0_5'] + df['age_5_17'] + df['age_18_greater']
    
    # 9. Filtering
    df = df.dropna(subset=['date'])
    df = df[df['total_enrolments'] > 0]

    print(f"Data Cleaned. Final Shape: {df.shape}")
    return df

# ==========================================
# UI: SIDEBAR
# ==========================================
st.sidebar.header("Upload Controls")
uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File (Optional)", 
    type=['csv'],
    help="If left empty, the app will scan the folder for 'api_data_aadhar_enrolment_*.csv'"
)

if st.sidebar.button("Refresh Data"):
    st.cache_data.clear()

# ==========================================
# MAIN APP LOGIC
# ==========================================
st.title("🔍 Aadhaar Enrolment Anomaly Detector")
st.markdown("""
This dashboard detects system anomalies, demographic errors, and volume trends 
from raw Aadhaar enrolment data.
""")

df = load_data(uploaded_file)

if df is not None:
    # Pre-calculate Stats (Runs once per session)
    infants = df[df['age_0_5'] > (0.5 * df['total_enrolments'])]
    geo_errors = df[df['state'].str.contains('Madhya Pradesh') & df['district'].str.contains('Mumbai', case=False)]
    
    demo_totals = df[['age_0_5', 'age_5_17', 'age_18_greater']].sum()
    state_stats = df.groupby('state')['total_enrolments'].sum().sort_values(ascending=False).head(15)
    daily_volume = df.groupby('date')['total_enrolments'].sum().reset_index()

    # Display KPIs
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Date Range", f"{daily_volume['date'].min().date()} to {daily_volume['date'].max().date()}")
    c3.metric("Infant Anomalies", f"{len(infants)}", delta_color="inverse")

    st.markdown("---")

    # ==========================================
    # TABS FOR BETTER ORGANIZATION
    # ==========================================
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Temporal Trend", "👥 Demographics", "🏛️ State Ranking", "⚠️ Anomaly Report"])

    # --- TAB 1: TEMPORAL TREND ---
    with tab1:
        st.subheader("Daily Enrolment Volume Trend")
        fig, ax = plt.subplots(figsize=(14, 6))
        sns.lineplot(data=daily_volume, x='date', y='total_enrolments', ax=ax, color='#1f77b4', linewidth=2)
        
        # Highlight Max Spike
        if not daily_volume.empty:
            max_idx = daily_volume['total_enrolments'].idxmax()
            max_date = daily_volume.loc[max_idx]
            ax.scatter(max_date['date'], max_date['total_enrolments'], color='red', s=100, zorder=5, label='Peak Volume')
            ax.legend()

        plt.title('System Volume Over Time (Detects Spikes & Blackouts)', fontsize=15)
        plt.xlabel('Date')
        plt.ylabel('Total Enrolments')
        plt.xticks(rotation=45)
        plt.grid(True, linestyle='--', alpha=0.5)
        st.pyplot(fig)

    # --- TAB 2: DEMOGRAPHICS ---
    with tab2:
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.subheader("Demographic Distribution")
            labels = ['Age 0-5 (Infants)', 'Age 5-17 (Students)', 'Age 18+ (Adults)']
            colors = ['#ff9999', '#66b3ff', '#99ff99']
            explode = (0.1, 0, 0)

            fig, ax = plt.subplots(figsize=(8, 8))
            ax.pie(demo_totals, 
                    labels=labels, 
                    colors=colors, 
                    autopct='%1.1f%%', 
                    startangle=140, 
                    explode=explode,
                    wedgeprops={'edgecolor': 'black', 'linewidth': 1})
            ax.set_title('Overall Age Group Distribution', fontsize=15)
            st.pyplot(fig)

        with col_b:
            st.info("💡 **Analysis Tip:** If Red slice (Infants) is > 20%, it indicates a likely Data Entry Age-Default Error (UI Issue).")

    # --- TAB 3: STATE RANKING ---
    with tab3:
        st.subheader("Top 15 States by Enrolment")
        
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.barplot(x=state_stats.values, y=state_stats.index, palette="viridis", ax=ax)
        
        # Add labels
        for i, v in enumerate(state_stats.values):
            ax.text(v + max(state_stats.values)*0.01, i, f'{int(v):,}', color='black', va='center')

        plt.title('State-wise Performance', fontsize=15)
        plt.xlabel('Total Enrolments')
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        st.pyplot(fig)

    # --- TAB 4: ANOMALY REPORT ---
    with tab4:
        st.subheader("Anomaly Detection Report")
        
        # Infant Surge Report
        with st.expander("🚨 Anomaly 1: Suspicious Infant Surge (>50%)"):
            if not infants.empty:
                st.write(f"Found **{len(infants)}** records where Infants exceed 50% of total enrolments.")
                st.dataframe(
                    infants[['date', 'state', 'district', 'age_0_5', 'total_enrolments']].head(10),
                    use_container_width=True
                )
            else:
                st.success("✅ No major infant surges detected.")

        # Geo Error Report
        with st.expander("🗺️ Anomaly 2: Geo-Tagging Errors (Mumbai in MP)"):
            if not geo_errors.empty:
                st.write(f"Found **{len(geo_errors)}** records with incorrect State mapping.")
                st.dataframe(
                    geo_errors[['date', 'state', 'district', 'pincode']],
                    use_container_width=True
                )
            else:
                st.success("✅ No geo-tagging errors found.")

else:
    st.error("❌ No data found. Please upload a CSV file or ensure data files are in the folder.")