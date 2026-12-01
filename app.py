import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve, precision_score, recall_score, f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
import warnings
warnings.filterwarnings("ignore")

# Page config
st.set_page_config(
    page_title="ChurnLens | Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - theme-aware colors (works in both light & dark mode)
st.markdown("""
<style>
    /* Main containers */
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d9488 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.15);
        text-align: center;
    }
    .main-header h1 {
        color: #ffffff !important;
        font-size: 2.4rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #e0f2fe !important;
        font-size: 1.1rem;
        margin: 0.4rem 0 0 0;
        opacity: 0.95;
    }
    
    /* Metric cards */
    .metric-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 1.2rem 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0d9488;
        margin: 0.3rem 0;
    }
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.85;
        font-weight: 500;
    }
    
    /* Section headers */
    .section-title {
        font-size: 1.35rem;
        font-weight: 650;
        margin: 1.2rem 0 0.8rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid #0d9488;
        display: inline-block;
    }
    
    /* Prediction result boxes */
    .pred-high {
        background: linear-gradient(135deg, #7f1d1d 0%, #b91c1c 100%);
        color: #ffffff !important;
        padding: 1.4rem;
        border-radius: 14px;
        text-align: center;
        box-shadow: 0 4px 16px rgba(185,28,28,0.35);
    }
    .pred-medium {
        background: linear-gradient(135deg, #92400e 0%, #d97706 100%);
        color: #ffffff !important;
        padding: 1.4rem;
        border-radius: 14px;
        text-align: center;
        box-shadow: 0 4px 16px rgba(217,119,6,0.35);
    }
    .pred-low {
        background: linear-gradient(135deg, #065f46 0%, #059669 100%);
        color: #ffffff !important;
        padding: 1.4rem;
        border-radius: 14px;
        text-align: center;
        box-shadow: 0 4px 16px rgba(5,150,105,0.35);
    }
    
    /* Info boxes */
    .info-box {
        background: var(--secondary-background-color);
        border-left: 4px solid #0d9488;
        padding: 1rem 1.2rem;
        border-radius: 0 10px 10px 0;
        margin: 0.8rem 0;
    }
    
    /* Sidebar branding */
    .sidebar-brand {
        text-align: center;
        padding: 0.8rem 0 1.2rem 0;
        border-bottom: 1px solid rgba(128,128,128,0.2);
        margin-bottom: 1rem;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
        opacity: 0.7;
        font-size: 0.85rem;
        margin-top: 2rem;
        border-top: 1px solid rgba(128,128,128,0.2);
    }
    
    /* Improve tab visibility */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.6rem 1.2rem;
        font-weight: 500;
    }
    
    /* Dataframe styling */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load the fixed customer_churn.csv dataset"""
    df = pd.read_csv("customer_churn.csv")
    return df


@st.cache_resource
def train_model(df):
    """Train Random Forest pipeline and return model + metrics"""
    data = df.copy()
    
    # Basic cleaning
    data = data.drop(columns=["CustomerID"], errors="ignore")
    data = data.dropna(subset=["Churn"])
    
    # Fill remaining missing values for modeling
    num_cols = ["Age", "Tenure", "MonthlyCharges", "SupportCalls"]
    for col in num_cols:
        if col in data.columns:
            data[col] = data[col].fillna(data[col].median())
    
    cat_cols = ["Gender", "Contract", "InternetService", "Partner", "Dependents", "PaymentMethod"]
    for col in cat_cols:
        if col in data.columns:
            data[col] = data[col].fillna(data[col].mode()[0])
    
    X = data.drop(columns=["Churn"])
    y = data["Churn"].astype(int)
    
    # Identify column types
    numeric_features = ["Age", "Tenure", "MonthlyCharges", "SupportCalls"]
    categorical_features = [c for c in X.columns if c not in numeric_features]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), categorical_features)
        ]
    )
    
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        ))
    ])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "feature_names": list(X.columns),
        "X_test": X_test
    }
    
    # Feature importance (from the Random Forest inside the pipeline)
    rf = model.named_steps["classifier"]
    # Get feature names after one-hot
    try:
        ohe = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
        cat_feature_names = ohe.get_feature_names_out(categorical_features)
        all_feature_names = numeric_features + list(cat_feature_names)
        importances = rf.feature_importances_
        fi_df = pd.DataFrame({
            "Feature": all_feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False)
    except Exception:
        fi_df = pd.DataFrame({"Feature": ["N/A"], "Importance": [0]})
    
    return model, metrics, fi_df, X_train, y_train


def main():
    # Load data
    df = load_data()
    model, metrics, fi_df, X_train, y_train = train_model(df)
    
    # Sidebar
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-brand">
            <h2 style="margin:0; color:#0d9488;">📊 ChurnLens</h2>
            <p style="margin:0.2rem 0 0 0; font-size:0.85rem; opacity:0.8;">Customer Churn Analytics</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### Navigation")
        st.markdown("""
        Use the tabs above to explore:
        - **Overview** – Key business metrics
        - **Predict a Customer** – Simulate churn risk
        - **Explore Data** – Interactive filtering
        - **Model Insights** – Performance & importance
        - **Data Quality** – Cleaning summary
        """)
        
        st.markdown("---")
        st.markdown("### Dataset Info")
        st.metric("Total Customers", f"{len(df):,}")
        st.metric("Features", len(df.columns) - 1)
        churn_rate = df["Churn"].mean() * 100
        st.metric("Overall Churn Rate", f"{churn_rate:.1f}%")
        
        st.markdown("---")
        st.markdown("""
        <div style="font-size:0.8rem; opacity:0.7; text-align:center;">
            Built with Streamlit + Scikit-learn<br>
            Random Forest Classifier
        </div>
        """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>📊 ChurnLens</h1>
        <p>Customer Churn Analytics & Prediction Dashboard</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Tabs - order: Overview → Predict → Explore → Model Insights → Data Quality
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Overview",
        "🎯 Predict a Customer",
        "🔍 Explore Data",
        "🤖 Model Insights",
        "🧹 Data Quality"
    ])
    
    # ==================== TAB 1: OVERVIEW ====================
    with tab1:
        st.markdown('<div class="section-title">Business Overview</div>', unsafe_allow_html=True)
        
        # KPI metrics
        col1, col2, col3, col4 = st.columns(4)
        
        total_customers = len(df)
        churn_rate = df["Churn"].mean() * 100
        avg_monthly = df["MonthlyCharges"].mean()
        avg_tenure = df["Tenure"].mean()
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Customers</div>
                <div class="metric-value">{total_customers:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Churn Rate</div>
                <div class="metric-value">{churn_rate:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Avg Monthly Charges</div>
                <div class="metric-value">${avg_monthly:.1f}</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Avg Tenure (months)</div>
                <div class="metric-value">{avg_tenure:.1f}</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Charts row
        c1, c2 = st.columns(2)
        
        with c1:
            # Churn distribution
            churn_counts = df["Churn"].value_counts().reset_index()
            churn_counts.columns = ["Churn", "Count"]
            churn_counts["Label"] = churn_counts["Churn"].map({0: "Retained", 1: "Churned"})
            
            fig_pie = px.pie(
                churn_counts, values="Count", names="Label",
                color="Label",
                color_discrete_map={"Retained": "#0d9488", "Churned": "#ef4444"},
                hole=0.45,
                title="Customer Retention vs Churn"
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(
                showlegend=True,
                margin=dict(t=50, b=20, l=20, r=20),
                height=360
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with c2:
            # Contract vs Churn
            contract_churn = df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
            contract_churn["Churn_Label"] = contract_churn["Churn"].map({0: "Retained", 1: "Churned"})
            
            fig_bar = px.bar(
                contract_churn, x="Contract", y="Count", color="Churn_Label",
                barmode="group",
                color_discrete_map={"Retained": "#0d9488", "Churned": "#ef4444"},
                title="Churn by Contract Type",
                labels={"Count": "Number of Customers"}
            )
            fig_bar.update_layout(margin=dict(t=50, b=20, l=20, r=20), height=360)
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Second row of charts
        c3, c4 = st.columns(2)
        
        with c3:
            # Tenure distribution by churn
            fig_hist = px.histogram(
                df, x="Tenure", color="Churn",
                color_discrete_map={0: "#0d9488", 1: "#ef4444"},
                nbins=24, barmode="overlay", opacity=0.7,
                title="Tenure Distribution by Churn Status",
                labels={"Tenure": "Tenure (months)", "Churn": "Churned"}
            )
            fig_hist.update_layout(margin=dict(t=50, b=20, l=20, r=20), height=360)
            st.plotly_chart(fig_hist, use_container_width=True)
        
        with c4:
            # Monthly charges vs Tenure scatter
            sample = df.sample(min(800, len(df)), random_state=42)
            fig_scatter = px.scatter(
                sample, x="Tenure", y="MonthlyCharges",
                color="Churn", color_discrete_map={0: "#0d9488", 1: "#ef4444"},
                opacity=0.65, title="Monthly Charges vs Tenure",
                labels={"MonthlyCharges": "Monthly Charges ($)", "Tenure": "Tenure (months)"},
                hover_data=["Contract", "InternetService"]
            )
            fig_scatter.update_layout(margin=dict(t=50, b=20, l=20, r=20), height=360)
            st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Key insights
        st.markdown('<div class="section-title">Key Insights</div>', unsafe_allow_html=True)
        
        month_churn = df[df["Contract"] == "Month-to-month"]["Churn"].mean() * 100
        fiber_churn = df[df["InternetService"] == "Fiber optic"]["Churn"].mean() * 100
        high_support = df[df["SupportCalls"] >= 5]["Churn"].mean() * 100
        
        st.markdown(f"""
        <div class="info-box">
            <ul style="margin:0; padding-left:1.2rem;">
                <li><b>Month-to-month</b> customers show significantly higher churn (~{month_churn:.0f}%).</li>
                <li><b>Fiber optic</b> users have elevated churn risk (~{fiber_churn:.0f}%).</li>
                <li>Customers with <b>5+ support calls</b> are more likely to leave (~{high_support:.0f}% churn).</li>
                <li>Longer tenure and longer contracts are strongly associated with retention.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # ==================== TAB 2: PREDICT A CUSTOMER ====================
    with tab2:
        st.markdown('<div class="section-title">Churn Risk Simulator</div>', unsafe_allow_html=True)
        st.markdown("Enter a customer profile below to estimate their probability of churning.")
        
        with st.form("prediction_form"):
            col_a, col_b = st.columns(2)
            
            with col_a:
                age = st.slider("Age", min_value=18, max_value=80, value=35, step=1)
                tenure = st.slider("Tenure (months)", min_value=1, max_value=72, value=12, step=1)
                monthly_charges = st.slider("Monthly Charges ($)", min_value=20.0, max_value=120.0, value=65.0, step=0.5)
                support_calls = st.slider("Support Calls (last period)", min_value=0, max_value=12, value=2, step=1)
            
            with col_b:
                gender = st.selectbox("Gender", ["Male", "Female"])
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                partner = st.selectbox("Has Partner?", ["Yes", "No"])
                dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
                payment = st.selectbox("Payment Method", [
                    "Electronic check", "Mailed check",
                    "Bank transfer (automatic)", "Credit card (automatic)"
                ])
            
            submitted = st.form_submit_button("🔍 Predict Churn Risk", use_container_width=True)
        
        if submitted:
            # Build input dataframe
            input_df = pd.DataFrame([{
                "Age": age,
                "Gender": gender,
                "Tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "Contract": contract,
                "InternetService": internet,
                "SupportCalls": support_calls,
                "Partner": partner,
                "Dependents": dependents,
                "PaymentMethod": payment
            }])
            
            # Predict
            prob = model.predict_proba(input_df)[0][1]
            pred = model.predict(input_df)[0]
            
            st.markdown("---")
            
            # Result display
            if prob >= 0.55:
                risk_level = "High Risk"
                css_class = "pred-high"
                emoji = "🔴"
            elif prob >= 0.30:
                risk_level = "Medium Risk"
                css_class = "pred-medium"
                emoji = "🟠"
            else:
                risk_level = "Low Risk"
                css_class = "pred-low"
                emoji = "🟢"
            
            st.markdown(f"""
            <div class="{css_class}">
                <h2 style="margin:0; color:#fff;">{emoji} {risk_level}</h2>
                <p style="font-size:2rem; margin:0.5rem 0; font-weight:700; color:#fff;">
                    {prob*100:.1f}% Churn Probability
                </p>
                <p style="margin:0; opacity:0.9; color:#fff;">
                    Predicted class: {"Will Churn" if pred == 1 else "Will Stay"}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Risk factors explanation
            st.markdown("#### Risk Drivers for this profile")
            factors = []
            if contract == "Month-to-month":
                factors.append("Month-to-month contract (higher risk)")
            if contract == "Two year":
                factors.append("Two-year contract (protective)")
            if internet == "Fiber optic":
                factors.append("Fiber optic service (elevated churn tendency)")
            if support_calls >= 5:
                factors.append(f"High support calls ({support_calls})")
            if tenure < 12:
                factors.append("Short tenure (< 12 months)")
            if tenure > 36:
                factors.append("Long tenure (protective)")
            if monthly_charges > 80:
                factors.append("Higher monthly charges")
            
            if factors:
                for f in factors:
                    st.markdown(f"- {f}")
            else:
                st.markdown("- Balanced profile with no strong risk signals")
            
            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Churn Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#0d9488"},
                    "steps": [
                        {"range": [0, 30], "color": "#d1fae5"},
                        {"range": [30, 55], "color": "#fef3c7"},
                        {"range": [55, 100], "color": "#fee2e2"}
                    ],
                    "threshold": {
                        "line": {"color": "#ef4444", "width": 3},
                        "thickness": 0.75,
                        "value": 55
                    }
                }
            ))
            fig_gauge.update_layout(height=280, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)
    
    # ==================== TAB 3: EXPLORE DATA ====================
    with tab3:
        st.markdown('<div class="section-title">Interactive Data Explorer</div>', unsafe_allow_html=True)
        
        # Filters
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            contract_filter = st.multiselect(
                "Contract Type",
                options=df["Contract"].unique().tolist(),
                default=df["Contract"].unique().tolist()
            )
        with f2:
            internet_filter = st.multiselect(
                "Internet Service",
                options=df["InternetService"].unique().tolist(),
                default=df["InternetService"].unique().tolist()
            )
        with f3:
            churn_filter = st.multiselect(
                "Churn Status",
                options=[0, 1],
                default=[0, 1],
                format_func=lambda x: "Churned" if x == 1 else "Retained"
            )
        with f4:
            tenure_range = st.slider(
                "Tenure Range (months)",
                min_value=int(df["Tenure"].min()),
                max_value=int(df["Tenure"].max()),
                value=(int(df["Tenure"].min()), int(df["Tenure"].max()))
            )
        
        # Apply filters
        filtered = df[
            (df["Contract"].isin(contract_filter)) &
            (df["InternetService"].isin(internet_filter)) &
            (df["Churn"].isin(churn_filter)) &
            (df["Tenure"] >= tenure_range[0]) &
            (df["Tenure"] <= tenure_range[1])
        ]
        
        st.markdown(f"**Showing {len(filtered):,} of {len(df):,} customers**")
        
        # Summary metrics for filtered data
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Filtered Customers", f"{len(filtered):,}")
        with m2:
            filt_churn = filtered["Churn"].mean() * 100 if len(filtered) > 0 else 0
            st.metric("Filtered Churn Rate", f"{filt_churn:.1f}%")
        with m3:
            filt_avg = filtered["MonthlyCharges"].mean() if len(filtered) > 0 else 0
            st.metric("Avg Monthly Charges", f"${filt_avg:.1f}")
        
        # Scatter plot
        if len(filtered) > 0:
            fig_exp = px.scatter(
                filtered.sample(min(600, len(filtered)), random_state=1),
                x="Tenure", y="MonthlyCharges",
                color="Churn",
                color_discrete_map={0: "#0d9488", 1: "#ef4444"},
                size="SupportCalls",
                hover_data=["Contract", "InternetService", "Age"],
                title="Tenure vs Monthly Charges (size = Support Calls)",
                opacity=0.7
            )
            fig_exp.update_layout(height=420, margin=dict(t=50, b=20, l=20, r=20))
            st.plotly_chart(fig_exp, use_container_width=True)
        
        # Data table
        st.markdown("#### Customer Data Table")
        display_cols = ["CustomerID", "Age", "Gender", "Tenure", "MonthlyCharges",
                        "Contract", "InternetService", "SupportCalls", "Churn"]
        st.dataframe(
            filtered[display_cols].head(200),
            use_container_width=True,
            height=320
        )
        
        # Download filtered data
        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Filtered Dataset (CSV)",
            data=csv,
            file_name="filtered_customers.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    # ==================== TAB 4: MODEL INSIGHTS ====================
    with tab4:
        st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)
        
        # Metrics cards
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        with mc1:
            st.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
        with mc2:
            st.metric("Precision", f"{metrics['precision']*100:.1f}%")
        with mc3:
            st.metric("Recall", f"{metrics['recall']*100:.1f}%")
        with mc4:
            st.metric("F1 Score", f"{metrics['f1']*100:.1f}%")
        with mc5:
            st.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Confusion Matrix + ROC
        col_cm, col_roc = st.columns(2)
        
        with col_cm:
            cm = metrics["confusion_matrix"]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=["Retained (0)", "Churned (1)"],
                y=["Retained (0)", "Churned (1)"],
                color_continuous_scale="Teal",
                title="Confusion Matrix"
            )
            fig_cm.update_layout(height=380, margin=dict(t=50, b=20, l=20, r=20))
            st.plotly_chart(fig_cm, use_container_width=True)
        
        with col_roc:
            fpr, tpr, _ = roc_curve(metrics["y_test"], metrics["y_prob"])
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"ROC (AUC = {metrics['roc_auc']:.3f})",
                line=dict(color="#0d9488", width=3)
            ))
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                name="Random", line=dict(dash="dash", color="gray")
            ))
            fig_roc.update_layout(
                title="ROC Curve",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=380,
                margin=dict(t=50, b=20, l=20, r=20)
            )
            st.plotly_chart(fig_roc, use_container_width=True)
        
        # Classification report
        st.markdown("#### Classification Report")
        report = metrics["classification_report"]
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(
            report_df.style.format("{:.3f}"),
            use_container_width=True
        )
        
        # Feature Importance
        st.markdown('<div class="section-title">Feature Importance</div>', unsafe_allow_html=True)
        st.markdown("Top features driving the Random Forest predictions:")
        
        top_fi = fi_df.head(12)
        fig_fi = px.bar(
            top_fi, x="Importance", y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Teal",
            title="Top Feature Importances"
        )
        fig_fi.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=450,
            margin=dict(t=50, b=20, l=20, r=20),
            showlegend=False
        )
        st.plotly_chart(fig_fi, use_container_width=True)
        
        st.markdown("""
        <div class="info-box">
            <b>Model Notes:</b> Random Forest with 150 trees, max depth 12, class_weight="balanced".
            Preprocessing includes median imputation, StandardScaler for numeric features,
            and One-Hot Encoding for categorical features — all inside a single Pipeline.
        </div>
        """, unsafe_allow_html=True)
    
    # ==================== TAB 5: DATA QUALITY ====================
    with tab5:
        st.markdown('<div class="section-title">Data Quality & Preparation</div>', unsafe_allow_html=True)
        
        # Missing values
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        
        col_q1, col_q2 = st.columns(2)
        
        with col_q1:
            st.markdown("#### Missing Values")
            if len(missing) > 0:
                miss_df = pd.DataFrame({
                    "Column": missing.index,
                    "Missing Count": missing.values,
                    "Missing %": (missing.values / len(df) * 100).round(2)
                })
                st.dataframe(miss_df, use_container_width=True)
                
                fig_miss = px.bar(
                    miss_df, x="Column", y="Missing Count",
                    color="Missing %", color_continuous_scale="Reds",
                    title="Missing Values by Column"
                )
                fig_miss.update_layout(height=300, margin=dict(t=40, b=20, l=20, r=20))
                st.plotly_chart(fig_miss, use_container_width=True)
            else:
                st.success("No missing values detected in the dataset.")
        
        with col_q2:
            st.markdown("#### Duplicates & Shape")
            duplicates = df.duplicated().sum()
            st.metric("Duplicate Rows", duplicates)
            st.metric("Total Rows", len(df))
            st.metric("Total Columns", len(df.columns))
            
            st.markdown("#### Data Types")
            dtype_df = pd.DataFrame({
                "Column": df.columns,
                "Type": df.dtypes.astype(str).values
            })
            st.dataframe(dtype_df, use_container_width=True, height=280)
        
        st.markdown("---")
        st.markdown("#### Cleaning Steps Applied in the Pipeline")
        st.markdown("""
        <div class="info-box">
            <ol style="margin:0; padding-left:1.2rem;">
                <li><b>Dropped</b> CustomerID (identifier, not useful for modeling).</li>
                <li><b>Imputed</b> numeric missing values with median (Age, MonthlyCharges).</li>
                <li><b>Imputed</b> categorical missing values with mode.</li>
                <li><b>Scaled</b> numeric features using StandardScaler.</li>
                <li><b>One-Hot Encoded</b> all categorical features.</li>
                <li>All steps are packaged inside a single <code>sklearn Pipeline</code> so the same
                    transformations are applied at prediction time.</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        
        # Clean dataset download
        clean_df = df.copy()
        clean_df = clean_df.drop(columns=["CustomerID"], errors="ignore")
        for col in ["Age", "MonthlyCharges"]:
            if col in clean_df.columns:
                clean_df[col] = clean_df[col].fillna(clean_df[col].median())
        for col in ["Gender", "Contract", "InternetService", "Partner", "Dependents", "PaymentMethod"]:
            if col in clean_df.columns:
                clean_df[col] = clean_df[col].fillna(clean_df[col].mode()[0])
        
        clean_csv = clean_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Cleaned Dataset (CSV)",
            data=clean_csv,
            file_name="customer_churn_cleaned.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    # Footer
    st.markdown("""
    <div class="footer">
        ChurnLens • Customer Churn Analytics Dashboard • Built with Python, Streamlit, Scikit-learn & Plotly
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
