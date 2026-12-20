import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score,
    calinski_harabasz_score, adjusted_rand_score
)
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="CREDINSIGHT | Customer Analytics",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------
# DESIGN SYSTEM
# ------------------------------------------------------------
PALETTE = {
    "primary": "#3976C5",
    "dark": "#244A78",
    "mid": "#75A9E5",
    "soft": "#A9C9ED",
    "pale": "#EAF2FF",
    "background": "#F4F7FB",
    "white": "#FFFFFF",
    "teal": "#329D9C",
    "coral": "#E46F55",
    "amber": "#E8A34A",
    "ink": "#24364B",
    "muted": "#71839A",
    "line": "#DCE6F2",
}
SEGMENT_NAMES = {
    0: "Active Installment Buyers",
    1: "Low Activity Customers",
    2: "Cash Advance-Oriented Customers",
}
SEGMENT_COLORS = {
    "Active Installment Buyers": "#3976C5",
    "Low Activity Customers": "#E8A34A",
    "Cash Advance-Oriented Customers": "#329D9C",
}
ACTIVITY_ORDER = [
    "No Purchase", "Low Activity", "Moderate Activity",
    "High Activity", "Inconsistent Data"
]
ACTIVITY_COLORS = {
    "No Purchase": "#E46F55",
    "Low Activity": "#E8A34A",
    "Moderate Activity": "#A9C9ED",
    "High Activity": "#3976C5",
    "Inconsistent Data": "#9A85C8",
}

def load_css():
    css_path = Path("assets/style.css")
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )
    else:
        st.warning("assets/style.css belum ditemukan. Pastikan file CSS tersedia di repository.")

load_css()

# ------------------------------------------------------------
# DATA + MODEL PIPELINE
# One source CSV; notebook preprocessing and model parameters
# are reproduced here. Results are cached between page changes.
# ------------------------------------------------------------
LOG_COLS = [
    "BALANCE", "PURCHASES", "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
    "CASH_ADVANCE_TRX", "PURCHASES_TRX", "PAYMENTS",
    "MINIMUM_PAYMENTS", "CREDIT_LIMIT"
]
FEATURES = [
    "BALANCE", "BALANCE_FREQUENCY", "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
    "PURCHASES_FREQUENCY", "ONEOFF_PURCHASES_FREQUENCY",
    "PURCHASES_INSTALLMENTS_FREQUENCY", "CASH_ADVANCE_FREQUENCY",
    "CASH_ADVANCE_TRX", "PURCHASES_TRX", "CREDIT_LIMIT",
    "PAYMENTS", "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT", "TENURE"
]
ASSOCIATION_FEATURES = [
    "PURCHASES_FREQUENCY", "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES", "CASH_ADVANCE_FREQUENCY",
    "PRC_FULL_PAYMENT", "BALANCE", "PAYMENTS"
]

@st.cache_data(show_spinner=False, max_entries=2)
def load_source_data(file_bytes):
    from io import BytesIO
    raw = pd.read_csv(BytesIO(file_bytes))
    if "CUST_ID" not in raw.columns:
        raise ValueError("Kolom CUST_ID tidak ditemukan pada dataset.")
    if raw["CUST_ID"].duplicated().any():
        raise ValueError("Terdapat CUST_ID duplikat. Periksa dataset sumber.")
    required = set(LOG_COLS + FEATURES + ASSOCIATION_FEATURES)
    missing_cols = sorted(required.difference(raw.columns))
    if missing_cols:
        raise ValueError(f"Kolom dataset tidak lengkap: {', '.join(missing_cols)}")

    clean = raw.copy()
    imputer = SimpleImputer(strategy="median")
    clean[["MINIMUM_PAYMENTS", "CREDIT_LIMIT"]] = imputer.fit_transform(
        clean[["MINIMUM_PAYMENTS", "CREDIT_LIMIT"]]
    )

    transformed = clean.copy()
    for col in LOG_COLS:
        transformed[col] = np.log1p(transformed[col])

    selected = transformed[FEATURES].copy()
    scaler = RobustScaler()
    X = pd.DataFrame(
        scaler.fit_transform(selected),
        columns=selected.columns,
        index=selected.index
    )

    profile = selected.copy()
    for col in LOG_COLS:
        if col in profile.columns:
            profile[col] = np.expm1(profile[col])

    return clean, X, profile

@st.cache_data(show_spinner="Menjalankan clustering dan analisis pelanggan. Proses pertama dapat memerlukan beberapa menit...")
def run_analytics(file_bytes):
    clean, X, profile = load_source_data(file_bytes)
    ids = clean["CUST_ID"].astype(str).reset_index(drop=True)

    # K-Means: notebook final settings
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels_km = km.fit_predict(X)

    # AHC: notebook final settings
    ahc = AgglomerativeClustering(
        n_clusters=3, linkage="ward", metric="euclidean"
    )
    labels_ahc = ahc.fit_predict(X)

    # PCA is for visualization only
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    pca_df = pd.DataFrame({
        "CUST_ID": ids,
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "KMeans_Cluster": labels_km.astype(int),
        "AHC_Cluster": labels_ahc.astype(int),
    })

    profile_km = profile.copy()
    profile_km["Cluster"] = labels_km
    profile_ahc = profile.copy()
    profile_ahc["Cluster"] = labels_ahc
    median_km = profile_km.groupby("Cluster").median().T
    median_ahc = profile_ahc.groupby("Cluster").median().T

    # Activity classification, copied from notebook rules
    freq = profile["PURCHASES_FREQUENCY"]
    trx = profile["PURCHASES_TRX"]
    conditions = [
        (freq == 0) & (trx == 0),
        ((freq == 0) & (trx > 0)) | ((freq > 0) & (trx == 0)),
        (freq > 0) & (freq <= 0.333) & (trx <= 5),
        (freq > 0.667) & (trx > 11),
    ]
    categories = [
        "No Purchase", "Inconsistent Data", "Low Activity", "High Activity"
    ]
    activity = np.select(conditions, categories, default="Moderate Activity")
    profile["Activity_Category"] = activity

    activity_profile = profile.groupby("Activity_Category")[[
        "BALANCE", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES",
        "CASH_ADVANCE", "PAYMENTS", "MINIMUM_PAYMENTS",
        "PRC_FULL_PAYMENT"
    ]].median()

    activity_cross = pd.crosstab(
        pd.Series(labels_km, name="KMeans_Cluster"),
        pd.Series(activity, name="Activity_Category")
    ).reindex(columns=ACTIVITY_ORDER, fill_value=0)

    # FP-Growth: categorical thresholds from notebook
    assoc = profile[ASSOCIATION_FEATURES].copy()
    assoc["PURCHASES_FREQUENCY"] = pd.cut(
        assoc["PURCHASES_FREQUENCY"],
        bins=[-0.001, 0, 0.333, 0.667, 1.001],
        labels=["No_Purchase", "Low_Purchase_Frequency",
                "Moderate_Purchase_Frequency", "High_Purchase_Frequency"]
    )
    assoc["ONEOFF_PURCHASES"] = pd.cut(
        assoc["ONEOFF_PURCHASES"],
        bins=[-0.001, 0, 538.035, np.inf],
        labels=["No_OneOff", "Low_OneOff", "High_OneOff"]
    )
    assoc["INSTALLMENTS_PURCHASES"] = pd.cut(
        assoc["INSTALLMENTS_PURCHASES"],
        bins=[-0.001, 0, 408.365, np.inf],
        labels=["No_Installment", "Low_Installment", "High_Installment"]
    )
    assoc["CASH_ADVANCE_FREQUENCY"] = pd.cut(
        assoc["CASH_ADVANCE_FREQUENCY"],
        bins=[-0.001, 0, 0.250, np.inf],
        labels=["No_Cash_Advance", "Low_Cash_Advance", "High_Cash_Advance"]
    )
    assoc["PRC_FULL_PAYMENT"] = np.select(
        [profile["PRC_FULL_PAYMENT"] == 0, profile["PRC_FULL_PAYMENT"] == 1],
        ["No_Full_Payment", "Full_Payment"],
        default="Partial_Payment"
    )
    assoc["BALANCE"] = pd.cut(
        assoc["BALANCE"],
        bins=[-np.inf, 128.282, 2054.140, np.inf],
        labels=["Low_Balance", "Moderate_Balance", "High_Balance"]
    )
    assoc["PAYMENTS"] = pd.cut(
        assoc["PAYMENTS"],
        bins=[-np.inf, 383.276, 1901.134, np.inf],
        labels=["Low_Payment", "Moderate_Payment", "High_Payment"]
    )
    inconsistent = (profile["PURCHASES_FREQUENCY"] == 0) != (profile["PURCHASES_TRX"] == 0)
    assoc["PURCHASES_FREQUENCY"] = assoc["PURCHASES_FREQUENCY"].astype(object)
    assoc.loc[inconsistent, "PURCHASES_FREQUENCY"] = "Inconsistent_Purchase"

    baskets = assoc.astype(str).values.tolist()
    encoder = TransactionEncoder()
    matrix = pd.DataFrame(
        encoder.fit(baskets).transform(baskets),
        columns=encoder.columns_
    )
    frequent = fpgrowth(matrix, min_support=0.10, use_colnames=True)
    rules = association_rules(
        frequent, metric="confidence", min_threshold=0.5
    )
    simple_rules = rules[
        (rules["antecedents"].apply(len) == 1) &
        (rules["consequents"].apply(len) == 1)
    ].copy()
    final_rules = simple_rules[
        (simple_rules["support"] >= 0.10) &
        (simple_rules["confidence"] >= 0.60) &
        (simple_rules["lift"] >= 1.50)
    ].copy().sort_values("lift", ascending=False)

    def item_text(items):
        return ", ".join(sorted(map(str, items)))
    final_rules["Antecedent"] = final_rules["antecedents"].apply(item_text)
    final_rules["Consequent"] = final_rules["consequents"].apply(item_text)
    final_rules["Rule"] = (
        final_rules["Antecedent"].str.replace("_", " ", regex=False)
        + " → " +
        final_rules["Consequent"].str.replace("_", " ", regex=False)
    )

    # Model evaluation: same 3000-row sample for silhouette;
    # DBI and CHI are calculated on full labels, matching notebook.
    rng = np.random.RandomState(42)
    eval_idx = rng.choice(len(X), size=min(3000, len(X)), replace=False)
    eval_X = X.iloc[eval_idx]
    metrics = pd.DataFrame([
        {
            "Method": "K-Means",
            "Silhouette": silhouette_score(eval_X, labels_km[eval_idx]),
            "Davies-Bouldin": davies_bouldin_score(X, labels_km),
            "Calinski-Harabasz": calinski_harabasz_score(X, labels_km),
        },
        {
            "Method": "AHC",
            "Silhouette": silhouette_score(eval_X, labels_ahc[eval_idx]),
            "Davies-Bouldin": davies_bouldin_score(X, labels_ahc),
            "Calinski-Harabasz": calinski_harabasz_score(X, labels_ahc),
        }
    ])
    ari = adjusted_rand_score(labels_km, labels_ahc)

    customer = clean.copy()
    customer["KMeans_Cluster"] = labels_km
    customer["AHC_Cluster"] = labels_ahc
    customer["Segment"] = customer["KMeans_Cluster"].map(SEGMENT_NAMES)
    customer["Activity_Category"] = activity

    return {
        "raw": clean, "X": X, "profile": profile,
        "customer": customer, "pca": pca_df,
        "median_km": median_km, "median_ahc": median_ahc,
        "activity_profile": activity_profile,
        "activity_cross": activity_cross,
        "activity_counts": pd.Series(activity).value_counts(),
        "rules": final_rules, "frequent": frequent,
        "metrics": metrics, "ari": ari,
        "pca_variance": pca.explained_variance_ratio_.sum() * 100,
        "labels_km": labels_km, "labels_ahc": labels_ahc,
    }

# ------------------------------------------------------------
# VISUAL HELPERS
# ------------------------------------------------------------
def hero(kicker, title, subtitle):
    st.markdown(f"""
    <section class="ci-hero">
      <span class="ci-orb ci-orb-one"></span>
      <span class="ci-orb ci-orb-two"></span>
      <div class="ci-hero-content">
        <div class="ci-eyebrow">{kicker}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
    </section>
    """, unsafe_allow_html=True)

def section(title, note=""):
    st.markdown(
        f'<div class="ci-section"><h3>{title}</h3><small>{note}</small></div>',
        unsafe_allow_html=True
    )

def insight(title, body, tag="KEY INSIGHT"):
    st.markdown(f"""
    <div class="ci-insight">
      <div class="ci-insight-label">{tag}</div>
      <div class="ci-insight-title">{title}</div>
      <div class="ci-insight-copy">{body}</div>
    </div>
    """, unsafe_allow_html=True)

def style_fig(fig, height=380):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans", color=PALETTE["ink"], size=12),
        margin=dict(l=18, r=18, t=42, b=24),
        legend=dict(orientation="h", y=1.12, x=0),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color=PALETTE["ink"])
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EDF2F8", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#EDF2F8", zeroline=False)
    return fig

def segment_counts(frame, col):
    return frame[col].value_counts().rename_axis("Segment").reset_index(name="Customers")

def fmt_num(value):
    return f"{value:,.0f}"


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"

with st.sidebar:

    st.markdown("""
    <div class="ci-brand">
      <div class="ci-mark">C</div>
      <div>
        <div class="ci-brand-name">CREDINSIGHT</div>
        <div class="ci-brand-sub">CUSTOMER INTELLIGENCE</div>
      </div>
    </div>

    <div class="ci-profile">
      <div class="ci-avatar">
        <svg viewBox="0 0 80 80" xmlns="http://www.w3.org/2000/svg">
          <circle cx="40" cy="40" r="39" fill="#DCEBFC"/>
          <path d="M13 70 Q17 51 40 51 Q63 51 67 70" fill="#3976C5"/>
          <path d="M25 34 Q25 15 40 15 Q55 15 55 34 L53 45 Q49 55 40 55 Q31 55 27 45Z" fill="#F0C6A5"/>
          <path d="M24 34 Q22 14 41 13 Q59 14 57 36 L51 29 Q43 31 31 25 L27 37Z" fill="#35445B"/>
          <circle cx="34" cy="38" r="1.7" fill="#35445B"/>
          <circle cx="46" cy="38" r="1.7" fill="#35445B"/>
          <path d="M36 46 Q40 49 44 46" stroke="#A45D50" stroke-width="1.5" fill="none" stroke-linecap="round"/>
        </svg>
      </div>
      <div class="ci-profile-copy">
        <div class="ci-profile-name">Credit Analyst</div>
        <div class="ci-profile-role">Analytics Workspace</div>
      </div>
    </div>

    <div class="ci-sidebar-caption">WORKSPACE</div>
    """, unsafe_allow_html=True)

    workspace_pages = [
        "Overview",
        "Customer Segmentation",
        "Customer Activity",
        "Association Rules",
        "Customer Explorer"
    ]

    workspace_icons = {
        "Overview": ":material/dashboard:",
        "Customer Segmentation": ":material/groups:",
        "Customer Activity": ":material/monitoring:",
        "Association Rules": ":material/account_tree:",
        "Customer Explorer": ":material/search:"
    }

    for item in workspace_pages:
        if st.button(
            item,
            key=f"nav_{item}",
            icon=workspace_icons[item],
            use_container_width=True,
            type="primary" if st.session_state.active_page == item else "secondary"
        ):
            st.session_state.active_page = item
            st.rerun()

    st.markdown("""
    <div class="ci-sidebar-caption" style="margin-top: 25px;">
        MY COLLECTION
    </div>
    """, unsafe_allow_html=True)

    collection_pages = [
        "Saved Insights",
        "Favorite Analyses",
        "Recent Activity"
    ]

    collection_icons = {
        "Saved Insights": ":material/bookmark:",
        "Favorite Analyses": ":material/favorite:",
        "Recent Activity": ":material/history:"
    }

    for item in collection_pages:
        if st.button(
            item,
            key=f"nav_{item}",
            icon=collection_icons[item],
            use_container_width=True,
            type="primary" if st.session_state.active_page == item else "secondary"
        ):
            st.session_state.active_page = item
            st.rerun()

    st.markdown("---")
    st.markdown("**DATA SOURCE**")
    st.caption("CC GENERAL.csv")
    st.caption("Credit Card Customer Analytics")
    st.markdown("---")
    st.caption("CREDINSIGHT · 2026")

page = st.session_state.active_page

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
data_path = Path("CC GENERAL.csv")
if not data_path.exists():
    st.error("File `CC GENERAL.csv` belum ditemukan di root repository.")
    st.info("Pastikan file dataset berada sejajar dengan app.py, README.md, dan requirements.txt.")
    st.stop()

try:
    file_bytes = data_path.read_bytes()
    with st.spinner("Membaca dataset dan menyiapkan analisis..."):
        result = run_analytics(file_bytes)
except Exception as exc:
    st.error("Aplikasi belum dapat memproses dataset.")
    st.exception(exc)
    st.stop()

customer = result["customer"]
pca_df = result["pca"]
rules = result["rules"]
metrics = result["metrics"]

# ------------------------------------------------------------
# PAGE: OVERVIEW
# ------------------------------------------------------------

if page == "Overview":
    # Financial summary from the original customer data
    median_balance = customer["BALANCE"].median()
    median_limit = customer["CREDIT_LIMIT"].median()
    median_purchase = (
        customer["ONEOFF_PURCHASES"] +
        customer["INSTALLMENTS_PURCHASES"]
    ).median()
    median_cash = customer["CASH_ADVANCE"].median()

    
    st.markdown("""
<section class="ci-bank-hero">
<div class="ci-bank-copy">
<div class="eyebrow">CREDINSIGHT · CREDIT INTELLIGENCE</div>
<h1>See beyond the card.<br>Understand every customer.</h1>
<p>A smarter perspective on credit card behavior. Explore customer segments, purchasing patterns, payment activity, and financial insights in one place.</p>
<div class="ci-feature-strip">
<span class="ci-feature-chip">CUSTOMER ANALYTICS</span>
<span class="ci-feature-chip">BEHAVIOR INTELLIGENCE</span>
<span class="ci-feature-chip">SEGMENTATION</span>
</div>
</div>
<div class="ci-card-stage">
<div class="ci-floating-tag tag-one">CUSTOMER INTELLIGENCE</div>
<div class="ci-virtual-card">
<div class="ci-card-top">
<span>CREDINSIGHT</span>
<span>◉</span>
</div>
<div class="ci-card-chip"></div>
<div class="ci-card-number">•••• &nbsp; •••• &nbsp; •••• &nbsp; 2026</div>
<div class="ci-card-bottom">
<span>VIRTUAL CUSTOMER CARD</span>
<span class="ci-card-brand">CI</span>
</div>
</div>
<div class="ci-floating-tag tag-two">FINANCIAL BEHAVIOR ANALYTICS</div>
</div>
</section>
""", unsafe_allow_html=True)

    # Financial snapshot
    section("Financial snapshot", "Median customer values · Original data scale")

    finance_cols = st.columns(4)

    finance_items = [
        ("Median balance", median_balance, "Outstanding balance"),
        ("Median credit limit", median_limit, "Available credit limit"),
        ("Median purchases", median_purchase, "One-off + installment"),
        ("Median cash advance", median_cash, "Cash advance amount"),
    ]

    for col, (label, value, note) in zip(finance_cols, finance_items):
        col.markdown(f"""
        <div class="ci-finance-card">
            <div class="ci-finance-label">{label}</div>
            <div class="ci-finance-value">{value:,.2f}</div>
            <div class="ci-finance-note">{note}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Spending behavior
    section("Card spending intelligence", "A closer look at customer spending and payment patterns")

    # 1. Calculate spending indicators
    oneoff_median = customer["ONEOFF_PURCHASES"].median()
    installment_median = customer["INSTALLMENTS_PURCHASES"].median()
    cash_median = customer["CASH_ADVANCE"].median()
    payment_median = customer["PAYMENTS"].median()
    full_payment_median = customer["PRC_FULL_PAYMENT"].median() * 100

    total_oneoff = customer["ONEOFF_PURCHASES"].sum()
    total_installment = customer["INSTALLMENTS_PURCHASES"].sum()
    total_cash = customer["CASH_ADVANCE"].sum()
    total_purchase = total_oneoff + total_installment

    installment_share = (
        total_installment / total_purchase * 100
        if total_purchase > 0 else 0
    )

    purchase_frequency = customer["PURCHASES_FREQUENCY"].median() * 100

    # 2. KPI cards
    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Total Spending",
        f"{total_purchase:,.0f}",
        help="Total one-off and installment purchases"
    )
    k2.metric(
        "Median Spending",
        f"{(oneoff_median + installment_median):,.2f}",
        help="Median one-off plus median installment purchases"
    )
    k3.metric(
        "Installment Share",
        f"{installment_share:.1f}%",
        help="Share of installment purchases in total purchase volume"
    )
    k4.metric(
        "Purchase Frequency",
        f"{purchase_frequency:.1f}%",
        help="Median purchase frequency across customers"
    )

    st.markdown("")

    # 3. Spending composition and purchase distribution
    left, right = st.columns([1, 1])

    with left:
        section("Spending composition", "Share of total purchase volume")

        composition_data = pd.DataFrame({
            "Purchase type": ["One-off purchases", "Installment purchases"],
            "Amount": [total_oneoff, total_installment]
        })

        fig = px.pie(
            composition_data,
            names="Purchase type",
            values="Amount",
            hole=0.68,
            color="Purchase type",
            color_discrete_map={
                "One-off purchases": "#3976C5",
                "Installment purchases": "#75A9E5"
            }
        )

        fig.update_traces(
            textinfo="percent",
            textposition="outside",
            marker=dict(line=dict(color="white", width=3))
        )

        fig.update_layout(
            height=340,
            showlegend=True,
            legend=dict(orientation="h", y=-0.12),
            margin=dict(l=20, r=20, t=25, b=45),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        section("Purchase amount comparison", "Median amount per customer")

        comparison_data = pd.DataFrame({
            "Category": [
                "One-off purchases",
                "Installment purchases",
                "Cash advance"
            ],
            "Median amount": [
                oneoff_median,
                installment_median,
                cash_median
            ]
        })

        fig = px.bar(
            comparison_data,
            x="Category",
            y="Median amount",
            color="Category",
            text="Median amount",
            color_discrete_sequence=[
                "#3976C5", "#75A9E5", "#A9C9ED"
            ]
        )

        fig.update_traces(
            texttemplate="%{text:,.0f}",
            textposition="outside",
            cliponaxis=False
        )

        fig.update_layout(
            height=340,
            showlegend=False,
            yaxis_title=None,
            xaxis_title=None,
            margin=dict(l=20, r=20, t=35, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    # 4. Purchase frequency distribution
    section("Customer purchase frequency", "Distribution of purchase activity")

    fig = px.histogram(
        customer,
        x="PURCHASES_FREQUENCY",
        nbins=25,
        color_discrete_sequence=["#3976C5"],
        labels={"PURCHASES_FREQUENCY": "Purchase frequency"}
    )

    fig.update_layout(
        height=300,
        showlegend=False,
        xaxis_title="Purchase frequency",
        yaxis_title="Number of customers",
        margin=dict(l=20, r=20, t=25, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)

    # 5. Payment behavior
    section("Payment behavior", "Customer payment indicators")

    p1, p2, p3 = st.columns(3)

    with p1:
        st.markdown(f"""
        <div class="ci-finance-card">
            <div class="ci-finance-label">Cash advance</div>
            <div class="ci-finance-value">{cash_median:,.2f}</div>
            <div class="ci-finance-note">Median per customer</div>
        </div>
        """, unsafe_allow_html=True)

    with p2:
        st.markdown(f"""
        <div class="ci-finance-card">
            <div class="ci-finance-label">Payments</div>
            <div class="ci-finance-value">{payment_median:,.2f}</div>
            <div class="ci-finance-note">Median per customer</div>
        </div>
        """, unsafe_allow_html=True)

    with p3:
        st.markdown(f"""
        <div class="ci-finance-card">
            <div class="ci-finance-label">Full payment ratio</div>
            <div class="ci-finance-value">{full_payment_median:.2f}%</div>
            <div class="ci-finance-note">Median across customers</div>
        </div>
        """, unsafe_allow_html=True)

    # 6. Spending insight card
    if installment_median > oneoff_median:
        spending_message = (
            "Customers show a stronger preference for installment purchases "
            "than one-off purchases based on median transaction amounts."
        )
    elif oneoff_median > installment_median:
        spending_message = (
            "One-off purchases have a higher median amount than installment purchases."
        )
    else:
        spending_message = (
            "One-off and installment purchases have the same median amount."
        )

    st.markdown(f"""
    <div class="ci-spending-insight">
        <div class="ci-insight-top">
            <span class="ci-insight-tag">SPENDING INTELLIGENCE</span>
            <span class="ci-insight-mark">01</span>
        </div>
        <div class="ci-insight-title">Customer spending insight</div>
        <div class="ci-insight-description">{spending_message}</div>
        <div class="ci-insight-footer">
            Based on customer-level median purchase amounts
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Purchase volume represents the sum of one-off and installment purchases. "
        "Cash advance is displayed separately because it is not classified as a purchase."
    )

    section("Customer at a glance", "Dataset snapshot")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{len(customer):,}")
    c2.metric("Customer segments", "3")
    c3.metric("Activity categories", "5")
    c4.metric("Final association rules", f"{len(rules)}")

    left, right = st.columns([1, 1.05])
    with left:
        section("Customer segment distribution", "K-Means · RobustScaler · K=3")
        d = segment_counts(customer, "Segment")
        fig = px.pie(
            d, names="Segment", values="Customers", hole=.64,
            color="Segment", color_discrete_map=SEGMENT_COLORS
        )
        fig.update_traces(textposition="inside", textinfo="percent")
        fig = style_fig(fig, 365)
        fig.update_layout(legend=dict(orientation="v", x=1.0, y=.5))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        section("Customer activity mix", "Rule-based classification")
        activity = result["activity_counts"].reindex(ACTIVITY_ORDER).fillna(0).reset_index()
        activity.columns = ["Activity", "Customers"]
        fig = px.bar(
            activity, x="Customers", y="Activity", orientation="h",
            color="Activity", text="Customers",
            color_discrete_map=ACTIVITY_COLORS
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig = style_fig(fig, 365)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    section("Insights worth exploring", "Highlights from the analysis")
    largest_segment = d.sort_values("Customers", ascending=False).iloc[0]
    high_activity = int(result["activity_counts"].get("High Activity", 0))
    top_rule = rules.iloc[0] if len(rules) else None
    a, b, c = st.columns(3)
    with a:
        insight(
            f"{largest_segment['Segment']} leads",
            f"{int(largest_segment['Customers']):,} customers ({largest_segment['Customers']/len(customer)*100:.2f}%) belong to the largest K-Means segment."
        )
    with b:
        insight(
            f"{high_activity:,} highly active customers",
            f"{high_activity/len(customer)*100:.2f}% of customers fall into High Activity based on purchase frequency and transaction count."
        )
    with c:
        if top_rule is not None:
            insight(
                f"Top rule lift: {top_rule['lift']:.3f}",
                f"{top_rule['Antecedent'].replace('_',' ')} → {top_rule['Consequent'].replace('_',' ')}. Association describes co-occurrence, not causation."
            )
    st.caption("No Purchase is an observed purchase category, not a churn prediction or proof that a customer no longer uses the card.")

# ------------------------------------------------------------
# PAGE: SEGMENTATION
# ------------------------------------------------------------
elif page == "Customer Segmentation":
    hero(
        "CUSTOMER SEGMENTATION",
        "Understand the shape of your customer base.",
        "Compare K-Means and Agglomerative Hierarchical Clustering, then explore the behavioral profile behind each segment."
    )
    method = st.radio("Clustering method", ["K-Means", "AHC"], horizontal=True)
    label_col = "KMeans_Cluster" if method == "K-Means" else "AHC_Cluster"
    labels = result["labels_km"] if method == "K-Means" else result["labels_ahc"]
    median = result["median_km"] if method == "K-Means" else result["median_ahc"]
    pca_col = "KMeans_Cluster" if method == "K-Means" else "AHC_Cluster"

    m = metrics.iloc[0 if method == "K-Means" else 1]
    a, b, c, d = st.columns(4)
    a.metric("Silhouette", f"{m['Silhouette']:.3f}")
    b.metric("Davies-Bouldin", f"{m['Davies-Bouldin']:.3f}")
    c.metric("Calinski-Harabasz", f"{m['Calinski-Harabasz']:,.3f}")
    d.metric("ARI between models", f"{result['ari']:.4f}")

    left, right = st.columns([1.15, 1])
    with left:
        section(f"{method} cluster visualization", "PCA · 2 dimensions")
        scatter = pca_df.copy()
        scatter["Cluster"] = scatter[pca_col].astype(str).map(
            lambda x: f"Cluster {x}"
        )
        fig = px.scatter(
            scatter, x="PC1", y="PC2", color="Cluster",
            opacity=.58, render_mode="webgl",
            color_discrete_sequence=["#3976C5", "#E8A34A", "#329D9C"],
            hover_data=["CUST_ID"]
        )
        fig = style_fig(fig, 430)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Two principal components explain {result['pca_variance']:.2f}% of total variance. PCA is used for visualization; clustering uses all 16 selected features.")
    with right:
        section("Cluster size", "Customer count")
        dist = pd.Series(labels).value_counts().sort_index().rename_axis("Cluster").reset_index(name="Customers")
        dist["Cluster"] = dist["Cluster"].astype(str).map(lambda x: f"Cluster {x}")
        fig = px.bar(
            dist, x="Customers", y="Cluster", orientation="h",
            color="Cluster", text="Customers",
            color_discrete_sequence=["#3976C5", "#E8A34A", "#329D9C"]
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig = style_fig(fig, 300)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    section("Customer profile", "Median values in original units")
    profile_features = [
        "BALANCE", "PURCHASES_FREQUENCY", "INSTALLMENTS_PURCHASES",
        "CASH_ADVANCE", "PURCHASES_TRX", "PAYMENTS",
        "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT"
    ]
    available = [x for x in profile_features if x in median.index]
    profile_view = median.loc[available].copy()
    profile_view.columns = [f"Cluster {x}" for x in profile_view.columns]
    st.dataframe(profile_view.round(3), use_container_width=True)

    section("Model comparison", "Same evaluation approach as the notebook")
    st.dataframe(metrics.round(4), hide_index=True, use_container_width=True)
    insight(
        "K-Means is the selected segmentation model",
        "K-Means has a higher Silhouette and Calinski-Harabasz score and a lower Davies-Bouldin score than AHC in the notebook comparison. ARI measures agreement between cluster assignments after chance adjustment; it is not the percentage of customers with identical labels."
    )

# ------------------------------------------------------------
# PAGE: CUSTOMER ACTIVITY
# ------------------------------------------------------------
elif page == "Customer Activity":
    hero(
        "CUSTOMER ACTIVITY",
        "See how customers engage with their cards.",
        "Explore purchasing activity using two indicators: purchase frequency and number of purchase transactions."
    )
    counts = result["activity_counts"].reindex(ACTIVITY_ORDER).fillna(0)
    total = len(customer)
    cols = st.columns(5)
    for col, cat in zip(cols, ACTIVITY_ORDER):
        col.metric(cat, f"{int(counts[cat]):,}", f"{counts[cat]/total*100:.2f}%")

    left, right = st.columns([1, 1.15])
    with left:
        section("Activity category distribution")
        d = counts.rename_axis("Activity").reset_index(name="Customers")
        fig = px.pie(
            d, names="Activity", values="Customers", hole=.62,
            color="Activity", color_discrete_map=ACTIVITY_COLORS
        )
        fig.update_traces(textposition="inside", textinfo="percent")
        fig = style_fig(fig, 390)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        section("Purchase frequency vs transactions")
        sample = result["profile"].sample(
            min(2500, len(result["profile"])), random_state=42
        ).copy()
        sample["Activity"] = customer.loc[sample.index, "Activity_Category"].values
        fig = px.scatter(
            sample, x="PURCHASES_FREQUENCY", y="PURCHASES_TRX",
            color="Activity", opacity=.55, render_mode="webgl",
            color_discrete_map=ACTIVITY_COLORS
        )
        fig = style_fig(fig, 390)
        st.plotly_chart(fig, use_container_width=True)

    section("Activity profile", "Median financial and purchasing characteristics")
    act_names = [x for x in ACTIVITY_ORDER if x in result["activity_profile"].index]
    selected_activity = st.selectbox("Choose activity category", act_names)
    act_profile = result["activity_profile"].loc[selected_activity]
    st.dataframe(
        act_profile.rename("Median value").to_frame().round(3),
        use_container_width=True
    )

    section("Activity composition across K-Means clusters", "Percentage within each cluster")
    cross = result["activity_cross"]
    pct = cross.div(cross.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for category in ACTIVITY_ORDER:
        if category in pct.columns:
            fig.add_trace(go.Bar(
                name=category, x=[f"Cluster {i}" for i in pct.index],
                y=pct[category], marker_color=ACTIVITY_COLORS[category]
            ))
    fig.update_layout(barmode="stack", yaxis_title="Customers (%)", xaxis_title="")
    fig = style_fig(fig, 370)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("No Purchase does not mean churn. Inconsistent Data identifies seven records where purchase frequency and transaction count disagree.")

# ------------------------------------------------------------
# PAGE: ASSOCIATION RULES
# ------------------------------------------------------------
elif page == "Association Rules":
    hero(
        "ASSOCIATION RULE MINING",
        "Discover behavioral patterns that occur together.",
        "FP-Growth identifies recurring combinations of customer behavior categories. Explore the final rules using support, confidence, and lift."
    )
    rules = result["rules"].copy()
    frequent = result["frequent"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Minimum support", "0.10")
    c2.metric("Frequent itemsets", f"{len(frequent):,}")
    c3.metric("Final association rules", f"{len(rules):,}")
    c4.metric("Maximum lift", f"{rules['lift'].max():.3f}" if len(rules) else "—")

    f1, f2 = st.columns(2)
    with f1:
        min_conf = st.slider("Minimum confidence", 0.60, 1.00, 0.60, 0.05)
    with f2:
        min_lift = st.slider("Minimum lift", 1.50, 3.00, 1.50, 0.05)
    filtered = rules[
        (rules["confidence"] >= min_conf) &
        (rules["lift"] >= min_lift)
    ].sort_values("lift", ascending=False)

    left, right = st.columns([1.15, 1])
    with left:
        section("Rules ranked by lift")
        if len(filtered):
            chart_data = filtered.sort_values("lift", ascending=True)
            fig = px.bar(
                chart_data, x="lift", y="Rule", orientation="h",
                text="lift", color="lift",
                color_continuous_scale=["#A9C9ED", "#3976C5"]
            )
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
            fig.update_layout(coloraxis_showscale=False)
            fig = style_fig(fig, max(350, min(650, 42*len(filtered)+90)))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Tidak ada aturan yang memenuhi filter saat ini.")
    with right:
        section("Support and confidence")
        if len(filtered):
            fig = px.scatter(
                filtered, x="support", y="confidence", size="lift",
                color="lift", hover_name="Rule",
                color_continuous_scale=["#A9C9ED", "#3976C5"], size_max=30
            )
            fig = style_fig(fig, 390)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Atur ulang filter untuk melihat pola.")
    section("Association rule details")
    display_cols = ["Antecedent", "Consequent", "support", "confidence", "lift"]
    st.dataframe(filtered[display_cols].round(3), hide_index=True, use_container_width=True)
    st.download_button(
        "Download filtered rules",
        filtered[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="credinsight_association_rules.csv",
        mime="text/csv"
    )
    insight(
        "How to read the metrics",
        "Support shows how frequently both sides occur together. Confidence is the proportion of customers with the antecedent who also have the consequent. Lift above 1 indicates a positive association relative to the consequent's baseline frequency. Association does not establish causality."
    )


# ------------------------------------------------------------
# PAGE: CUSTOMER EXPLORER
# ------------------------------------------------------------
elif page == "Customer Explorer":

    st.markdown("""
    <div style="
        background: linear-gradient(115deg, #244A78 0%, #3976C5 65%, #75A9E5 100%);
        padding: 30px 34px;
        border-radius: 22px;
        color: white;
        position: relative;
        overflow: hidden;
        margin-bottom: 25px;
    ">
        <div style="font-size: 11px; letter-spacing: 2px; font-weight: 700; opacity: .8;">
            CUSTOMER INTELLIGENCE · CUSTOMER 360
        </div>
        <div style="font-size: 30px; font-weight: 800; margin-top: 9px;">
            Know your customer better.
        </div>
        <div style="font-size: 14px; opacity: .85; margin-top: 8px;">
            A complete view of customer identity, financial behavior, and segment position.
        </div>
        <div style="
            position:absolute; right:-35px; top:-85px;
            width:230px; height:230px;
            border:1px solid rgba(255,255,255,.18);
            border-radius:50%;
        "></div>
        <div style="
            position:absolute; right:55px; top:45px;
            width:115px; height:115px;
            border:1px solid rgba(255,255,255,.18);
            border-radius:50%;
        "></div>
    </div>
    """, unsafe_allow_html=True)

    # CUSTOMER SEARCH
    section("Find a customer", "Search using the unique customer ID")

    search_col, info_col = st.columns([1.5, 1])

    with search_col:
        search_id = st.text_input(
            "Customer ID",
            placeholder="Example: C10005",
            key="customer_explorer_search"
        )

    with info_col:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        st.caption(f"Total available customers: {len(customer):,}")

    ids = sorted(customer["CUST_ID"].dropna().astype(str).unique())

    if search_id.strip():
        matches = [
            x for x in ids
            if search_id.strip().lower() in x.lower()
        ]
    else:
        matches = []

    if not matches:
        st.info("Masukkan Customer ID untuk membuka profil pelanggan.")
    else:
        chosen = st.selectbox(
            "Select matching customer",
            matches[:100],
            key="customer_explorer_selected"
        )

        row = customer.loc[
            customer["CUST_ID"].astype(str) == chosen
        ].iloc[0]

        # CUSTOMER PROFILE HEADER
        st.markdown(f"""
        <div style="
            background:#FFFFFF;
            border:1px solid #DCE6F2;
            border-radius:20px;
            padding:22px 25px;
            margin-top:12px;
            margin-bottom:20px;
            box-shadow:0 5px 20px rgba(36,74,120,.045);
        ">
            <div style="display:flex; align-items:center; gap:17px;">
                <div style="
                    width:62px; height:62px; min-width:62px;
                    border-radius:18px;
                    background:linear-gradient(145deg,#DCEBFC,#A9C9ED);
                    display:flex; align-items:center; justify-content:center;
                    color:#244A78; font-size:25px; font-weight:800;
                ">C</div>
                <div style="flex:1;">
                    <div style="font-size:11px; color:#71839A; letter-spacing:1.5px; font-weight:700;">
                        CUSTOMER PROFILE
                    </div>
                    <div style="font-size:23px; color:#244A78; font-weight:800; margin-top:3px;">
                        {chosen}
                    </div>
                    <div style="font-size:13px; color:#71839A;">
                        Credit Card Customer
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        segment = str(row["Segment"])
        activity = str(row["Activity_Category"])

        segment_color = SEGMENT_COLORS.get(segment, "#3976C5")
        activity_color = ACTIVITY_COLORS.get(activity, "#71839A")

        st.markdown(f"""
        <div style="display:flex; gap:12px; flex-wrap:wrap; margin-bottom:20px;">
            <div style="
                background:#EAF2FF; color:{segment_color};
                border-radius:30px; padding:9px 16px;
                font-size:12px; font-weight:700;
            ">SEGMENT · {segment}</div>
            <div style="
                background:#F1F5FA; color:{activity_color};
                border-radius:30px; padding:9px 16px;
                font-size:12px; font-weight:700;
            ">ACTIVITY · {activity}</div>
        </div>
        """, unsafe_allow_html=True)

        # KEY FINANCIAL INDICATORS
        section("Financial snapshot", "Key indicators from the selected customer")

        balance = float(row["BALANCE"])
        credit_limit = float(row["CREDIT_LIMIT"])
        payments = float(row["PAYMENTS"])
        transactions = int(row["PURCHASES_TRX"])
        purchase_frequency = float(row["PURCHASES_FREQUENCY"])

        k1, k2, k3, k4 = st.columns(4)

        k1.metric("Current balance", f"${balance:,.2f}")
        k2.metric("Credit limit", f"${credit_limit:,.2f}")
        k3.metric("Total payments", f"${payments:,.2f}")
        k4.metric("Purchase transactions", f"{transactions:,}")

        # TABS
        tab_overview, tab_behavior, tab_benchmark, tab_record = st.tabs([
            "Overview",
            "Financial Behavior",
            "Segment Benchmark",
            "Full Record"
        ])

        # ----------------------------------------------------
        # TAB 1: OVERVIEW
        # ----------------------------------------------------
        with tab_overview:

            left, right = st.columns([1, 1])

            with left:
                section("Credit utilization", "Balance relative to credit limit")

                utilization = (
                    balance / credit_limit * 100
                    if credit_limit > 0 else 0
                )

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=min(utilization, 100),
                    number={
                        "suffix": "%",
                        "font": {"size": 34, "color": "#244A78"}
                    },
                    title={
                        "text": "Credit utilization",
                        "font": {"size": 14, "color": "#71839A"}
                    },
                    gauge={
                        "axis": {"range": [0, 100], "ticksuffix": "%"},
                        "bar": {"color": "#3976C5"},
                        "bgcolor": "#EAF2FF",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 30], "color": "#E4F3F0"},
                            {"range": [30, 70], "color": "#FFF1D9"},
                            {"range": [70, 100], "color": "#FCE6E2"}
                        ]
                    }
                ))

                fig = style_fig(fig, 290)
                fig.update_layout(margin=dict(l=25, r=25, t=55, b=15))
                st.plotly_chart(fig, use_container_width=True)

                if credit_limit > 0 and utilization > 100:
                    st.caption("Balance exceeds the recorded credit limit.")
                else:
                    st.caption("Calculated as Balance / Credit Limit × 100.")

            with right:
                section("Purchase activity", "Customer purchasing frequency")

                activity_data = pd.DataFrame({
                    "Indicator": [
                        "Purchase frequency",
                        "One-off frequency",
                        "Installment frequency"
                    ],
                    "Value": [
                        row["PURCHASES_FREQUENCY"],
                        row["ONEOFF_PURCHASES_FREQUENCY"],
                        row["PURCHASES_INSTALLMENTS_FREQUENCY"]
                    ]
                })

                fig = px.bar(
                    activity_data,
                    x="Value",
                    y="Indicator",
                    orientation="h",
                    color="Value",
                    color_continuous_scale=["#A9C9ED", "#3976C5"],
                    text="Value"
                )
                fig.update_traces(
                    texttemplate="%{text:.2f}",
                    textposition="outside",
                    cliponaxis=False
                )
                fig.update_layout(coloraxis_showscale=False)
                fig = style_fig(fig, 290)
                fig.update_xaxes(range=[0, 1.12])
                st.plotly_chart(fig, use_container_width=True)

            section("Customer highlights", "A quick interpretation of the selected record")

            h1, h2, h3 = st.columns(3)

            with h1:
                insight(
                    "Purchasing activity",
                    f"This customer has {transactions:,} purchase transactions and a purchase frequency of {purchase_frequency:.3f}."
                )

            with h2:
                insight(
                    "Credit position",
                    f"The recorded balance is ${balance:,.2f}, against a credit limit of ${credit_limit:,.2f}."
                )

            with h3:
                insight(
                    "Payment behavior",
                    f"Total recorded payments are ${payments:,.2f}. Full payment ratio: {row['PRC_FULL_PAYMENT']:.2f}."
                )

        # ----------------------------------------------------
        # TAB 2: FINANCIAL BEHAVIOR
        # ----------------------------------------------------
        with tab_behavior:

            section("Spending composition", "Breakdown of the customer's purchase behavior")

            purchase_data = pd.DataFrame({
                "Purchase type": [
                    "One-off purchases",
                    "Installment purchases",
                    "Cash advance"
                ],
                "Amount": [
                    row["ONEOFF_PURCHASES"],
                    row["INSTALLMENTS_PURCHASES"],
                    row["CASH_ADVANCE"]
                ]
            })

            left, right = st.columns([1.15, 1])

            with left:
                fig = px.bar(
                    purchase_data,
                    x="Purchase type",
                    y="Amount",
                    color="Purchase type",
                    text="Amount",
                    color_discrete_sequence=[
                        "#3976C5", "#75A9E5", "#329D9C"
                    ]
                )
                fig.update_traces(
                    texttemplate="$%{text:,.0f}",
                    textposition="outside",
                    cliponaxis=False
                )
                fig = style_fig(fig, 360)
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            with right:
                section("Payment composition", "Payments and minimum payments")

                payment_data = pd.DataFrame({
                    "Payment type": [
                        "Payments",
                        "Minimum payments"
                    ],
                    "Amount": [
                        row["PAYMENTS"],
                        row["MINIMUM_PAYMENTS"]
                    ]
                })

                fig = px.pie(
                    payment_data,
                    names="Payment type",
                    values="Amount",
                    hole=.62,
                    color_discrete_sequence=["#3976C5", "#A9C9ED"]
                )
                fig.update_traces(
                    textposition="inside",
                    textinfo="percent+label"
                )
                fig = style_fig(fig, 360)
                st.plotly_chart(fig, use_container_width=True)

            section("Transaction details", "Additional financial indicators")

            details = st.columns(4)
            details[0].metric(
                "Cash advance transactions",
                f"{int(row['CASH_ADVANCE_TRX']):,}"
            )
            details[1].metric(
                "Cash advance frequency",
                f"{row['CASH_ADVANCE_FREQUENCY']:.3f}"
            )
            details[2].metric(
                "Full payment ratio",
                f"{row['PRC_FULL_PAYMENT']:.3f}"
            )
            details[3].metric(
                "Customer tenure",
                f"{row['TENURE']:.0f} months"
            )

        # ----------------------------------------------------
        # TAB 3: SEGMENT BENCHMARK
        # ----------------------------------------------------
        with tab_benchmark:

            section(
                "Compare with customer segment",
                "Selected customer versus the median of their K-Means segment"
            )

            cluster_id = int(row["KMeans_Cluster"])
            segment_median = result["median_km"][cluster_id]

            benchmark_options = {
                "Balance": "BALANCE",
                "Purchase transactions": "PURCHASES_TRX",
                "Purchase frequency": "PURCHASES_FREQUENCY",
                "Payments": "PAYMENTS",
                "Cash advance": "CASH_ADVANCE",
                "Credit limit": "CREDIT_LIMIT"
            }

            selected_metric = st.selectbox(
                "Choose financial indicator",
                list(benchmark_options.keys()),
                key="customer_benchmark_metric"
            )

            metric_col = benchmark_options[selected_metric]
            customer_value = float(row[metric_col])
            median_value = float(segment_median[metric_col])

            benchmark_data = pd.DataFrame({
                "Comparison": [
                    "Selected customer",
                    "Segment median"
                ],
                "Value": [
                    customer_value,
                    median_value
                ]
            })

            fig = px.bar(
                benchmark_data,
                x="Comparison",
                y="Value",
                color="Comparison",
                text="Value",
                color_discrete_sequence=["#3976C5", "#A9C9ED"]
            )
            fig.update_traces(
                texttemplate="%{text:,.2f}",
                textposition="outside",
                cliponaxis=False
            )
            fig = style_fig(fig, 370)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            if median_value != 0:
                difference = (
                    (customer_value - median_value)
                    / abs(median_value) * 100
                )
                st.metric(
                    "Difference from segment median",
                    f"{difference:+.2f}%"
                )
            else:
                st.metric(
                    "Difference from segment median",
                    "Not available"
                )

            st.caption(
                "The comparison uses the median of the customer's K-Means segment, "
                "not the median of all customers. A higher value does not automatically "
                "indicate better or worse financial behavior."
            )

        # ----------------------------------------------------
        # TAB 4: FULL RECORD
        # ----------------------------------------------------
        with tab_record:

            section("Complete customer information", "Original dataset values")

            st.dataframe(
                row.to_frame("Value"),
                use_container_width=True
            )

            st.download_button(
                "Download customer report",
                row.to_frame("Value").to_csv().encode("utf-8"),
                file_name=f"{chosen}_customer_report.csv",
                mime="text/csv",
                use_container_width=True
            )
            
# ------------------------------------------------------------
# PAGE: MY COLLECTION
# ------------------------------------------------------------
elif page == "Saved Insights":
    hero(
        "SAVED INSIGHTS",
        "Your insights, all in one place.",
        "Access important customer insights that you have saved."
    )
    st.info("Belum ada insight yang disimpan.")
    st.caption("Insight yang disimpan nantinya akan muncul di halaman ini.")

elif page == "Favorite Analyses":
    hero(
        "FAVORITE ANALYSES",
        "Your go-to analyses.",
        "Keep your most useful analytical views close at hand."
    )
    st.info("Belum ada analisis favorit.")
    st.caption("Analisis yang ditandai sebagai favorit nantinya akan muncul di sini.")

elif page == "Recent Activity":
    hero(
        "RECENT ACTIVITY",
        "Your workspace history.",
        "Review your recent activities in CREDINSIGHT."
    )
    st.info("Belum ada aktivitas terbaru.")
    st.caption("Riwayat aktivitas akan ditampilkan di halaman ini.")

st.markdown(
    '<div class="ci-footer">CREDINSIGHT · Credit Card Customer Analytics · Customer behavior analytics, made clearer.</div>',
    unsafe_allow_html=True
)
