import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import re

# ============================================================
# CREDINSIGHT | Credit Card Customer Analytics
# Based on the supplied fp_ads notebook (8950 customers)
# ============================================================

st.set_page_config(
    page_title="CREDINSIGHT | Customer Analytics",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------- THEME ---------------------------
PALETTE = {
    "blue": "#3976C5",
    "blue_dark": "#244A78",
    "blue_mid": "#75A9E5",
    "blue_soft": "#A9C9ED",
    "blue_pale": "#EAF2FF",
    "blue_wash": "#F3F7FD",
    "teal": "#329D9C",
    "coral": "#E46F55",
    "amber": "#E8A34A",
    "ink": "#24364B",
    "muted": "#71839A",
    "line": "#DCE6F2",
    "white": "#FFFFFF",
    "bg": "#F4F7FB",
}
CLUSTER_COLORS = {
    "Active Installment Buyers": PALETTE["blue"],
    "Low Activity Customers": PALETTE["blue_soft"],
    "Cash Advance-Oriented Customers": PALETTE["teal"],
}
ACTIVITY_COLORS = {
    "High Activity": PALETTE["blue"],
    "Moderate Activity": PALETTE["blue_mid"],
    "No Purchase": PALETTE["coral"],
    "Low Activity": PALETTE["teal"],
    "Inconsistent Data": PALETTE["amber"],
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
  --ci-blue:#3976C5; --ci-dark:#244A78; --ci-soft:#A9C9ED;
  --ci-pale:#EAF2FF; --ci-bg:#F4F7FB; --ci-ink:#24364B;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:var(--ci-bg); color:var(--ci-ink); }
[data-testid="stHeader"] { background:rgba(244,247,251,.88); }
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#EAF2FF 0%,#F7FAFF 100%);
  border-right:1px solid #DCE6F2;
}
[data-testid="stSidebar"] > div { padding-top:1.2rem; }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:#244A78; letter-spacing:-.035em; }
h1 { font-weight:800 !important; }
h2,h3 { font-weight:700 !important; }
p, label, span { color:inherit; }
div[data-testid="stMetric"] {
  background:#fff; border:1px solid #E1EAF4; border-radius:18px;
  padding:17px 19px; box-shadow:0 5px 18px rgba(40,80,130,.045);
}
div[data-testid="stMetricLabel"] { color:#71839A; font-size:.78rem; font-weight:700; }
div[data-testid="stMetricValue"] { color:#244A78; font-family:'Manrope',sans-serif; }
.stButton > button, .stDownloadButton > button {
  border-radius:999px; border:1px solid #3976C5; background:#3976C5;
  color:#fff; font-weight:700; padding:.55rem 1.2rem;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  background:#244A78; border-color:#244A78; color:#fff;
}
div[data-testid="stDataFrame"] { border:1px solid #DCE6F2; border-radius:14px; overflow:hidden; }
div[data-testid="stPlotlyChart"] { background:#fff; border:1px solid #E1EAF4; border-radius:18px; padding:8px; }
[data-testid="stSelectbox"] div, [data-testid="stTextInput"] input { border-radius:12px; }
hr { border-color:#DCE6F2; }
.ci-brand { display:flex; align-items:center; gap:11px; margin:0 0 22px 4px; }
.ci-mark { width:42px;height:42px;border-radius:14px;background:linear-gradient(145deg,#3976C5,#75A9E5);
display:flex;align-items:center;justify-content:center;color:white;font-family:Manrope;font-weight:800;font-size:19px;
box-shadow:0 7px 16px rgba(57,118,197,.22); }
.ci-brand-name { font-family:Manrope,sans-serif;font-weight:800;color:#244A78;font-size:18px;line-height:1.05; }
.ci-brand-sub { color:#7890AD;font-size:9px;letter-spacing:1.5px;font-weight:700;margin-top:4px; }
.ci-hero {
 position:relative; overflow:hidden; border-radius:26px; padding:30px 34px;
 background:linear-gradient(112deg,#3976C5 0%,#5D96D6 54%,#A9C9ED 100%);
 color:white; min-height:190px; margin-bottom:24px;
 box-shadow:0 12px 28px rgba(57,118,197,.16);
}
.ci-hero:before {
 content:""; position:absolute; width:330px;height:330px;border:1px solid rgba(255,255,255,.32);
 border-radius:50%; right:7%;top:-155px;
}
.ci-hero:after {
 content:""; position:absolute; width:210px;height:210px;border:1px solid rgba(255,255,255,.28);
 border-radius:50%; right:13%;top:-92px;
}
.ci-orb { position:absolute; border-radius:50%; background:rgba(255,255,255,.13); }
.ci-orb.one { width:100px;height:100px;right:8%;bottom:-40px; }
.ci-orb.two { width:42px;height:42px;right:27%;top:28px;background:rgba(255,255,255,.18); }
.ci-hero-content { position:relative;z-index:2;max-width:760px; }
.ci-eyebrow { font-size:10px;letter-spacing:2px;font-weight:700;opacity:.88;margin-bottom:12px; }
.ci-hero h1 { color:white !important;font-size:clamp(27px,3vw,40px);line-height:1.12;margin:0 0 10px 0; }
.ci-hero p { color:#F1F7FF;margin:0;font-size:14px;max-width:650px; }
.ci-section { display:flex;align-items:center;justify-content:space-between;margin:22px 0 12px; }
.ci-section h3 { margin:0;font-size:19px; }
.ci-section small { color:#8295AC;font-weight:600; }
.ci-insight {
 background:linear-gradient(110deg,#FFFFFF 0%,#F0F6FF 100%);
 border:1px solid #DCE8F6;border-radius:18px;padding:18px 20px;
 box-shadow:0 5px 18px rgba(40,80,130,.04);
}
.ci-insight-label { color:#3976C5;font-size:10px;letter-spacing:1.5px;font-weight:800;margin-bottom:7px; }
.ci-insight-title { color:#244A78;font-family:Manrope;font-weight:800;font-size:17px;margin-bottom:5px; }
.ci-insight-copy { color:#71839A;font-size:13px;line-height:1.55; }
.ci-pill { display:inline-block;background:#EAF2FF;color:#3976C5;border-radius:999px;padding:5px 10px;font-size:10px;font-weight:800;letter-spacing:.7px; }
.ci-footer { color:#91A1B5;font-size:11px;text-align:center;padding:24px 0 8px; }
[data-testid="stSidebar"] .stRadio label { padding:7px 9px;border-radius:10px; }
[data-testid="stSidebar"] .stRadio label:hover { background:#DFEBFA; }
@media(max-width:700px) {
 .ci-hero {padding:23px 22px;min-height:175px;}
 .block-container {padding-left:1rem;padding-right:1rem;}
}
</style>
""", unsafe_allow_html=True)

# ---------------------- STATIC NOTEBOOK RESULTS ----------------------
TOTAL_CUSTOMERS = 8950
KMEANS_COUNTS = {"Active Installment Buyers":1299, "Low Activity Customers":1239, "Cash Advance-Oriented Customers":6412}
AHC_COUNTS = {"Active Installment Buyers":1478, "Low Activity Customers":1503, "Cash Advance-Oriented Customers":5969}
ACTIVITY_COUNTS = {
    "High Activity":2916, "Moderate Activity":2482, "No Purchase":2040,
    "Low Activity":1505, "Inconsistent Data":7
}
KMEANS_PROFILE = pd.DataFrame({
    "Active Installment Buyers":[89.710,1.0,95.140,451.100,0,0.92,0.08,0.75,0,0,14,4000,1083.30,164.49,0.83,12],
    "Low Activity Customers":[26.220,0.36,0,0,0,0.17,0,0,0,0,2,2700,325.97,129.31,0,12],
    "Cash Advance-Oriented Customers":[1376.710,1,52.870,49.980,224.260,0.42,0.08,0.08,0.08,1,7,3000,934.05,491.65,0,12]
}, index=["BALANCE","BALANCE_FREQUENCY","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES","CASH_ADVANCE","PURCHASES_FREQUENCY","ONEOFF_PURCHASES_FREQUENCY","PURCHASES_INSTALLMENTS_FREQUENCY","CASH_ADVANCE_FREQUENCY","CASH_ADVANCE_TRX","PURCHASES_TRX","CREDIT_LIMIT","PAYMENTS","MINIMUM_PAYMENTS","PRC_FULL_PAYMENT","TENURE"])
AHC_PROFILE = pd.DataFrame({
    "Active Installment Buyers":[94.26,1,149.97,451.73,0,.92,.08,.75,0,0,14,4000,1134.37,167.31,.80,12],
    "Low Activity Customers":[45.87,.45,0,0,0,.17,0,0,0,0,2,3000,435.01,146.20,0,12],
    "Cash Advance-Oriented Customers":[1456.40,1,45.65,36.50,259.61,.42,.08,.08,.08,2,6,3000,903.64,523.09,0,12]
}, index=KMEANS_PROFILE.index)
ACTIVITY_PROFILE = pd.DataFrame({
    "High Activity":[750.34,521.30,605.16,0,1380.29,274.61,0],
    "Inconsistent Data":[72.43,0,0,0,284.73,227.92,0],
    "Low Activity":[641.28,110,0,0,532.74,309.03,0],
    "Moderate Activity":[433.75,99,183,0,674.91,223,0],
    "No Purchase":[1456.89,0,0,1206.72,763.25,470.70,0]
}, index=["BALANCE","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES","CASH_ADVANCE","PAYMENTS","MINIMUM_PAYMENTS","PRC_FULL_PAYMENT"])
RULES = [
("Low_Purchase_Frequency","Low_OneOff",.113,.616,2.372),
("No_Purchase","No_Installment",.228,1.000,2.284),
("High_Installment","High_Purchase_Frequency",.235,.835,2.171),
("High_Purchase_Frequency","High_Installment",.235,.611,2.171),
("No_Purchase","Low_Cash_Advance",.144,.631,2.112),
("No_Purchase","No_OneOff",.228,1.000,2.080),
("Low_Balance","No_Cash_Advance",.220,.878,1.698),
("High_OneOff","High_Purchase_Frequency",.166,.638,1.660),
("Low_Purchase_Frequency","No_Installment",.132,.716,1.635),
("Low_Cash_Advance","No_Installment",.198,.663,1.514),
]
RULES_DF = pd.DataFrame(RULES, columns=["antecedents","consequents","support","confidence","lift"])
RULES_DF["rule"] = RULES_DF["antecedents"].str.replace("_"," ") + " → " + RULES_DF["consequents"].str.replace("_"," ")
ARI = 0.7847
MODEL_METRICS = pd.DataFrame({
    "Method":["K-Means","AHC"],
    "Silhouette":[.411,.361],
    "Davies-Bouldin":[1.024,1.156],
    "Calinski-Harabasz":[3760.955,3327.802]
})

# ---------------------- DATA LOADING ----------------------
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

def read_csv_if_exists(filename):
    p = DATA_DIR / filename
    if p.exists():
        try:
            return pd.read_csv(p)
        except Exception:
            return None
    return None

customers = read_csv_if_exists("customers.csv")
segments = read_csv_if_exists("customer_segments.csv")
activities = read_csv_if_exists("customer_activity.csv")
cluster_profiles_file = read_csv_if_exists("cluster_profiles.csv")
rules_file = read_csv_if_exists("association_rules.csv")

def load_upload(uploaded):
    if uploaded is None:
        return None
    try:
        return pd.read_csv(uploaded)
    except Exception as e:
        st.sidebar.error(f"Gagal membaca CSV: {e}")
        return None

# ---------------------- SIDEBAR ----------------------
with st.sidebar:
    st.markdown("""
    <div class="ci-brand">
      <div class="ci-mark">C</div>
      <div><div class="ci-brand-name">CREDINSIGHT</div>
      <div class="ci-brand-sub">CUSTOMER INTELLIGENCE</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="ci-pill">ANALYTICS WORKSPACE</div>', unsafe_allow_html=True)
    page = st.radio(
        "NAVIGATION",
        ["Overview","Customer Segmentation","Customer Activity","Association Rules","Customer Explorer"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("**DATA CONNECTION**")
    with st.expander("Upload customer data", expanded=False):
        st.caption("CSV opsional. Simpan file di folder `data/` untuk deployment GitHub, atau unggah di sini.")
        up_customers = st.file_uploader("customers.csv", type="csv", key="customers")
        up_segments = st.file_uploader("customer_segments.csv", type="csv", key="segments")
        up_activities = st.file_uploader("customer_activity.csv", type="csv", key="activities")
        up_rules = st.file_uploader("association_rules.csv", type="csv", key="rules")
    customers = load_upload(up_customers) if up_customers else customers
    segments = load_upload(up_segments) if up_segments else segments
    activities = load_upload(up_activities) if up_activities else activities
    rules_file = load_upload(up_rules) if up_rules else rules_file
    st.markdown("---")
    st.caption("CREDINSIGHT · Credit Card Customer Analytics")
    st.caption("Analytical results based on the supplied notebook.")

# ---------------------- HELPERS ----------------------
def hero(eyebrow, title, subtitle):
    st.markdown(f"""
    <section class="ci-hero">
      <div class="ci-orb one"></div><div class="ci-orb two"></div>
      <div class="ci-hero-content">
        <div class="ci-eyebrow">{eyebrow}</div>
        <h1>{title}</h1><p>{subtitle}</p>
      </div>
    </section>
    """, unsafe_allow_html=True)

def section(title, note=None):
    note_html = f"<small>{note}</small>" if note else ""
    st.markdown(f'<div class="ci-section"><h3>{title}</h3>{note_html}</div>', unsafe_allow_html=True)

def insight(title, copy, label="BUSINESS INSIGHT"):
    st.markdown(f"""
    <div class="ci-insight">
      <div class="ci-insight-label">{label}</div>
      <div class="ci-insight-title">{title}</div>
      <div class="ci-insight-copy">{copy}</div>
    </div>""", unsafe_allow_html=True)

def plot_layout(fig, height=380):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans",color=PALETTE["ink"],size=12),
        margin=dict(l=20,r=20,t=48,b=25),
        legend=dict(orientation="h",y=1.12,x=0),
        hoverlabel=dict(bgcolor="#FFFFFF",font_color=PALETTE["ink"]),
    )
    fig.update_xaxes(showgrid=True,gridcolor="#EDF2F8",zeroline=False)
    fig.update_yaxes(showgrid=True,gridcolor="#EDF2F8",zeroline=False)
    return fig

def money(x):
    try: return f"Rp {float(x):,.2f}"
    except: return str(x)

def normalize_id_col(frame):
    if frame is None: return None
    frame = frame.copy()
    if "CUST_ID" not in frame.columns:
        return frame
    frame["CUST_ID"] = frame["CUST_ID"].astype(str)
    return frame

customers = normalize_id_col(customers)
segments = normalize_id_col(segments)
activities = normalize_id_col(activities)

def merged_customer_data():
    frames = [x for x in [customers,segments,activities] if x is not None and "CUST_ID" in x.columns]
    if not frames:
        return None
    out = frames[0].copy()
    for frame in frames[1:]:
        cols = [c for c in frame.columns if c == "CUST_ID" or c not in out.columns]
        out = out.merge(frame[cols], on="CUST_ID", how="left")
    return out

def download_df(frame, name):
    st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv")

# ---------------------- OVERVIEW ----------------------
if page == "Overview":
    hero("CUSTOMER INTELLIGENCE PLATFORM","Every customer tells a story.",
         "Explore customer segments, understand purchasing activity, and discover behavioral patterns from credit card data.")
    st.markdown('<div class="ci-section"><h3>Customer at a glance</h3><small>Dataset snapshot · 8,950 observations</small></div>',unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total customers",f"{TOTAL_CUSTOMERS:,}")
    c2.metric("Customer segments","3")
    c3.metric("Activity categories","5")
    c4.metric("Selected association rules","10")
    left,right = st.columns([1.05,1])
    with left:
        section("Customer segment distribution","K-Means · RobustScaler · K=3")
        d = pd.DataFrame({"Segment":list(KMEANS_COUNTS.keys()),"Customers":list(KMEANS_COUNTS.values())})
        fig=px.pie(d,names="Segment",values="Customers",hole=.66,color="Segment",
                   color_discrete_map=CLUSTER_COLORS)
        fig.update_traces(textposition="inside",textinfo="percent",hole=.66)
        fig=plot_layout(fig,360)
        fig.update_layout(showlegend=True,legend=dict(orientation="v",x=1.02,y=.5))
        st.plotly_chart(fig,use_container_width=True)
    with right:
        section("Customer activity mix","Rule-based classification")
        d=pd.DataFrame({"Activity":list(ACTIVITY_COUNTS.keys()),"Customers":list(ACTIVITY_COUNTS.values())})
        fig=px.bar(d,x="Customers",y="Activity",orientation="h",text="Customers",
                   color="Activity",color_discrete_map=ACTIVITY_COLORS)
        fig.update_traces(textposition="outside",cliponaxis=False)
        fig=plot_layout(fig,360)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig,use_container_width=True)
    section("What stands out","Selected findings from the analysis")
    a,b,c=st.columns(3)
    with a:
        insight("71.64% belong to the largest segment","Cash Advance-Oriented Customers represent the largest K-Means segment (6,412 customers).")
    with b:
        insight("32.58% are highly active","High Activity is the largest rule-based activity category (2,916 customers).")
    with c:
        insight("Lift reaches 2.372","Low Purchase Frequency is associated with Low One-Off transactions in the strongest selected rule.")
    st.caption("Note: 'No Purchase' means no purchase activity was observed under the defined indicators; it is not a churn label.")

# ---------------------- SEGMENTATION ----------------------
elif page == "Customer Segmentation":
    hero("CUSTOMER SEGMENTATION","Understand the shape of your customer base.",
         "Compare clustering approaches and explore the behavioral profiles behind each customer segment.")
    model=st.radio("Clustering method",["K-Means","Agglomerative Hierarchical Clustering (AHC)"],horizontal=True)
    is_k=model=="K-Means"
    counts=KMEANS_COUNTS if is_k else AHC_COUNTS
    prof=KMEANS_PROFILE if is_k else AHC_PROFILE
    if cluster_profiles_file is not None:
        st.caption("A cluster profile CSV was found in the data folder; built-in notebook medians remain the fallback.")
    metricrow=st.columns(4)
    row=MODEL_METRICS.iloc[0 if is_k else 1]
    metricrow[0].metric("Silhouette",f"{row['Silhouette']:.3f}")
    metricrow[1].metric("Davies-Bouldin",f"{row['Davies-Bouldin']:.3f}")
    metricrow[2].metric("Calinski-Harabasz",f"{row['Calinski-Harabasz']:,.3f}")
    metricrow[3].metric("ARI vs other model",f"{ARI:.4f}")
    left,right=st.columns([1,1.15])
    with left:
        section("Segment distribution")
        d=pd.DataFrame({"Segment":list(counts.keys()),"Customers":list(counts.values())})
        fig=px.bar(d,x="Customers",y="Segment",orientation="h",text="Customers",
                   color="Segment",color_discrete_map=CLUSTER_COLORS)
        fig.update_traces(textposition="outside",cliponaxis=False)
        fig=plot_layout(fig,350); fig.update_layout(showlegend=False)
        st.plotly_chart(fig,use_container_width=True)
    with right:
        section("Cluster profile","Median values · original scale")
        features=["BALANCE","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES","CASH_ADVANCE","PAYMENTS","PURCHASES_TRX"]
        heat=prof.loc[features].copy()
        # Normalize rows only for visual comparison; retain original profile table below.
        z=heat.apply(lambda r:(r-r.mean())/(r.std(ddof=0) if r.std(ddof=0)>0 else 1),axis=1)
        fig=px.imshow(z,aspect="auto",color_continuous_scale=["#EAF2FF","#FFFFFF","#3976C5"],
                      labels=dict(x="Customer segment",y="Feature",color="Relative level"))
        fig=plot_layout(fig,350)
        st.plotly_chart(fig,use_container_width=True)
    section("Detailed segment profile","Median customer characteristics")
    st.dataframe(prof.round(3),use_container_width=True)
    st.markdown("---")
    section("Model comparison","Both methods use RobustScaler and three clusters")
    st.dataframe(MODEL_METRICS.round(3),hide_index=True,use_container_width=True)
    insight("K-Means performs better on the reported internal metrics",
            "K-Means has a higher Silhouette and Calinski-Harabasz score, and a lower Davies-Bouldin score than AHC. ARI 0.7847 indicates substantial agreement between the two clusterings; it is not a percentage of identical customer labels.")

# ---------------------- ACTIVITY ----------------------
elif page == "Customer Activity":
    hero("CUSTOMER ACTIVITY","See how customers engage with their cards.",
         "A rule-based view of purchase frequency and transaction volume, complemented by customer financial behavior.")
    act_order=["High Activity","Moderate Activity","No Purchase","Low Activity","Inconsistent Data"]
    d=pd.DataFrame({"Activity":act_order,"Customers":[ACTIVITY_COUNTS[x] for x in act_order]})
    a,b=st.columns([1,1.15])
    with a:
        section("Activity category distribution")
        fig=px.pie(d,names="Activity",values="Customers",hole=.62,color="Activity",
                   color_discrete_map=ACTIVITY_COLORS)
        fig.update_traces(textposition="inside",textinfo="percent")
        fig=plot_layout(fig,370); fig.update_layout(legend=dict(orientation="v",x=1.02,y=.5))
        st.plotly_chart(fig,use_container_width=True)
    with b:
        section("Customer count by activity")
        fig=px.bar(d,x="Activity",y="Customers",color="Activity",text="Customers",
                   color_discrete_map=ACTIVITY_COLORS)
        fig.update_traces(textposition="outside",cliponaxis=False)
        fig=plot_layout(fig,370); fig.update_layout(showlegend=False)
        fig.update_xaxes(tickangle=-20)
        st.plotly_chart(fig,use_container_width=True)
    section("Activity profile","Median financial and purchasing characteristics")
    selected_activity=st.selectbox("Choose activity category",act_order,index=0)
    st.dataframe(ACTIVITY_PROFILE[[selected_activity]].rename(columns={selected_activity:"Median value"}).round(3),use_container_width=True)
    insight(f"{selected_activity}: {ACTIVITY_COUNTS[selected_activity]:,} customers",
            "Activity categories are based on PURCHASES_FREQUENCY and PURCHASES_TRX. The seven inconsistent records are kept separate rather than silently recategorized.")
    st.markdown("---")
    section("Cluster × activity relationship","Customer counts within each K-Means cluster")
    cross=pd.DataFrame([
        [761,0,45,466,27],
        [107,3,474,373,282],
        [2048,4,986,1643,1731]
    ],index=["Cluster 0 · Active Installment Buyers","Cluster 1 · Low Activity Customers","Cluster 2 · Cash Advance-Oriented Customers"],
      columns=["High Activity","Inconsistent Data","Low Activity","Moderate Activity","No Purchase"])
    fig=px.imshow(cross,aspect="auto",text_auto=True,color_continuous_scale=["#F3F7FD","#3976C5"],
                  labels=dict(x="Activity category",y="K-Means cluster",color="Customers"))
    fig=plot_layout(fig,330)
    st.plotly_chart(fig,use_container_width=True)

# ---------------------- ASSOCIATION RULES ----------------------
elif page == "Association Rules":
    hero("ASSOCIATION RULE MINING","Discover what customer behaviors tend to occur together.",
         "FP-Growth identifies recurring combinations of behavioral categories across the customer base.")
    rdata=rules_file.copy() if rules_file is not None else RULES_DF.copy()
    if not {"support","confidence","lift"}.issubset(rdata.columns):
        st.warning("association_rules.csv needs support, confidence, and lift columns. Showing notebook results instead.")
        rdata=RULES_DF.copy()
    if "rule" not in rdata.columns:
        if {"antecedents","consequents"}.issubset(rdata.columns):
            rdata["rule"]=rdata["antecedents"].astype(str)+" → "+rdata["consequents"].astype(str)
        else:
            rdata=RULES_DF.copy()
    m1,m2,m3=st.columns(3)
    m1.metric("Frequent itemsets","197")
    m2.metric("Association rules","362")
    m3.metric("Selected rules",f"{len(rdata):,}")
    f1,f2=st.columns(2)
    with f1: min_conf=st.slider("Minimum confidence",0.0,1.0,0.60,0.05)
    with f2: min_lift=st.slider("Minimum lift",1.0,3.0,1.50,0.05)
    filtered=rdata[(rdata["confidence"]>=min_conf)&(rdata["lift"]>=min_lift)].sort_values("lift",ascending=False)
    left,right=st.columns([1.2,1])
    with left:
        section("Association strength","Lift · higher values indicate stronger positive association")
        fig=px.bar(filtered.sort_values("lift"),x="lift",y="rule",orientation="h",text="lift",
                   color="lift",color_continuous_scale=["#A9C9ED","#3976C5"])
        fig.update_traces(texttemplate="%{text:.2f}",textposition="outside",cliponaxis=False)
        fig=plot_layout(fig,max(330, min(650, len(filtered)*43+90)))
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
    with right:
        section("Support vs confidence")
        fig=px.scatter(filtered,x="support",y="confidence",size="lift",color="lift",
                       hover_name="rule",color_continuous_scale=["#A9C9ED","#3976C5"],
                       size_max=28)
        fig=plot_layout(fig,380)
        st.plotly_chart(fig,use_container_width=True)
    section("Selected association rules")
    show_cols=[c for c in ["rule","support","confidence","lift"] if c in filtered.columns]
    st.dataframe(filtered[show_cols].round(3),hide_index=True,use_container_width=True)
    download_df(filtered[show_cols],"credinsight_association_rules.csv")
    insight("Strongest selected pattern",
            "Low Purchase Frequency → Low One-Off has lift 2.372, confidence 0.616, and support 0.113. Association indicates co-occurrence, not causation. Rules involving No Purchase should be interpreted in light of the category definition.")

# ---------------------- CUSTOMER EXPLORER ----------------------
elif page == "Customer Explorer":
    hero("CUSTOMER EXPLORER","One customer. A clearer picture.",
         "Search an individual customer record and review its segment, activity category, and original-scale behavior.")
    data=merged_customer_data()
    if data is None:
        st.warning("Customer-level files have not been connected yet. Add the CSV exports from the notebook to the data folder or upload them in the sidebar.")
        st.markdown("**Required files**")
        st.code("data/customers.csv\ndata/customer_segments.csv\ndata/customer_activity.csv",language="text")
        st.info("The notebook contains aggregate results, but an individual customer lookup requires the row-level customer data and corresponding cluster/activity labels.")
    else:
        if "CUST_ID" not in data.columns:
            st.error("The customer data must contain a CUST_ID column.")
        else:
            ids=sorted(data["CUST_ID"].dropna().astype(str).unique().tolist())
            query=st.text_input("Search CUST_ID",placeholder="Example: C1000001")
            match=[x for x in ids if query.lower() in x.lower()] if query else ids[:100]
            if not match:
                st.warning("No customer ID matched your search.")
            else:
                chosen=st.selectbox("Select customer",match)
                row=data[data["CUST_ID"].astype(str)==chosen].iloc[0]
                st.markdown(f"### Customer {chosen}")
                segment_col=next((c for c in ["Segment_Name","Segment","Cluster_Name"] if c in row.index),None)
                activity_col=next((c for c in ["Activity_Category","Activity"] if c in row.index),None)
                k1,k2=st.columns(2)
                k1.metric("Customer segment",str(row[segment_col]) if segment_col else "Not available")
                k2.metric("Activity category",str(row[activity_col]) if activity_col else "Not available")
                preferred=["BALANCE","PURCHASES_FREQUENCY","PURCHASES_TRX","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES","CASH_ADVANCE","PAYMENTS","CREDIT_LIMIT","PRC_FULL_PAYMENT","TENURE"]
                available=[c for c in preferred if c in row.index]
                cols=st.columns(2)
                for i,col in enumerate(available):
                    val=row[col]
                    label=col.replace("_"," ").title()
                    if "FREQUENCY" in col or col=="PRC_FULL_PAYMENT":
                        display=f"{float(val):.3f}" if pd.notna(val) else "—"
                    elif pd.notna(val):
                        display=f"{float(val):,.2f}" if isinstance(val,(int,float,np.number)) else str(val)
                    else: display="—"
                    cols[i%2].metric(label,display)
                with st.expander("View full customer record"):
                    st.dataframe(row.to_frame("Value"),use_container_width=True)
                download_df(data[data["CUST_ID"].astype(str)==chosen],"customer_profile.csv")

st.markdown('<div class="ci-footer">CREDINSIGHT · Credit Card Customer Analytics · Built from the supplied analysis notebook</div>',unsafe_allow_html=True)
