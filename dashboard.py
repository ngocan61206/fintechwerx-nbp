import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="FintechWerx — NBP",
    page_icon="💡", layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp{background:#F4F6F9}
section[data-testid="stSidebar"]{background:#1F4E79}
section[data-testid="stSidebar"] *{color:#BDD7EE !important}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3{color:#FFFFFF !important}
section[data-testid="stSidebar"] hr{border-color:#2E75B6;opacity:.4}
.kpi{background:#fff;border-radius:12px;border:1px solid #E2E8F0;
     border-top:3px solid #2E75B6;padding:1.1rem 1rem;text-align:center}
.kpi-label{font-size:11px;color:#94A3B8;font-weight:600;
           letter-spacing:.07em;text-transform:uppercase;margin-bottom:6px}
.kpi-value{font-size:28px;font-weight:700;color:#1E3A5F}
.chart-card{background:#fff;border-radius:12px;border:1px solid #E2E8F0;
            padding:1rem 1.2rem;margin-bottom:1rem}
.sec{font-size:15px;font-weight:700;color:#1E3A5F;
     border-left:3px solid #2E75B6;padding-left:10px;margin-bottom:12px}
</style>
""", unsafe_allow_html=True)

SEG_COLORS = {
    'Champion':'#1A7A4A','Loyal':'#2E75B6','Potential':'#7F77DD',
    'New_Customer':'#17A589','At_Risk':'#E67E22','Lost':'#C0392B',
}

# ── LOAD ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df   = pd.read_csv('customers_clean.csv')
    recs = pd.read_csv('recommendations_precomputed.csv')
    return df.merge(recs, on='CustomerID', how='left')

@st.cache_resource
def load_model():
    with open('model.pkl','rb') as f:
        b = pickle.load(f)
    return b['model'], b['le'], b['acc'], b['rec_dist']

try:
    df = load_data()
    model, le, acc, rec_dist = load_model()
except FileNotFoundError:
    st.error("⚠️ Run `python pretrain.py` first.")
    st.stop()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 💡 FintechWerx")
st.sidebar.markdown("### Next-Best-Product")
st.sidebar.markdown("---")
page = st.sidebar.radio("", ["📊  Overview", "🔍  Customer Lookup"])
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Customers:** {len(df):,}")
st.sidebar.markdown(f"**Accuracy:** {acc*100:.1f}%")
st.sidebar.markdown(f"**Dataset:** UCI Online Retail II")
st.sidebar.markdown("---")
st.sidebar.caption("BCIT BCP Project · 2026")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊  Overview":
    st.markdown("## Next-Best-Product Dashboard")
    st.caption("FintechWerx × BCIT BCP Project  |  UCI Online Retail II (Cleaned)  |  March 2026")
    st.markdown("---")

    # KPIs
    k1,k2,k3,k4,k5 = st.columns(5)
    for col,(lbl,val) in zip([k1,k2,k3,k4,k5],[
        ("Total Customers", f"{len(df):,}"),
        ("Champions",       f"{(df['segment']=='Champion').sum():,}"),
        ("At Risk",         f"{(df['segment']=='At_Risk').sum():,}"),
        ("Avg Order Value", f"£{df['avg_order_value'].mean():.0f}"),
        ("Model Accuracy",  f"{acc*100:.1f}%"),
    ]):
        col.markdown(f'<div class="kpi"><div class="kpi-label">{lbl}</div>'
                     f'<div class="kpi-value">{val}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1: segments
    c1, c2 = st.columns([3, 2])
    seg_c = df['segment'].value_counts().reset_index()
    seg_c.columns = ['Segment','Count']

    CHART = dict(plot_bgcolor='white', paper_bgcolor='white',
                 font=dict(family='Inter, Arial', size=12),
                 margin=dict(t=10,b=10,l=0,r=0))

    with c1:
        st.markdown('<div class="sec">Customer Segments</div>', unsafe_allow_html=True)
        fig = px.bar(seg_c, x='Segment', y='Count',
                     color='Segment', color_discrete_map=SEG_COLORS, text='Count')
        fig.update_traces(textposition='outside', marker_line_width=0)
        fig.update_layout(**CHART, height=300, showlegend=False,
                          xaxis=dict(showgrid=False, title=''),
                          yaxis=dict(showgrid=True, gridcolor='#F1F5F9', title=''))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown('<div class="sec">Segment Share</div>', unsafe_allow_html=True)
        fig2 = px.pie(seg_c, names='Segment', values='Count',
                      color='Segment', color_discrete_map=SEG_COLORS, hole=0.45)
        fig2.update_traces(textinfo='percent', textposition='inside')
        fig2.update_layout(**CHART, height=300,
                           legend=dict(orientation='v', x=1.0, font=dict(size=11)))
        st.plotly_chart(fig2, use_container_width=True)

    # Row 2: categories + RFM
    c3, c4 = st.columns([3, 2])
    cat_c = df['favourite_category'].value_counts().reset_index()
    cat_c.columns = ['Category','Count']

    with c3:
        st.markdown('<div class="sec">Top Product Categories</div>', unsafe_allow_html=True)
        fig3 = px.bar(cat_c, x='Count', y='Category', orientation='h',
                      color='Count', color_continuous_scale='Blues', text='Count')
        fig3.update_traces(textposition='outside', marker_line_width=0)
        fig3.update_layout(**CHART, height=300, showlegend=False,
                           yaxis={'categoryorder':'total ascending', 'title':''},
                           xaxis=dict(showgrid=True, gridcolor='#F1F5F9', title=''))
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        st.markdown('<div class="sec">RFM Score Distribution</div>', unsafe_allow_html=True)
        tabs = st.tabs(["Recency","Frequency","Monetary"])
        for tab, col, color in zip(tabs,
            ['R_score','F_score','M_score'],['#2E75B6','#1A7A4A','#E67E22']):
            with tab:
                sc = df[col].value_counts().sort_index().reset_index()
                sc.columns = ['Score','Count']
                f = px.bar(sc, x='Score', y='Count', text='Count',
                           color_discrete_sequence=[color])
                f.update_traces(textposition='outside', marker_line_width=0)
                f.update_layout(**CHART, height=260,
                                xaxis=dict(tickmode='linear', showgrid=False, title='Score'),
                                yaxis=dict(showgrid=True, gridcolor='#F1F5F9', title=''))
                st.plotly_chart(f, use_container_width=True)

    # Row 3: NBP distribution (instant — pre-computed)
    st.markdown('<div class="sec">NBP Top Recommendation Distribution</div>', unsafe_allow_html=True)
    fig5 = px.bar(rec_dist.sort_values('Count', ascending=False),
                  x='Category', y='Count',
                  color='Count', color_continuous_scale=[
                      [0,'#D6EAF8'],[0.5,'#2E75B6'],[1,'#1A4A7A']],
                  text='Count')
    fig5.update_traces(textposition='outside', marker_line_width=0)
    fig5.update_layout(**CHART, height=280, showlegend=False,
                       xaxis=dict(showgrid=False, title=''),
                       yaxis=dict(showgrid=True, gridcolor='#F1F5F9', title='Customers'))
    st.plotly_chart(fig5, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — CUSTOMER LOOKUP
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍  Customer Lookup":
    st.markdown("## Customer Lookup")
    st.caption("Search any customer to view their RFM profile and NBP recommendations")
    st.markdown("---")

    fc1, fc2 = st.columns([2,1])
    with fc2:
        seg_filter = st.selectbox("Filter by segment",
            ["All"] + sorted(df['segment'].unique().tolist()))
    with fc1:
        pool = df[df['segment']==seg_filter] if seg_filter!="All" else df
        selected_id = st.selectbox("Customer ID", pool['CustomerID'].astype(str).tolist())

    row = df[df['CustomerID'].astype(str)==selected_id].iloc[0]
    recs = [
        {'rank':1,'cat':row.get('rec_1_cat','OTHER'),'conf':row.get('rec_1_conf',0.0),'prod':row.get('rec_1_prod','Bundle')},
        {'rank':2,'cat':row.get('rec_2_cat','OTHER'),'conf':row.get('rec_2_conf',0.0),'prod':row.get('rec_2_prod','Bundle')},
        {'rank':3,'cat':row.get('rec_3_cat','OTHER'),'conf':row.get('rec_3_conf',0.0),'prod':row.get('rec_3_prod','Bundle')},
    ]

    st.markdown("---")
    cp, cr = st.columns([1,1])

    # ── Profile ──────────────────────────────────────────────────────────────
    with cp:
        st.markdown('<div class="sec">Customer Profile</div>', unsafe_allow_html=True)
        seg   = row['segment']
        color = SEG_COLORS.get(seg,'#888')
        st.markdown(
            f'<span style="background:{color};color:#fff;padding:5px 18px;'
            f'border-radius:99px;font-size:13px;font-weight:700;display:inline-block;'
            f'margin-bottom:16px">{seg}</span>', unsafe_allow_html=True)

        m1,m2,m3 = st.columns(3)
        m1.metric("Total Orders",  f"{int(row['total_orders']):,}")
        m2.metric("Revenue",       f"£{row['total_revenue']:,.0f}")
        m3.metric("Avg Order",     f"£{row['avg_order_value']:.0f}")
        m4,m5,m6 = st.columns(3)
        m4.metric("Recency",       f"{int(row['recency_days'])}d")
        m5.metric("Account Age",   f"{int(row['account_age_days'])}d")
        m6.metric("Cancel Rate",   f"{row['cancel_rate_pct']:.1f}%")

        st.markdown("**RFM Scores**")
        r1,r2,r3 = st.columns(3)
        r1.metric("R — Recency",   int(row['R_score']))
        r2.metric("F — Frequency", int(row['F_score']))
        r3.metric("M — Monetary",  int(row['M_score']))

        # RFM gauge
        rfm_total = int(row['R_score']) + int(row['F_score']) + int(row['M_score'])
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=rfm_total,
            domain={'x':[0,1],'y':[0,1]},
            title={'text':'RFM Engagement Score','font':{'size':13,'color':'#64748B'}},
            number={'suffix':' / 15','font':{'size':26,'color':'#1E3A5F'}},
            gauge={
                'axis':{'range':[3,15],'tickwidth':1,'tickcolor':'#CBD5E1'},
                'bar':{'color':SEG_COLORS.get(seg,'#2E75B6'),'thickness':.25},
                'bgcolor':'white',
                'steps':[
                    {'range':[3,6],'color':'#FDECEC'},
                    {'range':[6,9],'color':'#FEF3E2'},
                    {'range':[9,12],'color':'#EBF5FB'},
                    {'range':[12,15],'color':'#EAFAF1'},
                ],
            }
        ))
        fig_g.update_layout(height=200, margin=dict(t=30,b=10,l=20,r=20),
                            paper_bgcolor='white')
        st.plotly_chart(fig_g, use_container_width=True)

        st.markdown("**Categories Bought**")
        cats = str(row['categories_bought']).split('|')
        st.markdown(
            ' '.join([f'<span style="background:#EBF5FB;color:#1A5276;padding:3px 10px;'
                      f'border-radius:99px;font-size:12px;font-weight:500;'
                      f'display:inline-block;margin:2px">{c}</span>' for c in cats]),
            unsafe_allow_html=True)

    # ── Recommendations ───────────────────────────────────────────────────────
    with cr:
        st.markdown('<div class="sec">Next-Best-Product Recommendations</div>', unsafe_allow_html=True)
        bc = ['#2E75B6','#1A7A4A','#E67E22']
        bg = ['#EBF5FB','#EAFAF1','#FEF9E7']
        for r in recs:
            i = r['rank'] - 1
            st.markdown(f"""
            <div style="border-left:4px solid {bc[i]};background:{bg[i]};
                padding:.9rem 1.1rem;border-radius:0 12px 12px 0;margin-bottom:12px;
                box-shadow:0 1px 3px rgba(0,0,0,.06)">
                <div style="font-size:11px;font-weight:700;color:{bc[i]};
                    letter-spacing:.07em;text-transform:uppercase;margin-bottom:5px">
                    Rank #{r['rank']} &nbsp;·&nbsp; {r['cat']}
                </div>
                <div style="font-size:16px;font-weight:700;color:#1E3A5F;margin-bottom:5px">
                    {r['prod']}
                </div>
                <div style="font-size:13px;font-weight:600;color:#1A7A4A">
                    Confidence: {r['conf']}%
                </div>
            </div>""", unsafe_allow_html=True)

        # Confidence bars
        fig_c = go.Figure(go.Bar(
            x=[r['conf'] for r in recs],
            y=[f"#{r['rank']} {r['cat']}" for r in recs],
            orientation='h',
            marker=dict(color=bc[:3]),
            text=[f"{r['conf']}%" for r in recs],
            textposition='outside'
        ))
        fig_c.update_layout(
            xaxis=dict(range=[0,115],showgrid=True,gridcolor='#F1F5F9',title='Confidence %'),
            yaxis=dict(categoryorder='array',
                       categoryarray=[f"#{r['rank']} {r['cat']}" for r in reversed(recs)]),
            plot_bgcolor='white', paper_bgcolor='white',
            height=200, margin=dict(t=10,b=10,l=10,r=50),
            font=dict(family='Inter, Arial', size=12)
        )
        st.plotly_chart(fig_c, use_container_width=True)
