import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FintechWerx — Next-Best-Product",
    page_icon="💡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fb;
        border: 1px solid #e4e7ec;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        text-align: center;
    }
    .metric-label { font-size: 12px; color: #888; margin-bottom: 4px; }
    .metric-value { font-size: 26px; font-weight: 600; color: #1F4E79; }
    .rec-card {
        border-left: 4px solid #2E75B6;
        background: #f0f7ff;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 8px;
    }
    .rec-rank { font-size: 11px; color: #2E75B6; font-weight: 600; }
    .rec-product { font-size: 15px; font-weight: 600; color: #1F4E79; }
    .rec-cat { font-size: 12px; color: #666; }
    .rec-conf { font-size: 13px; color: #1A7A4A; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
SEG_COLORS = {
    'Champion':     '#1A7A4A',
    'Loyal':        '#2E75B6',
    'Potential':    '#7F77DD',
    'New_Customer': '#5DCAA5',
    'At_Risk':      '#BA7517',
    'Lost':         '#C0392B',
}
PRODUCT_CATALOGUE = {
    'HOME_DECOR':  ['Premium Home Decor Bundle', 'Seasonal Decoration Set', 'Home Styling Package'],
    'KITCHEN':     ['Kitchen Essentials Bundle', 'Cookware Upgrade Set', 'Baking & Cooking Pack'],
    'PARTY_GIFTS': ['Party Planning Bundle', 'Gift Wrap Premium Pack', 'Celebration Set'],
    'CHILDREN':    ['Kids Activity Bundle', 'Educational Toy Pack', 'Children Gift Set'],
    'STATIONERY':  ['Stationery Premium Pack', 'Office Essentials Set', 'Creative Writing Bundle'],
    'FASHION_ACC': ['Fashion Accessory Bundle', 'Seasonal Wardrobe Pack', 'Style Upgrade Set'],
    'FOOD_DRINK':  ['Gourmet Food Bundle', 'Tea & Coffee Selection', 'Sweet Treats Pack'],
    'GARDEN':      ['Garden Essentials Pack', 'Outdoor Living Bundle', 'Plant Care Set'],
    'OTHER':       ['Curated Best Sellers Pack', 'Popular Items Bundle', 'Staff Picks Selection'],
}
FEATURES = [
    'R_score','F_score','M_score',
    'total_orders','total_revenue','avg_order_value',
    'unique_products','unique_categories',
    'segment_score','n_categories_bought','revenue_per_day',
    'cancel_count','cancel_rate_pct','high_cancel_risk',
    'recency_days','account_age_days',
]

# ── LOAD & TRAIN ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_excel('After_clean_uk_retail.xlsx')
    df = df.dropna(subset=['favourite_category'])
    df['segment_score'] = df['segment'].map(
        {'Champion':5,'Loyal':4,'Potential':3,'New_Customer':3,'At_Risk':2,'Lost':1}
    ).fillna(2)
    df['n_categories_bought'] = df['categories_bought'].fillna('').apply(
        lambda x: len(x.split('|')) if x else 0
    )
    df['revenue_per_day'] = (df['total_revenue'] / df['account_age_days'].replace(0,1)).round(4)
    df['high_cancel_risk'] = (df['cancel_rate_pct'] > 20).astype(int)
    return df

@st.cache_resource
def train_model(df):
    le = LabelEncoder()
    X  = df[FEATURES].fillna(0)
    y  = le.fit_transform(df['favourite_category'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric='mlogloss',
        random_state=42, verbosity=0
    )
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, le, acc

def recommend(row, model, le, top_n=3):
    feats = {
        'R_score': row.get('R_score',3), 'F_score': row.get('F_score',3),
        'M_score': row.get('M_score',3), 'total_orders': row.get('total_orders',0),
        'total_revenue': row.get('total_revenue',0), 'avg_order_value': row.get('avg_order_value',0),
        'unique_products': row.get('unique_products',0), 'unique_categories': row.get('unique_categories',0),
        'segment_score': {'Champion':5,'Loyal':4,'Potential':3,'New_Customer':3,'At_Risk':2,'Lost':1}.get(row.get('segment',''),2),
        'n_categories_bought': len(str(row.get('categories_bought','')).split('|')),
        'revenue_per_day': row.get('total_revenue',0) / max(row.get('account_age_days',1),1),
        'cancel_count': row.get('cancel_count',0), 'cancel_rate_pct': row.get('cancel_rate_pct',0),
        'high_cancel_risk': int(row.get('cancel_rate_pct',0) > 20),
        'recency_days': row.get('recency_days',0), 'account_age_days': row.get('account_age_days',0),
    }
    proba   = model.predict_proba(pd.DataFrame([feats])[FEATURES])[0]
    top_idx = np.argsort(proba)[::-1][:top_n]
    return [{'rank':i+1, 'category':le.classes_[idx],
              'confidence':round(proba[idx]*100,1),
              'product':PRODUCT_CATALOGUE.get(le.classes_[idx],['Product Bundle'])[0]}
            for i, idx in enumerate(top_idx)]

# ── LOAD ──────────────────────────────────────────────────────────────────────
with st.spinner('Loading data and training model...'):
    df     = load_data()
    model, le, acc = train_model(df)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
st.sidebar.image("https://via.placeholder.com/200x60/1F4E79/FFFFFF?text=FintechWerx", width=200)
st.sidebar.title("Navigation")
page = st.sidebar.radio("", ["📊 Overview", "🔍 Customer Lookup", "🤖 Model Performance"])
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset:** UCI Online Retail II")
st.sidebar.markdown(f"**Customers:** {len(df):,}")
st.sidebar.markdown(f"**Model accuracy:** {acc*100:.1f}%")
st.sidebar.markdown(f"**BCIT BCP Project | 2026**")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.title("Next-Best-Product Dashboard")
    st.caption("FintechWerx × BCIT BCP Project | UCI Online Retail II (Cleaned)")
    st.markdown("---")

    # Metric cards
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.markdown(f'<div class="metric-card"><div class="metric-label">Total Customers</div><div class="metric-value">{len(df):,}</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-label">Champions</div><div class="metric-value">{(df["segment"]=="Champion").sum():,}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="metric-label">At Risk</div><div class="metric-value">{(df["segment"]=="At_Risk").sum():,}</div></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="metric-card"><div class="metric-label">Avg Order Value</div><div class="metric-value">£{df["avg_order_value"].mean():.0f}</div></div>', unsafe_allow_html=True)
    c5.markdown(f'<div class="metric-card"><div class="metric-label">Model Accuracy</div><div class="metric-value">{acc*100:.1f}%</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customer Segments")
        seg_counts = df['segment'].value_counts().reset_index()
        seg_counts.columns = ['Segment','Count']
        seg_counts['Color'] = seg_counts['Segment'].map(SEG_COLORS)
        fig = px.bar(seg_counts, x='Segment', y='Count',
                     color='Segment', color_discrete_map=SEG_COLORS,
                     text='Count')
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=False, plot_bgcolor='white',
                          paper_bgcolor='white', height=350,
                          margin=dict(t=20,b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Segment Share")
        fig2 = px.pie(seg_counts, names='Segment', values='Count',
                      color='Segment', color_discrete_map=SEG_COLORS,
                      hole=0.4)
        fig2.update_layout(height=350, margin=dict(t=20,b=20))
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Top Product Categories")
        cat_counts = df['favourite_category'].value_counts().reset_index()
        cat_counts.columns = ['Category','Count']
        fig3 = px.bar(cat_counts, x='Count', y='Category', orientation='h',
                      color='Count', color_continuous_scale='Blues', text='Count')
        fig3.update_traces(textposition='outside')
        fig3.update_layout(showlegend=False, plot_bgcolor='white',
                           paper_bgcolor='white', height=350,
                           margin=dict(t=20,b=20), yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("RFM Score Distribution")
        rfm_tab = st.tabs(["Recency","Frequency","Monetary"])
        for i, (tab, col, color) in enumerate(zip(rfm_tab,
            ['R_score','F_score','M_score'], ['#2E75B6','#1A7A4A','#BA7517'])):
            with tab:
                counts = df[col].value_counts().sort_index().reset_index()
                counts.columns = ['Score','Count']
                fig4 = px.bar(counts, x='Score', y='Count', text='Count',
                              color_discrete_sequence=[color])
                fig4.update_traces(textposition='outside')
                fig4.update_layout(plot_bgcolor='white', paper_bgcolor='white',
                                   height=300, margin=dict(t=10,b=10))
                st.plotly_chart(fig4, use_container_width=True)

    # Top recommendations
    st.subheader("NBP Recommendation Distribution (Sample — 200 customers)")
    sample = df.sample(min(200, len(df)), random_state=42)
    top_recs = [recommend(row, model, le, top_n=1)[0]['category']
                for _, row in sample.iterrows()]
    rec_counts = pd.Series(top_recs).value_counts().reset_index()
    rec_counts.columns = ['Category','Count']
    fig5 = px.bar(rec_counts, x='Category', y='Count',
                  color='Count', color_continuous_scale='Teal', text='Count')
    fig5.update_traces(textposition='outside')
    fig5.update_layout(showlegend=False, plot_bgcolor='white',
                       paper_bgcolor='white', height=350,
                       margin=dict(t=20,b=20))
    st.plotly_chart(fig5, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: CUSTOMER LOOKUP
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Customer Lookup":
    st.title("Customer Lookup & Recommendation")
    st.caption("Search any customer to see their profile and NBP recommendations")
    st.markdown("---")

    col_search, col_filter = st.columns([2, 1])
    with col_search:
        customer_ids = df['CustomerID'].astype(str).tolist()
        selected_id  = st.selectbox("Select Customer ID", customer_ids)
    with col_filter:
        seg_filter = st.selectbox("Or filter by segment",
            ["All"] + sorted(df['segment'].unique().tolist()))

    if seg_filter != "All":
        filtered = df[df['segment'] == seg_filter]
        selected_id = st.selectbox("Customer from segment", filtered['CustomerID'].astype(str).tolist())

    # Get customer
    customer = df[df['CustomerID'].astype(str) == selected_id].iloc[0]
    recs     = recommend(customer.to_dict(), model, le, top_n=3)

    st.markdown("---")
    col_profile, col_rec = st.columns([1, 1])

    with col_profile:
        st.subheader(f"Customer Profile — {selected_id}")
        seg    = customer['segment']
        color  = SEG_COLORS.get(seg, '#888')
        st.markdown(f'<span style="background:{color};color:white;padding:4px 12px;border-radius:99px;font-size:13px;font-weight:600">{seg}</span>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        m1,m2,m3 = st.columns(3)
        m1.metric("Total Orders",   f"{int(customer['total_orders']):,}")
        m2.metric("Total Revenue",  f"£{customer['total_revenue']:,.0f}")
        m3.metric("Avg Order",      f"£{customer['avg_order_value']:.0f}")

        m4,m5,m6 = st.columns(3)
        m4.metric("Recency",        f"{int(customer['recency_days'])}d")
        m5.metric("Account Age",    f"{int(customer['account_age_days'])}d")
        m6.metric("Cancel Rate",    f"{customer['cancel_rate_pct']:.1f}%")

        st.markdown("**RFM Scores**")
        r1,r2,r3 = st.columns(3)
        r1.metric("R (Recency)",    customer['R_score'])
        r2.metric("F (Frequency)",  customer['F_score'])
        r3.metric("M (Monetary)",   customer['M_score'])

        st.markdown("**Categories Bought**")
        cats = str(customer['categories_bought']).split('|')
        st.markdown(' '.join([
            f'<span style="background:#E6F1FB;color:#0C447C;padding:2px 8px;border-radius:99px;font-size:12px;margin:2px">{c}</span>'
            for c in cats
        ]), unsafe_allow_html=True)

        st.markdown("<br>**Favourite Category**")
        st.markdown(f'<span style="background:#EAF3DE;color:#1A7A4A;padding:4px 12px;border-radius:99px;font-size:13px;font-weight:600">{customer["favourite_category"]}</span>', unsafe_allow_html=True)

    with col_rec:
        st.subheader("Next-Best-Product Recommendations")
        st.caption("Ranked by predicted purchase probability")
        st.markdown("<br>", unsafe_allow_html=True)

        border_colors = ['#2E75B6','#1A7A4A','#BA7517']
        bg_colors     = ['#f0f7ff','#f0fff4','#fff8f0']

        for r in recs:
            st.markdown(f"""
            <div style="border-left:4px solid {border_colors[r['rank']-1]};
                        background:{bg_colors[r['rank']-1]};
                        padding:0.85rem 1rem;border-radius:0 10px 10px 0;
                        margin-bottom:12px">
                <div style="font-size:11px;color:{border_colors[r['rank']-1]};font-weight:600;margin-bottom:4px">
                    RANK #{r['rank']} &nbsp;·&nbsp; {r['category']}
                </div>
                <div style="font-size:16px;font-weight:600;color:#1F4E79;margin-bottom:4px">
                    {r['product']}
                </div>
                <div style="font-size:13px;color:#1A7A4A;font-weight:600">
                    Confidence: {r['confidence']}%
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Confidence bar chart
        fig_conf = go.Figure(go.Bar(
            x=[r['confidence'] for r in recs],
            y=[f"#{r['rank']} {r['category']}" for r in recs],
            orientation='h',
            marker_color=border_colors[:len(recs)],
            text=[f"{r['confidence']}%" for r in recs],
            textposition='outside'
        ))
        fig_conf.update_layout(
            xaxis=dict(range=[0,100], title='Confidence %'),
            plot_bgcolor='white', paper_bgcolor='white',
            height=200, margin=dict(t=10,b=10,l=10,r=60),
            yaxis={'categoryorder':'array','categoryarray':[f"#{r['rank']} {r['category']}" for r in reversed(recs)]}
        )
        st.plotly_chart(fig_conf, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.title("Model Performance")
    st.caption("XGBoost classifier — Next-Best-Product model")
    st.markdown("---")

    c1,c2,c3 = st.columns(3)
    c1.markdown(f'<div class="metric-card"><div class="metric-label">Test Accuracy</div><div class="metric-value">{acc*100:.1f}%</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-label">Features Used</div><div class="metric-value">{len(FEATURES)}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="metric-label">Target Classes</div><div class="metric-value">{len(le.classes_)}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Feature importance
    st.subheader("Feature Importance")
    imp_df = pd.DataFrame({'Feature':FEATURES,'Importance':model.feature_importances_}).sort_values('Importance')
    fig_imp = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                     color='Importance', color_continuous_scale='Blues', text='Importance')
    fig_imp.update_traces(texttemplate='%{text:.3f}', textposition='outside')
    fig_imp.update_layout(plot_bgcolor='white', paper_bgcolor='white',
                          height=500, margin=dict(t=20,b=20), showlegend=False)
    st.plotly_chart(fig_imp, use_container_width=True)

    st.subheader("Model Configuration")
    config = {
        'Algorithm':     'XGBoost (Gradient Boosting)',
        'n_estimators':  200,
        'max_depth':     5,
        'learning_rate': 0.1,
        'Target':        'favourite_category',
        'Train/Test split': '80% / 20%',
        'Dataset':       'UCI Online Retail II (cleaned)',
        'Customers':     f'{len(df):,}',
    }
    for k,v in config.items():
        col_k, col_v = st.columns([1,2])
        col_k.markdown(f"**{k}**")
        col_v.markdown(str(v))
