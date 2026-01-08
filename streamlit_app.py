import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import plotly.express as px
import warnings
warnings.filterwarnings("ignore")

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Customer Segmentation & Market Basket Analysis",
    layout="wide"
)

# ===================== GLOBAL UI STYLING =====================
st.markdown("""
<style>
.main { background-color: #0b1220; }

h1, h2, h3 {
    color: #38bdf8;
}

div[data-testid="stDataFrame"] {
    background-color: #020617;
    border-radius: 12px;
}

.metric-card {
    background:#020617;
    padding:1.2rem;
    border-radius:14px;
    text-align:center;
    border:1px solid #1e293b;
}

.metric-value {
    font-size:32px;
    font-weight:800;
    color:#22c55e;
}

.metric-label {
    color:#94a3b8;
}

.stButton > button {
    background: linear-gradient(90deg, #38bdf8, #2563eb);
    color: #020617;
    font-weight: 700;
    border-radius: 10px;
    padding: 0.5rem 1.5rem;
}

.stDownloadButton > button {
    background: linear-gradient(90deg, #22c55e, #16a34a);
    color: #020617;
    font-weight: 700;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ===================== TITLE =====================
st.markdown("""
<div style="text-align:center;font-size:48px;font-weight:800;color:#38bdf8;">
Customer Segmentation & Market Basket Analysis
</div>
<div style="text-align:center;font-size:18px;color:#94a3b8;margin-bottom:2rem;">
______________________________________________________________________________________________________________________________
</div>
""", unsafe_allow_html=True)

# ===================== HELPER FUNCTIONS =====================
def detect_columns(df):
    lower_cols = {c.lower(): c for c in df.columns}
    def find(keys):
        for k in keys:
            for lc, orig in lower_cols.items():
                if k in lc:
                    return orig
        return None
    return {
        'customer': find(['customer','cust_id','customerid','client']),
        'invoice': find(['invoice','order','bill','invoiceno','orderid']),
        'product': find(['product','item','description','sku','prod']),
        'quantity': find(['quantity','qty','count']),
        'price': find(['price','unitprice','amount','rate','total']),
        'date': find(['date','time'])
    }

@st.cache_data
def load_data(uploaded_file):
    try:
        return pd.read_csv(uploaded_file, encoding='utf-8', low_memory=False)
    except:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding='latin1', low_memory=False)

@st.cache_data
def load_sample_data():
    np.random.seed(42)

    customers = [f"CUST_{i}" for i in range(1, 51)]
    products = [
        "Milk", "Bread", "Butter", "Eggs", "Cheese",
        "Apples", "Bananas", "Chicken", "Rice", "Oil"
    ]

    rows = []
    invoice_id = 1000

    for _ in range(300):
        invoice_id += 1
        cust = np.random.choice(customers)
        n_items = np.random.randint(1, 5)
        chosen_products = np.random.choice(products, n_items, replace=False)

        for p in chosen_products:
            qty = np.random.randint(1, 5)
            price = np.random.uniform(20, 200)
            rows.append([
                cust,
                f"INV_{invoice_id}",
                p,
                qty,
                round(price, 2)
            ])

    return pd.DataFrame(
        rows,
        columns=["CustomerID", "InvoiceNo", "Product", "Quantity", "Price"]
    )

@st.cache_data
def basic_cleaning(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    cols = detect_columns(df)

    if cols['invoice']:
        df = df.dropna(subset=[cols['invoice']])
    if cols['product']:
        df = df.dropna(subset=[cols['product']])

    if cols['quantity']:
        df[cols['quantity']] = pd.to_numeric(df[cols['quantity']], errors='coerce').fillna(0)

    if cols['price']:
        df[cols['price']] = pd.to_numeric(df[cols['price']], errors='coerce')
        df[cols['price']] = df[cols['price']].fillna(df[cols['price']].median())

    df['TotalPrice'] = (
        df[cols['quantity']] * df[cols['price']]
        if cols['quantity'] and cols['price'] else 0
    )

    if cols['invoice']:
        df[cols['invoice']] = df[cols['invoice']].astype(str)
    if cols['customer']:
        df[cols['customer']] = df[cols['customer']].astype(str)

    return df, cols

@st.cache_data
def aggregate_customer_features(df, cols):
    g = cols['customer']
    inv = df.groupby(g).size().rename('num_transactions')
    spent = df.groupby(g)['TotalPrice'].sum().rename('total_spent')
    qty = df.groupby(g)[cols['quantity']].sum().rename('total_quantity')
    avgp = df.groupby(g)[cols['price']].mean().rename('avg_price')

    agg = pd.concat([spent, inv, qty, avgp], axis=1).reset_index().fillna(0)
    agg['avg_spent_per_txn'] = agg['total_spent'] / agg['num_transactions'].replace(0, np.nan)
    agg['avg_spent_per_txn'] = agg['avg_spent_per_txn'].fillna(0)

    return agg.rename(columns={g: 'customer_id'})

def prepare_for_clustering(df):
    X = df[['total_spent','num_transactions','total_quantity','avg_price','avg_spent_per_txn']].copy()
    for c in X.columns:
        X[c] = np.log1p(pd.to_numeric(X[c], errors='coerce').clip(lower=0))
    X = X.replace([np.inf,-np.inf], np.nan).fillna(0)
    return StandardScaler().fit_transform(X)

def run_kmeans(X, k):
    k = min(k, max(1, X.shape[0]//2))
    model = KMeans(n_clusters=k, random_state=42, n_init='auto')
    labels = model.fit_predict(X)
    score = silhouette_score(X, labels) if k > 1 and X.shape[0] > 1 else None
    return labels, score

@st.cache_data
def prepare_transactions(df, cols):
    return df.groupby(cols['invoice'])[cols['product']] \
             .apply(lambda x: x.astype(str).unique().tolist()).tolist()

@st.cache_data
def run_apriori(transactions, min_sup, min_conf):
    te = TransactionEncoder()
    tf = pd.DataFrame(
        te.fit_transform(transactions),
        columns=[str(c) for c in te.columns_]  # FIX
    )

    fi = apriori(tf, min_support=min_sup, use_colnames=True)
    if fi.empty:
        return fi, pd.DataFrame()

    fi["itemsets"] = fi["itemsets"].apply(
        lambda x: frozenset(str(i) for i in x)
    )

    rules = association_rules(
        fi,
        metric="confidence",
        min_threshold=min_conf
    )
    return fi, rules

# ===================== APP FLOW =====================
analysis = st.radio("Select Analysis Type", ["Customer Segmentation", "Market Basket Analysis"])

data_mode = st.radio(
    "Choose Dataset",
    ["Upload CSV", "Use Sample Dataset"],
    horizontal=True
)

df = None

if data_mode == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file:
        df = load_data(uploaded_file)
else:
    st.info("Using built-in sample dataset to demonstrate functionality.")
    df = load_sample_data()

if df is not None:
    st.dataframe(df.head())
    df_clean, cols = basic_cleaning(df)
    st.success("Data loaded and cleaned successfully")

    # ================= CUSTOMER SEGMENTATION =================
    if analysis == "Customer Segmentation":
        st.markdown("---")
        st.header("Customer Segmentation using K-Means")

        agg = aggregate_customer_features(df_clean, cols)
        st.dataframe(agg.head())

        k = st.slider("Number of clusters (K)", 2, 10, 4)

        if st.button("Run K-Means"):
            X = prepare_for_clustering(agg)
            labels, score = run_kmeans(X, k)
            agg['cluster'] = labels

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{agg.shape[0]}</div>
                    <div class="metric-label">Customers</div>
                </div>
                """, unsafe_allow_html=True)

            with m2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{round(score,3) if score else 'N/A'}</div>
                    <div class="metric-label">Silhouette Score</div>
                </div>
                """, unsafe_allow_html=True)

            st.subheader("Customers per Cluster")
            cluster_counts = agg['cluster'].value_counts().reset_index()
            cluster_counts.columns = ['Cluster','Customers']
            st.plotly_chart(
                px.bar(cluster_counts, x="Cluster", y="Customers",
                       color="Cluster", template="plotly_dark"),
                use_container_width=True
            )

            pca = PCA(n_components=2)
            coords = pca.fit_transform(X)
            plot_df = pd.DataFrame(coords, columns=['PC1','PC2'])
            plot_df['cluster'] = labels.astype(str)

            st.plotly_chart(
                px.scatter(plot_df, x='PC1', y='PC2', color='cluster',
                           template='plotly_dark'),
                use_container_width=True
            )

            st.download_button(
                "Download Clustered Customers",
                agg.to_csv(index=False),
                "clustered_customers.csv"
            )

    # ================= MARKET BASKET ANALYSIS =================
    if analysis == "Market Basket Analysis":
        st.markdown("---")
        st.header("Market Basket Analysis (Apriori)")

        transactions = prepare_transactions(df_clean, cols)
        min_sup = st.slider("Min Support", 0.001, 0.5, 0.02)
        min_conf = st.slider("Min Confidence", 0.01, 1.0, 0.3)

        if st.button("Run Apriori"):
            fi, rules = run_apriori(transactions, min_sup, min_conf)

            if not fi.empty:
                st.subheader("Frequent Itemsets")
                st.dataframe(fi.sort_values("support", ascending=False).head(20))

                fi_plot = fi.sort_values("support", ascending=False).head(10)
                fi_plot['Items'] = fi_plot['itemsets'].apply(lambda x: ', '.join(x))
                st.plotly_chart(
                    px.bar(fi_plot, x="Items", y="support",
                           color="support", template="plotly_dark",
                           color_continuous_scale="Viridis"),
                    use_container_width=True
                )

            if not rules.empty:
                rules_disp = rules[['antecedents','consequents','support','confidence','lift']].copy()
                rules_disp['antecedents'] = rules_disp['antecedents'].apply(lambda x: ', '.join(x))
                rules_disp['consequents'] = rules_disp['consequents'].apply(lambda x: ', '.join(x))

                st.subheader("Association Rules")
                st.dataframe(rules_disp.sort_values("lift", ascending=False).head(20))

                rules_plot = rules_disp.head(10)
                rules_plot['Rule'] = rules_plot['antecedents'] + " → " + rules_plot['consequents']

                st.plotly_chart(
                    px.bar(rules_plot, x="Rule", y="lift",
                           color="lift", template="plotly_dark",
                           color_continuous_scale="OrRd"),
                    use_container_width=True
                )

                st.download_button(
                    "Download Association Rules",
                    rules_disp.to_csv(index=False),
                    "association_rules.csv"
                )