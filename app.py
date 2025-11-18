import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from mlxtend.frequent_patterns import apriori, association_rules
from utils.preprocess import ensure_basket

st.set_page_config(page_title="Market Basket Analyzer (Apriori)", layout="wide")

st.title("🛒 Market Basket Analyzer (Apriori)")
st.caption("Discover frequent itemsets and association rules from your transaction data.")

with st.sidebar:
    st.header("⚙️ Settings")
    data_mode = st.selectbox("Data Input Mode",
                             ["Use sample dataset", "Upload CSV"],
                             index=0)
    sep_mode = st.checkbox("CSV has 'items' column (separator mode)?", value=True)
    item_separator = st.selectbox("Item Separator (when in separator mode)", [",", ";"], index=0)
    min_support = st.slider("Min Support", 0.001, 0.2, 0.02, 0.001)
    min_confidence = st.slider("Min Confidence", 0.1, 1.0, 0.5, 0.01)
    min_lift = st.slider("Min Lift", 0.5, 5.0, 1.0, 0.1)
    max_len = st.slider("Max Itemset Length", 1, 5, 3, 1)
    top_k = st.number_input("Show Top-K frequent itemsets", min_value=5, max_value=100, value=20, step=1)

def load_sample(sep_mode: bool, item_separator: str) -> pd.DataFrame:
    if sep_mode:
        return pd.read_csv("data/sample_groceries.csv")
    else:
        return pd.read_csv("data/sample_transactions_baskets.csv")

# Data input
if data_mode == "Upload CSV":
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        st.write("Preview:", df_in.head())
    else:
        st.info("Please upload a CSV to continue or switch to sample dataset from the sidebar.")
        st.stop()
else:
    df_in = load_sample(sep_mode, item_separator)
    st.write("Using sample dataset. Preview:", df_in.head())

# Ensure basket matrix
try:
    baskets = ensure_basket(df_in.copy(), sep_mode=sep_mode, item_separator=item_separator)
except Exception as e:
    st.error(f"Error while preparing baskets: {e}")
    st.stop()

st.subheader("Basket Matrix (head)")
st.dataframe(baskets.head())

# Frequent itemsets
with st.spinner("Mining frequent itemsets..."):
    freq = apriori(baskets, min_support=min_support, use_colnames=True, max_len=max_len)
    freq = freq.sort_values("support", ascending=False).reset_index(drop=True)

st.subheader("Frequent Itemsets")
st.write(f"Found **{len(freq)}** frequent itemsets.")
st.dataframe(freq.head(int(top_k)))

# Plot top items by support (single items only)
singletons = freq[freq["itemsets"].apply(lambda x: len(x) == 1)].copy()
if not singletons.empty:
    singletons["item"] = singletons["itemsets"].apply(lambda s: list(s)[0])
    singletons = singletons.sort_values("support", ascending=False).head(15)
    fig = plt.figure()
    plt.bar(singletons["item"], singletons["support"])
    plt.xticks(rotation=45, ha="right")
    plt.title("Top Items by Support")
    plt.xlabel("Item")
    plt.ylabel("Support")
    st.pyplot(fig)

# Association rules
if not freq.empty:
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    # Filter by lift
    rules = rules[rules["lift"] >= min_lift].copy()
    # Sort by confidence then lift
    rules = rules.sort_values(["confidence", "lift"], ascending=False).reset_index(drop=True)
    st.subheader("Association Rules")
    st.write(f"Kept **{len(rules)}** rules after filtering by confidence ≥ {min_confidence:.2f} and lift ≥ {min_lift:.2f}.")
    st.dataframe(rules.head(50))

    # Download rules
    if not rules.empty:
        csv = rules.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Rules as CSV", data=csv, file_name="association_rules.csv", mime="text/csv")
else:
    st.warning("No frequent itemsets found with the current parameters. Try lowering Min Support or increasing Max Itemset Length.")
