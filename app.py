import streamlit as st
import pandas as pd
from itertools import combinations
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
import warnings
import logging
import time

# Suppress all logs and warnings
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.CRITICAL)

st.title('Abul Data Mining Project')
st.write("Compare Brute-Force Apriori, MLXtend Apriori, and FP-Growth")
from src.brute_force import brute_force_apriori,normalize
from src.apriori_library import mlxtend_apriori_rules
from src.fpgrowth_library import fpgrowth_rules

datasets = {
    "Amazon": "./data/Amazon_dataset.csv",
    'Nike' : './data/Nike_dataset.csv',
    'KMart': './data/KMart_dataset.csv',
    'Generic':'./data/Generic_dataset.csv',
    'BestBuy' : './data/BestBuy_dataset.csv'
}

dataset_name = st.selectbox("Select a dataset", list(datasets.keys()))
support_threshold = st.slider("Select Minimum Support", 0.0, 1.0, 0.2, 0.05)
confidence_threshold = st.slider("Select Minimum Confidence", 0.0, 1.0, 0.6, 0.05)

if st.button("Run Algorithms"):
    file_path = datasets[dataset_name]
    
    with st.spinner("Running Brute Force Apriori..."):
        start_bf = time.time()
        bf_itemsets, bf_rules = brute_force_apriori(file_path, support_threshold, confidence_threshold)
        time_bf = time.time() - start_bf
    with st.spinner("Running MLXtend Apriori..."):
        start_ml = time.time()
        ml_itemsets, ml_rules = mlxtend_apriori_rules(file_path, support_threshold, confidence_threshold)
        time_ml = time.time() - start_ml
    with st.spinner("Running FP-Growth..."):
        start_fp = time.time()
        fp_itemsets, fp_rules = fpgrowth_rules(file_path, support_threshold, confidence_threshold)
        time_fp = time.time() - start_fp

    st.subheader("🔹 Brute Force Apriori Results")
    if bf_itemsets:
        df_bf = pd.DataFrame(bf_rules, columns=["Antecedent", "Consequent", "Support", "Confidence"])
        st.write(df_bf)
    else:
        st.warning("No frequent itemsets found for Brute Force Apriori.")

    st.subheader("🔹 MLXtend Apriori Results")
    if len(ml_itemsets):
        df_ml=pd.DataFrame(ml_rules, columns=["Antecedent", "Consequent", "Support", "Confidence"])
        st.write(df_ml)
    else:
        st.warning("No frequent itemsets found for MLXtend Apriori.")

    st.subheader("🔹 FP-Growth Results")
    if len(fp_itemsets):
        df_fp=pd.DataFrame(fp_rules, columns=["Antecedent", "Consequent", "Support", "Confidence"])
        st.write(df_fp)
    else:
        st.warning("No frequent itemsets found for FP-Growth.")
    
    brute_force_normalized = normalize(df_bf)
    apriori_normalized = normalize(df_ml)
    fpgrowth_normalized = normalize(df_fp)

    # --- SUMMARY COUNTS ---
    st.subheader("📊 SUMMARY")

    timing_data = {
                     "Algorithm": ["Brute Force Apriori", "MLXtend Apriori", "FP-Growth"],
                     "Running Time (seconds)": [round(time_bf, 4), round(time_ml, 4), round(time_fp, 4)]
                 }
    df_timing = pd.DataFrame(timing_data,columns=['Algorithm','Running Time (seconds)'])
    st.write(df_timing)
    st.write(f"Brute Force Rules: **{len(brute_force_normalized)}**")
    st.write(f"Apriori Rules: **{len(apriori_normalized)}**")
    st.write(f"FP-Growth Rules: **{len(fpgrowth_normalized)}**")

    # --- OVERLAPS ---
    st.subheader("🔁 OVERLAPS")
    st.write(f"Brute Force ∩ Apriori: **{len(brute_force_normalized & apriori_normalized)}**")
    st.write(f"Brute Force ∩ FP-Growth: **{len(brute_force_normalized & fpgrowth_normalized)}**")
    st.write(f"Apriori ∩ FP-Growth: **{len(apriori_normalized & fpgrowth_normalized)}**")

    # --- DIFFERENCES ---
    
    bf_unique = brute_force_normalized - (apriori_normalized | fpgrowth_normalized)
    ml_unique = apriori_normalized - (brute_force_normalized | fpgrowth_normalized)
    fp_unique = fpgrowth_normalized - (brute_force_normalized | apriori_normalized)

    if not bf_unique and not ml_unique and not fp_unique:
        st.success("✅ All algorithms produced identical rules.")
    else:
        st.subheader("❌ DIFFERENCES (unique rules only)")
        if bf_unique:
            st.write("**Unique to Brute Force Apriori:**")
            st.dataframe(pd.DataFrame(list(bf_unique), columns=["Antecedent", "Consequent", "Support", "Confidence"]))
        if ml_unique:
            st.write("**Unique to MLXtend Apriori:**")
            st.dataframe(pd.DataFrame(list(ml_unique), columns=["Antecedent", "Consequent", "Support", "Confidence"]))
        if fp_unique:
            st.write("**Unique to FP-Growth:**")
            st.dataframe(pd.DataFrame(list(fp_unique), columns=["Antecedent", "Consequent", "Support", "Confidence"]))

    st.info("✅ Comparison complete — summary and differing rows shown.")