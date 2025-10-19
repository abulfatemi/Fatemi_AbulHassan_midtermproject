import pandas as pd
import time
from src.brute_force import brute_force_apriori,normalize
from src.apriori_library import mlxtend_apriori_rules
from src.fpgrowth_library import fpgrowth_rules
pd.set_option('display.max_colwidth', None)

def main():
    print("🧠 Abul Data Mining Project (CLI Version)")
    print("Compare Brute-Force Apriori, MLXtend Apriori, and FP-Growth\n")

    datasets = {
        "1": ("Amazon", "./data/Amazon_dataset.csv"),
        "2": ("Nike", "./data/Nike_dataset.csv"),
        "3": ("KMart", "./data/KMart_dataset.csv"),
        "4": ("Generic", "./data/Generic_dataset.csv"),
        "5": ("BestBuy", "./data/BestBuy_dataset.csv")
    }

    # Display dataset options
    print("Available datasets:")
    for key, (name, _) in datasets.items():
        print(f"{key}. {name}")
    choice = input("\nSelect dataset (1–5): ").strip()

    if choice not in datasets:
        print("❌ Invalid choice. Exiting.")
        return

    dataset_name, file_path = datasets[choice]

    # --- Support and Confidence Inputs with Validation ---
    try:
        support_threshold = float(input("Enter minimum support (0 < s ≤ 1): ").strip())
        confidence_threshold = float(input("Enter minimum confidence (0 < c ≤ 1): ").strip())

        if not (0 < support_threshold <= 1 and 0 < confidence_threshold <= 1):
            print("❌ Support and confidence must be greater than 0 and less than or equal to 1.")
            return
    except ValueError:
        print("❌ Invalid numeric input.")
        return

    print(f"\n📂 Using dataset: {dataset_name} ({file_path})")
    print(f"Support: {support_threshold}, Confidence: {confidence_threshold}\n")

    print("Running Brute Force Apriori...")
    start_bf = time.time()
    bf_itemsets, bf_rules = brute_force_apriori(file_path, support_threshold, confidence_threshold)
    time_bf = time.time() - start_bf

    print("Running MLXtend Apriori...")
    start_ml=time.time()
    ml_itemsets, ml_rules = mlxtend_apriori_rules(file_path, support_threshold, confidence_threshold)
    time_ml = time.time() - start_ml


    print("Running FP-Growth...")
    start_fp=time.time()
    fp_itemsets, fp_rules = fpgrowth_rules(file_path, support_threshold, confidence_threshold)
    time_fp=time.time() - start_fp



    # --- Results ---
    if not bf_itemsets and not ml_itemsets and not fp_itemsets:
        print("\n⚠️ No frequent itemsets found in any algorithm.")
        return

    df_bf = pd.DataFrame(bf_rules, columns=["Antecedent", "Consequent", "Support", "Confidence"]) if bf_rules else pd.DataFrame()
    df_ml = pd.DataFrame(ml_rules, columns=["Antecedent", "Consequent", "Support", "Confidence"]) if ml_rules else pd.DataFrame()
    df_fp = pd.DataFrame(fp_rules, columns=["Antecedent", "Consequent", "Support", "Confidence"]) if fp_rules else pd.DataFrame()

    brute_force_normalized = normalize(df_bf) if not df_bf.empty else set()
    apriori_normalized = normalize(df_ml) if not df_ml.empty else set()
    fpgrowth_normalized = normalize(df_fp) if not df_fp.empty else set()
    itemsets_df=pd.DataFrame(bf_itemsets, columns=["Frequent Items","Support"]) if bf_itemsets else pd.DataFrame()
    if not itemsets_df.empty:
        print("\n📈 Frequent Itemset:\n" + "-" * 60)
        print(itemsets_df)
    else:
        print("No frequent itemsets found.")
    print("-" * 60)
    if not df_bf.empty:
        print("\n📈 Association Rules:\n" + "-" * 60)
        for _, row in df_bf.iterrows():
            antecedent = ', '.join(sorted(row['Antecedent'])) if isinstance(row['Antecedent'], (set, list, tuple)) else row['Antecedent']
            consequent = ', '.join(sorted(row['Consequent'])) if isinstance(row['Consequent'], (set, list, tuple)) else row['Consequent']
            support = round(row['Support'], 2)
            confidence = round(row['Confidence'], 2)
            print(f"{{{antecedent}}}  -->  {{{consequent}}}   (support = {support}, confidence = {confidence})")
        print("-" * 60)
    else:
        print("⚠️ No association rules found.")
    print("\n📊 SUMMARY")
    
    
    timing_data = {
                     "Algorithm": ["Brute Force Apriori", "MLXtend Apriori", "FP-Growth"],
                     "Running Time (seconds)": [round(time_bf, 4), round(time_ml, 4), round(time_fp, 4)]
                 }
    df_timing = pd.DataFrame(timing_data,columns=['Algorithm','Running Time (seconds)'])

    print("\n⏱️  Algorithm Timing Comparison")
    print("-" * 60)
    print(df_timing.to_string(index=False))
    print("-" * 60)


    print(f"Brute Force Rules: {len(brute_force_normalized)}")
    print(f"Apriori Rules:     {len(apriori_normalized)}")
    print(f"FP-Growth Rules:   {len(fpgrowth_normalized)}")

    print("\n🔁 OVERLAPS")
    print(f"Brute Force ∩ Apriori: {len(brute_force_normalized & apriori_normalized)}")
    print(f"Brute Force ∩ FP-Growth: {len(brute_force_normalized & fpgrowth_normalized)}")
    print(f"Apriori ∩ FP-Growth: {len(apriori_normalized & fpgrowth_normalized)}")

    bf_unique = brute_force_normalized - (apriori_normalized | fpgrowth_normalized)
    ml_unique = apriori_normalized - (brute_force_normalized | fpgrowth_normalized)
    fp_unique = fpgrowth_normalized - (brute_force_normalized | apriori_normalized)

    
    if not bf_unique and not ml_unique and not fp_unique:
        print("✅ All algorithms produced identical rules.")
    else:
        print("\n❌ DIFFERENCES (Unique Rules)")
        if bf_unique:
            print("\nUnique to Brute Force Apriori:")
            print(pd.DataFrame(list(bf_unique), columns=["Antecedent", "Consequent", "Support", "Confidence"]))
        if ml_unique:
            print("\nUnique to MLXtend Apriori:")
            print(pd.DataFrame(list(ml_unique), columns=["Antecedent", "Consequent", "Support", "Confidence"]))
        if fp_unique:
            print("\nUnique to FP-Growth:")
            print(pd.DataFrame(list(fp_unique), columns=["Antecedent", "Consequent", "Support", "Confidence"]))

    print("\n✅ Comparison complete — results summarized above.")

if __name__ == "__main__":
    main()
