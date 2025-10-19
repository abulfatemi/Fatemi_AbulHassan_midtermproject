import pandas as pd
from itertools import combinations
import warnings
import logging

# Suppress all logs and warnings
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.CRITICAL)

def brute_force_apriori(file_path, support_threshold, confidence_threshold):
    data = pd.read_csv(file_path)
    data['Transaction'] = data['Transaction'].apply(lambda x: set(x.split(',')))

    transactions = data['Transaction'].tolist()
    all_items = sorted(set().union(*transactions))
    total_transactions = len(transactions)
    frequent_itemsets=[]
    for i in range(1, len(all_items) + 1):
        for combo in combinations(all_items, i):
            support = sum(1 for t in transactions if set(combo).issubset(t)) / total_transactions
            if support >= support_threshold:
                frequent_itemsets.append((set(combo), support))

    rules = []

    # Check if there are any frequent itemsets
    if len(frequent_itemsets) > 0:
        for itemset, support in frequent_itemsets:
            if len(itemset) > 1:
                for i in range(1, len(itemset)):
                    for antecedent in combinations(itemset, i):
                        antecedent = set(antecedent)
                        consequent = itemset - antecedent
                        antecedent_support = next((s for items, s in frequent_itemsets if items == antecedent), 0)
                        if antecedent_support > 0:
                            confidence = support / antecedent_support
                            if confidence >= confidence_threshold:
                                rules.append((antecedent, consequent, support, confidence))
    else:
        print("No frequent itemsets found — no rules can be generated.")

    return frequent_itemsets,rules

def normalize(df):
    # Convert list-like Antecedent/Consequent to tuples for hashable set entries
    return set([
        (tuple(sorted(a)) if isinstance(a, (list, set)) else a,
         tuple(sorted(c)) if isinstance(c, (list, set)) else c,
         round(s, 4), round(conf, 4))
        for a, c, s, conf in zip(df["Antecedent"], df["Consequent"], df["Support"], df["Confidence"])
    ])