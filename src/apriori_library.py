
import pandas as pd
from itertools import combinations
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
import warnings
import logging

# Suppress all logs and warnings
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.CRITICAL)

def mlxtend_apriori_rules(file_path, support_threshold, confidence_threshold):
    data = pd.read_csv(file_path)
    data['Transaction'] = data['Transaction'].apply(lambda x: x.split(','))

    all_items = sorted(set(item for sublist in data['Transaction'] for item in sublist))
    encoded_data = pd.DataFrame([[1 if item in t else 0 for item in all_items] for t in data['Transaction']], columns=all_items)

    frequent_itemsets = apriori(encoded_data, min_support=support_threshold, use_colnames=True)
    if frequent_itemsets.empty:
               print("⚠️ No frequent itemsets found — skipping rule generation for  Apriori.")
               return [],[]
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=confidence_threshold)

    return frequent_itemsets,[(set(r['antecedents']), set(r['consequents']), r['support'], r['confidence']) for _, r in rules.iterrows()]