"""
Pattern Mining
===============
- Apriori and FP-Growth for frequent itemsets
- PrefixSpan for sequential pattern mining (from scratch)
- Negative sequential pattern mining
- Pattern evaluation: support, confidence, lift, conviction
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
from dm_cli.utils import show_csv


# ── Prepare Transactions ──────────────────────────────────────

def prepare_transactions(df, config):
    """
    Convert discretized data into transaction format for Apriori/FP-Growth.
    Each transaction = one row's pattern items across discretized + categorical columns.
    """
    print("\nPreparing transactions for pattern mining...")
    group_col = config.get('group_col')
    numeric_cols = config.get('numeric_cols', [])

    # Collect item columns (bins, direction, day, group)
    item_cols = []
    for col in numeric_cols:
        bin_col = f'{col}_Bin'
        if bin_col in df.columns:
            item_cols.append(bin_col)

    if 'Direction' in df.columns:
        item_cols.append('Direction')
    if 'Day' in df.columns:
        item_cols.append('Day')
    if group_col and group_col in df.columns:
        item_cols.append(group_col)

    if not item_cols:
        print("  No discretized columns found. Run preprocessing first.")
        return None, None

    # Build transactions
    transactions = []
    for _, row in df[item_cols].dropna().iterrows():
        tx = []
        for col in item_cols:
            val = str(row[col])
            if col == group_col:
                tx.append(f'{group_col}_{val}')
            elif '_Bin' in col:
                base = col.replace('_Bin', '')
                tx.append(f'{base}_{val}')
            else:
                tx.append(f'{col}_{val}')
        transactions.append(tx)

    print(f"  Created {len(transactions)} transactions with "
          f"{len(set(item for tx in transactions for item in tx))} items")

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    tx_df = pd.DataFrame(te_array, columns=te.columns_)

    return tx_df, transactions


# ── Apriori ───────────────────────────────────────────────────

def run_apriori(transaction_df, min_support=0.02):
    """Run Apriori algorithm to find frequent itemsets."""
    print(f"\nRunning Apriori (min_support={min_support})...")
    frequent_items = apriori(transaction_df, min_support=min_support,
                             use_colnames=True)
    print(f"  Found {len(frequent_items)} frequent itemsets")

    print(f"\n  Top 15 frequent itemsets (Apriori):")
    top = frequent_items.nlargest(15, 'support')
    print(top.to_string())

    # Generate association rules
    if len(frequent_items) > 0:
        rules = association_rules(frequent_items, metric='confidence',
                                  min_threshold=0.3, num_itemsets=len(frequent_items))
        print(f"\n  Generated {len(rules)} association rules")
    else:
        rules = pd.DataFrame()

    return frequent_items, rules


# ── FP-Growth ─────────────────────────────────────────────────

def run_fp_growth(transaction_df, min_support=0.02):
    """Run FP-Growth algorithm for comparison with Apriori."""
    print(f"\nRunning FP-Growth (min_support={min_support})...")
    frequent_items = fpgrowth(transaction_df, min_support=min_support,
                              use_colnames=True)
    print(f"  Found {len(frequent_items)} frequent itemsets")

    print(f"\n  Top 15 frequent itemsets (FP-Growth):")
    top = frequent_items.nlargest(15, 'support')
    print(top.to_string())

    return frequent_items








def top_patterns_table(frequent_items, output_dir):
    """Print and save top-10 positive patterns."""
    print("\n" + "=" * 50)
    print("  TOP-10 POSITIVE PATTERNS")
    print("=" * 50)
    if frequent_items is not None and len(frequent_items) > 0:
        top_pos = frequent_items.nlargest(10, 'support')
        print(top_pos.to_string())
        top_pos.to_csv(os.path.join(output_dir, 'top_positive_patterns.csv'), index=False)

    print("\nSaved pattern tables to outputs/")


# ── Main ──────────────────────────────────────────────────────

def run_pattern_mining(df, output_dir, config):
    """Run all pattern mining tasks."""
    print("\n" + "="*60)
    print("  PATTERN MINING")
    print("="*60)

    # Prepare transactions
    tx_df, transactions = prepare_transactions(df, config)
    if tx_df is None:
        return [], pd.DataFrame(), [], []

    # Apriori
    apriori_items, rules = run_apriori(tx_df, 0.02)

    # FP-Growth
    fp_items = run_fp_growth(tx_df, 0.02)

    # Summary tables
    top_patterns_table(apriori_items, output_dir)

    return apriori_items, rules, [], []
