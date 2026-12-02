"""
Task 4: Retail - Market Basket Analysis (Association Rules)
Growfinix Machine Learning Internship (2026)

Tech Stack: Python, Pandas, Mlxtend (Apriori Algorithm, Association Rules)
Focus: Discovering co-purchase patterns from supermarket transactions and building
       a retail product recommendation engine based on Support, Confidence, and Lift.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_or_create_dataset(csv_path: Path) -> list[list[str]]:
    """Load or generate realistic supermarket basket transactions (9,500 baskets)."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        return [str(x).split("|") for x in df["items"].tolist()]

    rng = np.random.default_rng(42)

    base_items = {
        "whole milk": 0.25,
        "other vegetables": 0.19,
        "rolls/buns": 0.18,
        "soda": 0.17,
        "yogurt": 0.14,
        "bottled water": 0.11,
        "root vegetables": 0.11,
        "tropical fruit": 0.10,
        "shopping bags": 0.09,
        "sausage": 0.09,
        "pastry": 0.09,
        "citrus fruit": 0.08,
        "bottled beer": 0.08,
        "newspapers": 0.08,
        "canned beer": 0.08,
        "pip fruit": 0.07,
        "fruit/vegetable juice": 0.07,
        "whipped/sour cream": 0.07,
        "brown bread": 0.06,
        "domestic eggs": 0.06,
        "butter": 0.05,
        "margarine": 0.05,
        "coffee": 0.05,
        "sugar": 0.04,
        "curd": 0.05,
        "beef": 0.05,
        "pork": 0.05,
        "chicken": 0.04,
        "frozen vegetables": 0.04,
        "chocolate": 0.04,
        "white bread": 0.04,
        "cream cheese": 0.04,
        "napkins": 0.05,
    }

    # Co-purchase bundles simulating real consumer behavior
    bundles = [
        (["white bread", "butter"], 0.045, 0.72),
        (["brown bread", "butter", "domestic eggs"], 0.035, 0.68),
        (["coffee", "sugar", "whole milk"], 0.035, 0.65),
        (["root vegetables", "other vegetables", "whole milk"], 0.05, 0.62),
        (["yogurt", "tropical fruit", "whole milk"], 0.045, 0.60),
        (["rolls/buns", "sausage", "soda"], 0.045, 0.64),
        (["citrus fruit", "pip fruit", "other vegetables"], 0.035, 0.58),
        (["whipped/sour cream", "curd", "yogurt"], 0.03, 0.62),
        (["pastry", "coffee"], 0.03, 0.60),
    ]

    transactions: list[list[str]] = []
    n_baskets = 9500
    items_list = list(base_items.keys())
    probs = np.array(list(base_items.values()))

    for _ in range(n_baskets):
        basket = set()
        # Independent draws
        drawn = rng.random(len(items_list)) < probs
        for item, keep in zip(items_list, drawn):
            if keep:
                basket.add(item)

        # Bundle co-purchase correlations
        for bundle_items, trigger_p, follow_p in bundles:
            if rng.random() < trigger_p:
                basket.add(bundle_items[0])
                for extra in bundle_items[1:]:
                    if rng.random() < follow_p:
                        basket.add(extra)

        if not basket:
            basket.add(rng.choice(["whole milk", "rolls/buns", "soda", "other vegetables"]))
        transactions.append(sorted(basket))

    df = pd.DataFrame(
        {
            "transaction_id": np.arange(1, n_baskets + 1),
            "item_count": [len(b) for b in transactions],
            "items": ["|".join(b) for b in transactions],
        }
    )
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Generated supermarket transactions dataset ({n_baskets:,} baskets).")
    return transactions


def recommend_products(
    cart_items: list[str] | set[str], rules_df: pd.DataFrame, top_n: int = 5
) -> list[dict]:
    """Recommend top complementary products given current items in a shopping cart."""
    cart = set(cart_items)
    matched = rules_df[rules_df["antecedents"].apply(lambda ant: ant.issubset(cart))].copy()
    matched = matched[~matched["consequents"].apply(lambda cons: cons.issubset(cart))]
    if matched.empty:
        return []

    matched = matched.sort_values(by=["lift", "confidence", "support"], ascending=False)
    recommendations = []
    seen = set()
    for _, row in matched.iterrows():
        for item in sorted(row["consequents"]):
            if item not in cart and item not in seen:
                seen.add(item)
                recommendations.append(
                    {
                        "recommended_item": item,
                        "based_on": sorted(row["antecedents"]),
                        "confidence": round(float(row["confidence"]), 4),
                        "lift": round(float(row["lift"]), 4),
                        "support": round(float(row["support"]), 4),
                    }
                )
            if len(recommendations) >= top_n:
                return recommendations
    return recommendations


def main() -> None:
    print("=" * 68)
    print("TASK 4: RETAIL MARKET BASKET ANALYSIS (APRIORI ALGORITHM)")
    print("=" * 68)

    transactions = load_or_create_dataset(DATA_DIR / "supermarket_baskets.csv")
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    basket_df = pd.DataFrame(te_ary, columns=te.columns_)

    avg_basket = float(np.mean([len(t) for t in transactions]))
    print(f"Transactions: {len(transactions):,} | Unique SKUs: {basket_df.shape[1]} | Avg Basket Size: {avg_basket:.2f}")

    # Plot 1: Top 15 Frequent Products & Basket Size Distribution
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    item_freq = basket_df.mean().sort_values(ascending=False).head(15) * 100
    sns.barplot(
        x=item_freq.values,
        y=item_freq.index,
        hue=item_freq.index,
        legend=False,
        palette="crest",
        ax=axes[0],
    )
    axes[0].set_title("Top 15 Most Purchased Supermarket Items (% of Baskets)", fontweight="bold")
    axes[0].set_xlabel("Support (%)")

    basket_sizes = [len(t) for t in transactions]
    sns.histplot(basket_sizes, bins=range(1, max(basket_sizes) + 2), color="#2E86AB", ax=axes[1])
    axes[1].axvline(avg_basket, color="#E63946", linestyle="--", lw=2, label=f"Mean = {avg_basket:.2f}")
    axes[1].set_title("Shopping Basket Size Distribution", fontweight="bold")
    axes[1].set_xlabel("Items per Basket")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "01_item_frequencies.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Apriori Frequent Itemsets & Association Rules
    frequent_itemsets = apriori(basket_df, min_support=0.012, use_colnames=True)
    frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.25)
    rules = rules[rules["confidence"] >= 0.25].sort_values(by=["lift", "confidence"], ascending=False)

    print(f"Frequent Itemsets found (min_support=0.012): {len(frequent_itemsets)}")
    print(f"Strong Association Rules (lift>=1.25, conf>=0.25): {len(rules)}")

    display_rules = rules.head(12).copy()
    display_rules["rule"] = (
        display_rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
        + "  ->  "
        + display_rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    )
    print("\nTop 10 Association Rules:")
    print(
        display_rules[["rule", "support", "confidence", "lift"]]
        .head(10)
        .to_string(index=False)
    )

    # Plot 2: Support vs Confidence colored by Lift + Top 12 Rules Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sc = axes[0].scatter(
        rules["support"],
        rules["confidence"],
        c=rules["lift"],
        cmap="viridis",
        s=rules["lift"] * 28,
        alpha=0.8,
        edgecolors="k",
        linewidth=0.4,
    )
    plt.colorbar(sc, ax=axes[0], label="Lift")
    axes[0].set_title("Association Rules: Support vs. Confidence (Size/Color = Lift)", fontweight="bold")
    axes[0].set_xlabel("Support")
    axes[0].set_ylabel("Confidence")

    sns.barplot(
        data=display_rules,
        x="lift",
        y="rule",
        hue="rule",
        legend=False,
        palette="magma",
        ax=axes[1],
    )
    axes[1].set_title("Top 12 Product Recommendation Rules by Lift", fontweight="bold")
    axes[1].set_xlabel("Lift")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "02_association_rules.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: 1-to-1 Lift Heatmap for top items
    single_rules = rules[
        (rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)
    ].copy()
    single_rules["ant"] = single_rules["antecedents"].apply(lambda s: next(iter(s)))
    single_rules["con"] = single_rules["consequents"].apply(lambda s: next(iter(s)))
    top_nodes = list(
        pd.concat([single_rules["ant"], single_rules["con"]]).value_counts().head(10).index
    )
    heat_df = (
        single_rules[single_rules["ant"].isin(top_nodes) & single_rules["con"].isin(top_nodes)]
        .pivot_table(index="ant", columns="con", values="lift", aggfunc="max")
        .fillna(1.0)
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(heat_df, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title("Cross-Selling Lift Matrix (Top Co-Purchased Products)", fontweight="bold")
    ax.set_xlabel("Recommended Item (Consequent)")
    ax.set_ylabel("Basket Item (Antecedent)")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "03_lift_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Test Recommendation Engine on sample carts
    sample_carts = [
        ["white bread"],
        ["coffee", "sugar"],
        ["root vegetables", "other vegetables"],
        ["rolls/buns", "sausage"],
    ]
    sample_recs = {
        " + ".join(cart): recommend_products(cart, rules, top_n=3) for cart in sample_carts
    }
    print("\nSample Cart Recommendations:")
    print(json.dumps(sample_recs, indent=2))

    top_rules_json = [
        {
            "antecedents": sorted(row["antecedents"]),
            "consequents": sorted(row["consequents"]),
            "support": round(float(row["support"]), 4),
            "confidence": round(float(row["confidence"]), 4),
            "lift": round(float(row["lift"]), 4),
        }
        for _, row in rules.head(10).iterrows()
    ]
    summary = {
        "task": "Task 4: Retail - Market Basket Analysis (Apriori)",
        "total_transactions": len(transactions),
        "unique_items": int(basket_df.shape[1]),
        "avg_basket_size": round(avg_basket, 2),
        "frequent_itemsets_count": int(len(frequent_itemsets)),
        "strong_rules_count": int(len(rules)),
        "top_rules": top_rules_json,
        "sample_recommendations": sample_recs,
    }
    (BASE_DIR / "outputs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[SUCCESS] Task 4 complete. Screenshots and summary saved.")


if __name__ == "__main__":
    main()
