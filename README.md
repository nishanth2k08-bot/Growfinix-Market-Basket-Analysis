# Task 4: Retail — Market Basket Analysis (Association Rules)

**Tech Stack:** Python, Pandas, `Mlxtend` (`TransactionEncoder`, `apriori`, `association_rules`), Seaborn

## Objective
Extract hidden co-purchase patterns from **9,500** supermarket checkout baskets across **33** unique items (average basket size: **3.45** items) to power a retail recommendation engine.

## Implementation Process
1. **One-Hot Basket Encoding:** Converted transaction lists into a boolean matrix via `TransactionEncoder`.
2. **Apriori Mining:** Extracted **212** frequent itemsets (`min_support=0.012`) and **62** strong association rules (`lift >= 1.25`, `confidence >= 0.25`).
3. **Recommendation Engine:** Implemented `recommend_products(cart_items, rules_df)` to rank complementary checkout suggestions by Lift and Confidence.

## Top 10 Discovered Rules
| Association Rule | Support | Confidence | Lift |
| --- | --- | --- | --- |
| butter, domestic eggs -> brown bread | 0.0178 | 0.8086 | 8.8398 |
| brown bread, butter -> domestic eggs | 0.0178 | 0.593 | 7.0241 |
| sugar -> coffee, whole milk | 0.0175 | 0.2785 | 6.4067 |
| coffee, whole milk -> sugar | 0.0175 | 0.4019 | 6.4067 |
| sugar, whole milk -> coffee | 0.0175 | 0.6171 | 6.27 |
| brown bread, domestic eggs -> butter | 0.0178 | 0.6213 | 6.2067 |
| whipped/sour cream, yogurt -> curd | 0.0139 | 0.4244 | 6.1372 |
| curd, yogurt -> whipped/sour cream | 0.0139 | 0.6027 | 5.9771 |
| other vegetables, pip fruit -> citrus fruit | 0.0154 | 0.5233 | 4.6116 |
| white bread -> butter | 0.0368 | 0.437 | 4.3649 |

## Screenshots
![Item Frequencies](./screenshots/01_item_frequencies.png)
![Association Rules](./screenshots/02_association_rules.png)
![Cross-Sell Lift Matrix](./screenshots/03_lift_heatmap.png)
