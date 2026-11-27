# MSCS 634 Lab 6: Association Rule Mining with Apriori and FP-Growth

**Todd Simonson**
MSCS-634: Advanced Big Data and Data Mining
Dr. Satish Penmatsa

## Purpose

This lab mines frequent itemsets and association rules from a real transactional dataset with two algorithms, **Apriori** and **FP-Growth**. It then compares their output and efficiency. The notebook:

- Cleans the raw transactions and builds a one-hot invoice-by-item matrix.
- Explores the data with Seaborn bar plots, histograms, and co-occurrence and lift heatmaps.
- Mines frequent itemsets with both algorithms at the same support threshold.
- Generates rules scored by support, confidence, lift, leverage, and conviction.
- Compares runtime and peak memory across support thresholds from 5% down to 0.2%.

## Dataset

**Online Retail** (Chen, 2015), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/352/online+retail

The file contains 541,909 invoice lines from a UK-based online giftware retailer, dated 1 December 2010 to 9 December 2011. Many of its customers are wholesalers. Each invoice is treated as one transaction, and each product on it as an item.

| | Raw | After cleaning |
|---|---|---|
| Invoice lines | 541,909 | 391,153 |
| Invoices (transactions) | 25,900 | 18,402 |
| Distinct items | 4,070 stock codes | 3,632 |
| Customers | | 4,334 |

The notebook downloads the data from UCI on the first run (about 23 MB) and saves it in `data/`. The `data/` folder is not committed to the repository.

## Repository Contents

| File | Description |
|---|---|
| `MSCS_634_Lab_6.ipynb` | Notebook with data preparation, both algorithms, rule analysis, visualizations, and the comparative analysis |
| `requirements.txt` | Python packages needed to run the notebook |

## How to Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook MSCS_634_Lab_6.ipynb
```

The full notebook takes about 5 minutes, most of it spent timing the algorithms. Standard Apriori peaks at about 3.6 GB of memory at the main threshold.

## Results

The minimum support is 1.5% (277 invoices) and the minimum confidence is 0.5.

| | Apriori (standard) | Apriori (low-memory mode) | FP-Growth |
|---|---|---|---|
| Frequent itemsets | 467 | 467 | 467 |
| Association rules | 74 | 74 | 74 |
| Median runtime | 6.69 s | 0.17 s | 0.61 s |
| Peak memory | 3,569 MB | 8 MB | 50 MB |
| Fastest at (of 10 thresholds) | 0 | 8 | 2 (0.25%, 0.2%) |

## Key Insights

- **Both algorithms return identical results.** Apriori and FP-Growth found the same 467 itemsets with the same support values and the same 74 rules. Both are exact algorithms, so the choice between them is purely about efficiency.
- **FP-Growth beat standard Apriori by a wide margin.** It was about 11 times faster and used 71 times less memory. Standard Apriori counted 64,620 candidate pairs against all 18,402 invoices (1.19 billion checks), and only 101 of those candidates (0.16%) were frequent. Its memory follows 3 x invoices x C(frequent items, 2) bytes, which reaches an estimated 10.9 GB at 1% support, so it could not be run below 1.5%.
- **Sparsity made a smarter Apriori the fastest overall.** mlxtend's low-memory mode counts each candidate only on invoices containing its prefix item. That cut the work 38-fold, making it about 3.5 times faster than FP-Growth at 1.5%. The same sparsity weakens FP-Growth. Its tree stores 1.3 item occurrences per node, almost no compression. FP-Growth overtook low-memory Apriori only once support fell to 0.25%, where there are 23,446 itemsets up to 8 items long.
- **Customers buy by product range.** All 74 rules connect items from the same range: Regency teacups, lunch bags, jumbo bags, alarm clocks, Christmas ornaments. Even at 0.5% support, only 4 of 4,519 rules link different product types.
- **The strongest rules point to complete-the-set behavior:**
  - **Regency teacups:** customers with the pink and roses teacups buy the green one 89% of the time (lift 23.8).
  - **Scandinavian Christmas ornaments:** the wooden star predicts the wooden heart with a lift of 29.3.
  - **Direction matters:** pink teacup -> green has confidence 0.83, but green -> pink only 0.67, with the same lift.
- **Lift ranks rules here rather than filtering them.** No item is on more than 10.7% of invoices, so a confidence of 0.5 already guarantees a lift of at least 4.65.

## Challenges and Decisions

1. **Rows that are not purchases.**
   - Cancellations (9,288 lines), zero- or negative-price lines, and charge codes were removed with logged filters. The charge codes include postage, carriage, bank and Amazon fees, manual adjustments, and gift vouchers.
   - Postage alone would otherwise have produced rules about shipping.
2. **Inconsistent product names.** 205 stock codes have more than one description. Each code was mapped to its most common description, and 26 names shared by several codes were merged.
3. **Invoices without a CustomerID were removed.** The 1,371 such invoices had atypical baskets (median 38 distinct items versus 15, up to 1,106) and could not be tied to a customer.
4. **Choosing the support threshold.**
   - No item pair reaches 3% support, so higher thresholds return no rules.
   - Exact pair counts for every threshold were computed with one sparse matrix product before mining. At 1.5% there are 360 frequent items and 101 pairs, and standard Apriori fits in memory.
5. **Apriori's memory use.**
   - mlxtend's standard Apriori builds each level's candidates as one dense Boolean array.
   - The level-2 peak was derived as a formula and confirmed with `tracemalloc` (estimate 3,567 MB, measured 3,569 MB).
   - The threshold scan uses the formula to skip standard Apriori wherever it would exceed 4 GB.
6. **Separating the algorithm from its implementation.** FP-Growth's large lead over standard Apriori raised the question of how much came from the algorithm and how much from how Apriori counts candidates. Apriori's low-memory mode generates the same candidates but counts them differently, so it was added as a third configuration.
7. **Fair timing.** `tracemalloc` slows the code it traces, so runtimes and memory were measured in separate runs, and each runtime is the median of three. Exact seconds vary between runs; the ordering and scaling patterns are the stable result.

## References

Chen, D. (2015). *Online retail* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

Han, J., Pei, J., & Tong, H. (2022). *Data mining: Concepts and techniques* (4th ed.). Morgan Kaufmann.

Raschka, S. (2018). MLxtend: Providing machine learning and data science utilities and extensions to Python's scientific computing stack. *Journal of Open Source Software, 3*(24), 638. https://doi.org/10.21105/joss.00638
