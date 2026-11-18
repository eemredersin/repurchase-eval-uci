# repurchase-eval-uci

An evaluation harness for repurchase prediction on the public [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) dataset: will a customer order again within 7, 14, 30, 60 or 90 days?

It compares simple, interpretable models with machine-learning models under a leakage-safe protocol, in two prediction designs. I built it as the public-data stage of an applied research project on customer behaviour models; the version that runs on client data is not part of this repository.

## Why two designs

- **Order-time design.** One prediction right after each order: "will this customer order again within 30 days?" This is the usual set-up in the literature.
- **Frozen-date design.** One prediction per customer on fixed calendar dates: "as of today, who will order in the next 30 days?" This is the question a marketing team or an engagement agent actually asks. Every model sees the days of silence since the last order.

The two designs can rank the same models differently, which is the main reason this harness exists.

## Protocol

- **Customer-level splits**: no customer appears in both train and test.
- **Calendar censoring**: a row only counts if its whole horizon is inside the data; no rows are dropped or kept based on the outcome.
- **Time splits**: train on early dates, test on later ones; the HMM is refit only on orders before the test period.
- **Point-in-time features**: every feature uses only orders before the decision point (for example, tenure counts from the first order, and the HMM filter is causal).
- **Uncertainty**: several seeds, and bootstrap intervals over test customers.

## Models

- Baselines: persistence (mean past gap), a lapse rule (days since last order / own median gap), RFM segments, BG/NBD.
- Machine learning: logistic regression, random forest, LightGBM, a GRU on the order sequence (PyTorch, optional).
- Interpretable state models: Gaussian HMMs on order gaps (raw, log and cadence-normalised gaps), and a survival-aware HMM that updates the state with the days of silence, with an optional "gone for good" (dropout) term.

## Run

```bash
pip install -r requirements.txt
mkdir -p data   # put online_retail_II.csv here, or set RETAIL_CSV=/path/to/file.csv
python repurchase_eval.py
```

Settings are at the top of the script. `MODE = "smoke"` is a tiny run to catch errors, `"quick"` uses 3 seeds, `"full"` 5 seeds with more tuning, `"many"` 10 seeds. The script also runs as a single Kaggle cell (it finds the dataset under `/kaggle/input` and writes to `/kaggle/working`).

Results go to `outputs/` as CSV files (per-model metrics, summaries, bootstrap intervals, frozen-date and time-split tables), and the log prints the main tables.

## Structure

One script, in blocks, so it can run top to bottom in a notebook:

| Block | Content |
| --- | --- |
| Data pipeline | cleaning, invoices merged into purchases, features |
| 1 | frames, customer-level splits, metrics |
| 2 | classical models and HMMs |
| 3 | GRU |
| 4 | BG/NBD (TabPFN optional, off by default for licence reasons) |
| 5 | robustness: relative target, censoring rule, time split |
| 6 | customer KPIs per state |
| 7 | cost, bootstrap, summary |
| 8 | frozen-date design, survival HMMs, time split |
| 9 | save |

Each part runs inside a `safe()` wrapper, so one failing model does not stop the run. The header of the script lists what changed in each version and why.

## Data

UCI Online Retail II (Chen, 2012), licensed CC BY 4.0. The data is not included; download it from the UCI repository or Kaggle.
