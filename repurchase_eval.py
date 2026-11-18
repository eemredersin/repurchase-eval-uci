# =====================================================================
# Repurchase prediction: evaluation harness on UCI Online Retail II (v4.1, one script)
#
# v4 = v3 (order-time design, all fixes) + the frozen-date design ("the agent's question") + survival-aware HMMs, in one cell.
# Changes against v3:
#   NEW 1  BLOCK 8: frozen-date design. Monthly freeze dates; for every customer with >= 2 orders before the date:
#          "will they order within 7/14/30/60/90 days?" Every model gets the days of silence since the last order, except the
#          ones that by design cannot (persistence, naive HMM). GRU reads the order sequence plus one final "silent" step.
#   NEW 2  Survival-aware HMM: the state posterior is updated by P(silent this long | state); optional dropout probability
#          (gone for good), one number fitted on train rows. Raw-gap and log-gap HMMs.
#   NEW 3  Log-gap HMM ("log") fit once per split next to "raw" and "norm"; also scored in the order-time design.
#   FIX 3  Cadence-normalised HMM: the first row of each customer has no prior median, and v3 filled norm_gap with 1. One of
#          the four states learned only that filled value. v4 fits the norm HMM without those rows and treats them as missing
#          observations in the forward filter (no emission evidence).
#   v4.1   GRU trained GRU_REPEATS times per split in both designs (spread over repeats is printed); frozen-date time split
#          (train on early freeze dates, test on later ones, HMM refit on orders before the test period).
#   Also   BG/NBD prints are silenced; frozen-date BG/NBD uses penalizer 0.1 everywhere (more only if a fit fails).
#          TabPFN is OFF by default (TabPFN-3.5 weights are non-commercial); MODE "many" = 10 seeds.
#
# Blocks: DATA PIPELINE | 1 frame+splits | 2 classical models + HMMs | 3 GRU | 4 BG/NBD + TabPFN |
#         5 robustness (relative target, censoring sensitivity, time split) | 6 KPI layer | 7 cost, bootstrap, summary |
#         8 frozen-date design (+ survival HMMs, GRU, bootstrap, bands, calibration) | 9 save
# Run: python repurchase_eval.py  (data path: env var RETAIL_CSV, else data/online_retail_II.csv, else a Kaggle input folder).
# Install: pip install -r requirements.txt. GPU recommended for the GRU, not required; without PyTorch the GRU is skipped.
# First time? Run MODE = "smoke" (small, to catch crashes), then "quick", then "full" or "many".
# =====================================================================
import time, glob, subprocess, sys, warnings, traceback, os
warnings.filterwarnings("ignore")

# ------------------------------ SETTINGS ------------------------------
MODE = "quick"           # "smoke" = tiny run to catch errors | "quick" = 3 seeds | "full" = 5 seeds, more tuning | "many" = 10 seeds
CENSORING = "calendar"    # "calendar" (correct) | "legacy" = v2's main 30-day target (only for regression checks against v2)
RUN_GRU, RUN_BGNBD, RUN_TABPFN = True, True, False      # TabPFN-3.5 licence: non-commercial only -> off
RUN_REL, RUN_ABS, RUN_TIME, RUN_KPI, RUN_COST, RUN_BOOT = True, True, True, True, True, True
REL_K, REL_FLOOR, REL_CAP = 2.0, 7.0, 180.0     # relative target: return within clip(REL_K x own median gap, REL_FLOOR, REL_CAP) days
CHURN_K = 3.0                                   # relative churn: no order within CHURN_K x own median gap (min 14, max REL_CAP days)
CUT_DATES = ["2010-07-01", "2010-12-01", "2011-05-01"]   # time split: train < cutoff - 30d, test = the 180 days after the cutoff
TEST_DAYS = 180
TABPFN_MAX_MIN = 8        # stop TabPFN after the first split if that split alone took longer than this many minutes
RUN_FROZEN = True         # BLOCK 8
GRU_REPEATS = 3           # v4.1: train the GRU this many times per split (different initialisations); "gru" = repeat 0, as in v4
RUN_FZ_TIME = True        # v4.1: frozen-date time split (BLOCK 8b)
FZ_TIME_TRAIN_LAST = "2010-12-01"   # train on freeze dates up to here (labels end by +90 days = 2011-03-01)
FZ_TIME_TEST_FIRST = "2011-04-01"   # test on freeze dates from here; HMM for this test is refit on orders before this date
HORIZONS = [7, 14, 30, 60, 90]                   # frozen-date horizons (days after the freeze date)
FZ_FIRST = "2010-03-01"                          # first freeze date; then the 1st of every month while freeze + max(HORIZONS) <= end of data
FZ_MAX_LEN = 50                                  # frozen-date GRU: last 50 orders + the silent step
# -----------------------------------------------------------------------
CFG = {"smoke": dict(seeds=[1, 7], tune_iter=2, hmm_restarts=1, gru_epochs=4, gru_patience=2, tabpfn_rows=500, boot_B=20),
       "quick": dict(seeds=[1, 7, 13], tune_iter=5, hmm_restarts=2, gru_epochs=40, gru_patience=5, tabpfn_rows=3000, boot_B=200),
       "full":  dict(seeds=[1, 7, 13, 21, 33], tune_iter=10, hmm_restarts=3, gru_epochs=60, gru_patience=6, tabpfn_rows=10000, boot_B=500),
       "many":  dict(seeds=[1, 7, 13, 21, 33, 42, 55, 68, 79, 91], tune_iter=5, hmm_restarts=2, gru_epochs=40, gru_patience=5, tabpfn_rows=10000, boot_B=200)}[MODE]
FZ_BOOT_B = {"smoke": 20, "quick": 100, "full": 200, "many": 100}[MODE]
T0 = time.time()
def log(msg): print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)
def banner(msg): print("\n" + "=" * 70 + f"\n{msg}\n" + "=" * 70, flush=True)

def ensure(pkg):
    """Packages come from requirements.txt; this only fails early with a clear message."""
    try: __import__(pkg)
    except ImportError: raise SystemExit(f"missing package '{pkg}': run pip install -r requirements.txt")
ensure("hmmlearn"); ensure("lifetimes")
try: import torch  # noqa: F401  (optional: the GRU blocks need it)
except ImportError:
    if RUN_GRU: print("PyTorch not installed: GRU blocks are skipped"); RUN_GRU = False

import numpy as np, pandas as pd
from scipy.special import logsumexp
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from hmmlearn import hmm
import lightgbm as lgb

def safe(label, fn):
    """One failing model/part must not kill the whole run."""
    try: fn()
    except Exception as e:
        print(f"   !! {label} FAILED: {repr(e)[:300]}", flush=True); traceback.print_exc(limit=3)

# =====================================================================
# DATA PIPELINE
# =====================================================================
banner("DATA PIPELINE")
paths = [p for p in [os.environ.get("RETAIL_CSV"), "data/online_retail_II.csv"] if p and os.path.exists(p)] or \
        glob.glob("/kaggle/input/**/online_retail_II*.csv", recursive=True)
assert paths, "UCI csv not found: set RETAIL_CSV or put online_retail_II.csv in ./data (see README)"
RETAIL_PATH = paths[0]; log(f"reading {RETAIL_PATH}")
retail = pd.read_csv(RETAIL_PATH)

# clean: drop missing customer ids and cancelled invoices
retail_clean = retail.dropna(subset=["Customer ID"]).copy()
retail_clean = retail_clean[~retail_clean["Invoice"].astype(str).str.startswith("C")].copy()
retail_clean["InvoiceDate"] = pd.to_datetime(retail_clean["InvoiceDate"])
retail_clean["line_value"] = retail_clean["Price"] * retail_clean["Quantity"]

# collapse to invoice level
order_level = retail_clean.groupby(["Invoice", "Customer ID"]).agg(
    order_timestamp=("InvoiceDate", "first"), n_items=("StockCode", "count"),
    total_spend=("line_value", "sum")).reset_index()

# merge invoices < 2 hours apart into one "session" (near-duplicate invoices are a data artefact)
order_level = order_level.sort_values(["Customer ID", "order_timestamp"]).reset_index(drop=True)
merge_flag = (order_level.groupby("Customer ID")["order_timestamp"].diff().dt.total_seconds().lt(2 * 3600).fillna(False))
order_level["session_group"] = (~merge_flag).groupby(order_level["Customer ID"]).cumsum()
sessions = order_level.groupby(["Customer ID", "session_group"]).agg(
    order_timestamp=("order_timestamp", "first"), n_items=("n_items", "sum"),
    total_spend=("total_spend", "sum")).reset_index()
sessions = sessions.sort_values(["Customer ID", "order_timestamp"]).reset_index(drop=True)
sessions["days_since_prior_order"] = sessions.groupby("Customer ID")["order_timestamp"].diff().dt.total_seconds() / 86400

# drop customers with repeated wholesale-scale sessions (different population), winsorise the rest
ws = sessions[(sessions["total_spend"] > 5000) & (sessions["n_items"] > 15)]
wc = ws.groupby("Customer ID").size()
repeat_wholesalers = wc[wc >= 2].index
sessions_filtered = sessions[~sessions["Customer ID"].isin(repeat_wholesalers)].copy()      # INCLUDES each customer's first session
sessions_filtered["total_spend"] = sessions_filtered["total_spend"].clip(upper=sessions_filtered["total_spend"].quantile(0.99))
sessions_final = sessions_filtered.dropna(subset=["days_since_prior_order"]).copy()          # drops each customer's first session

# reorder ratio: share of items in a session that this customer had bought before (vectorised)
retail_sorted = retail_clean.sort_values(["Customer ID", "InvoiceDate"]).copy()
retail_sorted["is_reorder"] = retail_sorted.groupby(["Customer ID", "StockCode"]).cumcount() > 0
rws = retail_sorted.merge(order_level[["Invoice", "Customer ID", "session_group"]], on=["Invoice", "Customer ID"], how="inner")
session_reorder = rws.groupby(["Customer ID", "session_group"])["is_reorder"].mean().reset_index().rename(columns={"is_reorder": "reorder_ratio"})
sessions_final_v2 = sessions_final.merge(session_reorder, on=["Customer ID", "session_group"], how="left")

sessions_feat = sessions_final_v2.sort_values(["Customer ID", "order_timestamp"]).reset_index(drop=True)
sessions_feat["clumpiness"] = sessions_feat.groupby("Customer ID")["days_since_prior_order"].transform(lambda x: x.expanding().std().shift(1))
# FIX 1: tenure from the customer's FIRST order (taken from sessions_filtered, which still contains first sessions)
first_ts = sessions_filtered.groupby("Customer ID")["order_timestamp"].min()
sessions_feat["tenure_days"] = (sessions_feat["order_timestamp"] - sessions_feat["Customer ID"].map(first_ts)).dt.total_seconds() / 86400

log(f"pipeline done | sessions_final rows = {len(sessions_final)} (v2: 26224) | missing clumpiness = {int(sessions_feat['clumpiness'].isna().sum())} (v2: 7333) | "
    f"customers = {sessions_feat['Customer ID'].nunique()}")

# =====================================================================
# BLOCK 1: FULL FRAME (ev_all), MAIN FRAME (ev), CUSTOMER-LEVEL SPLITS, METRICS
# =====================================================================
banner("BLOCK 1 | frames, splits, metrics")
H = 30                                                  # main target: "returns within 30 days"
T_END = retail_clean["InvoiceDate"].max()               # last date in the data

ev_all = sessions_feat.copy().sort_values(["Customer ID", "order_timestamp"]).reset_index(drop=True)   # EVERY decision row (2nd order on); never thinned by outcome
ev_all["gap"] = ev_all["days_since_prior_order"].clip(lower=0.01)
g = ev_all.groupby("Customer ID")["gap"]
ev_all["gap_lag1"] = g.shift(1)
ev_all["gap_lag2"] = g.shift(2)
ev_all["prior_median"] = g.transform(lambda x: x.expanding().median().shift(1))
ev_all["hist_mean_gap"] = g.transform(lambda x: x.expanding().mean())
ev_all["hist_median_gap"] = g.transform(lambda x: x.expanding().median())
ev_all["norm_gap"] = (ev_all["gap"] / ev_all["prior_median"]).clip(0.05, 20).fillna(1.0)   # gap relative to the customer's own pace
ev_all["log_gap"] = np.log(ev_all["gap"])
ev_all["log_norm_gap"] = np.log(ev_all["norm_gap"])
ev_all["n_orders"] = ev_all.groupby("Customer ID").cumcount() + 2                         # first order is not a row, so counting starts at 2
ev_all["next_gap"] = ev_all.groupby("Customer ID")["gap"].shift(-1)
ev_all["days_to_end"] = (T_END - ev_all["order_timestamp"]).dt.total_seconds() / 86400
ev_all["log_n_items"] = np.log1p(ev_all["n_items"]); ev_all["log_spend"] = np.log1p(ev_all["total_spend"]); ev_all["log_tenure"] = np.log1p(ev_all["tenure_days"])

# main 30-day target, two censoring rules
ret30 = ev_all["next_gap"].notna() & (ev_all["next_gap"] <= H)
ev_all["label_legacy"] = np.where(ev_all["next_gap"].notna(), ret30.astype(float), np.where(ev_all["days_to_end"] >= H, 0.0, np.nan))   # v2: keeps late returners, drops late non-returners
ev_all["label_calendar"] = np.where(ev_all["days_to_end"] >= H, ret30.astype(float), np.nan)                                            # v3: eligibility by calendar only
lab_col = "label_calendar" if CENSORING == "calendar" else "label_legacy"
ev = ev_all.dropna(subset=[lab_col]).copy(); ev["label"] = ev[lab_col].astype(int)

# ---- sanity checks (all should say OK) ----
ok_rows = len(ev_all) == len(sessions_final)
ok_n = (ev_all.groupby("Customer ID")["n_orders"].max() == sessions_filtered.groupby("Customer ID").size().reindex(ev_all["Customer ID"].unique())).all()
ok_tenure = bool((ev_all["tenure_days"] + 1e-6 >= ev_all["days_since_prior_order"]).all())     # tenure since FIRST order can never be shorter than the last gap
log(f"CHECKS | ev_all has every non-first session: {'OK' if ok_rows else 'MISMATCH'} | order counts match sessions: {'OK' if ok_n else 'MISMATCH'} | "
    f"tenure counted from first order: {'OK' if ok_tenure else 'MISMATCH'}")
log(f"rows: ev_all {len(ev_all)} -> ev ({CENSORING}) {len(ev)} | base rate of return<={H}d = {ev['label'].mean():.3f} | "
    f"label-0 because never came back: {int(((ev['next_gap'].isna()) & (ev['label'] == 0)).sum())}")

BASIC_FEATS = ["gap", "reorder_ratio", "n_items", "total_spend"]
HIST_FEATS = ["gap", "gap_lag1", "gap_lag2", "norm_gap", "hist_mean_gap", "n_orders", "tenure_days", "clumpiness", "reorder_ratio"]
GAP_FEATS = ["gap", "gap_lag1", "gap_lag2", "norm_gap", "hist_mean_gap"]          # same information the HMM sees
NO_CAL = [f for f in HIST_FEATS if f not in ("n_orders", "tenure_days")]          # features that grow with calendar time
LGB_FIXED = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, verbose=-1, n_jobs=1)

# customer-level splits. Built from the LEGACY frame so the customer sets are identical to v2 whatever CENSORING is.
SEEDS = CFG["seeds"]; SPLITS = []; SPLIT_CUSTS = {}
leg = ev_all[ev_all["label_legacy"].notna()]
for s in SEEDS:
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=s).split(leg, groups=leg["Customer ID"]))
    tr_c, te_c = set(leg["Customer ID"].values[tr]), set(leg["Customer ID"].values[te]); SPLIT_CUSTS[s] = (tr_c, te_c)
    SPLITS.append((s, ev.index[ev["Customer ID"].isin(tr_c).values], ev.index[ev["Customer ID"].isin(te_c).values]))
log("splits (seed, train customers, test customers): " + str([(s, len(SPLIT_CUSTS[s][0]), len(SPLIT_CUSTS[s][1])) for s in SEEDS]))
def rows_of(df, custs): return df[df["Customer ID"].isin(custs)]

RESULTS, PRED = [], {}
def score_model(name, seed, df_te, p, prob=True):
    y = df_te["label"].values
    row = {"model": name, "seed": seed, "auc": roc_auc_score(y, p), "ap": average_precision_score(y, p)}
    if prob:
        row["logloss"] = log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)); row["acc@0.5"] = accuracy_score(y, (p >= 0.5).astype(int))
    RESULTS.append(row); PRED[(name, seed)] = pd.Series(p, index=df_te.index)
def split_lengths(df_part): return df_part.groupby("Customer ID", sort=False).size().values
def _lr(): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))

# =====================================================================
# BLOCK 2: CLASSICAL MODELS + HMMs (HMMs fit once per split, reused everywhere)
# =====================================================================
banner("BLOCK 2 | classical models + HMMs")
def emission_loglik(model, X):
    K = model.n_components; ll = np.zeros((X.shape[0], K))
    for k in range(K):
        c = np.asarray(model.covars_[k]); var = np.atleast_1d(np.diag(c) if c.ndim == 2 else c)
        ll[:, k] = -0.5 * np.sum(np.log(2 * np.pi * var) + (X - model.means_[k]) ** 2 / var, axis=1)
    return ll

def forward_filter(model, X, lengths, missing=None):
    """P(state_t | x_1..x_t): uses only past and present observations (no look-ahead). missing: rows with no observation (no evidence)."""
    ll = emission_loglik(model, X)
    if missing is not None: ll[np.asarray(missing, bool)] = 0.0
    logA = np.log(model.transmat_ + 1e-300); logpi = np.log(model.startprob_ + 1e-300)
    out = np.zeros_like(ll); start = 0
    for L in lengths:
        la = logpi + ll[start]; la -= logsumexp(la); out[start] = np.exp(la)
        for t in range(1, L):
            la = logsumexp(la[:, None] + logA, axis=0) + ll[start + t]; la -= logsumexp(la); out[start + t] = np.exp(la)
        start += L
    return out

def fit_hmm(X, lengths, K=4, seed=0, restarts=None):
    restarts = CFG["hmm_restarts"] if restarts is None else restarts
    best, best_ll = None, -np.inf       # EM is seed-sensitive: keep the best restart by TRAIN log-likelihood
    for r in range(restarts):
        m = hmm.GaussianHMM(n_components=K, covariance_type="diag", n_iter=60, random_state=seed * 100 + r).fit(X, lengths)
        ll = m.score(X, lengths)
        if ll > best_ll: best, best_ll = m, ll
    return best

def hmm_scores(F_tr, F_te, y_tr):
    """state -> return rate, learned on TRAIN rows (hard assignment, Laplace smoothed); test score = posterior-weighted mix of the rates."""
    hard = F_tr.values.argmax(1)
    rate = np.array([(y_tr[hard == k].sum() + 1) / ((hard == k).sum() + 2) for k in range(F_tr.shape[1])])
    return F_te.values @ rate

HMM_CACHE = {}
def build_hmm_cache():
    for i, (seed, tr_idx, te_idx) in enumerate(SPLITS, 1):
        tr = ev.loc[tr_idx]; d = {}
        for tag, col in [("raw", "gap"), ("log", "log_gap"), ("norm", "log_norm_gap")]:
            log(f"BLOCK 2 | fitting HMM '{tag}' | split {i}/{len(SPLITS)} (seed {seed})")
            if tag == "norm":       # FIX 3: the first row of each customer has no prior median -> not used in the fit, no evidence in the filter
                trf = tr[tr["prior_median"].notna()]; missing = ev_all["prior_median"].isna().values
            else:
                trf = tr; missing = None
            sc = StandardScaler(); Xtr = sc.fit_transform(trf[[col]].values)
            t0 = time.time(); m = fit_hmm(Xtr, split_lengths(trf), seed=seed); t_fit = time.time() - t0
            t0 = time.time(); F = forward_filter(m, sc.transform(ev_all[[col]].values), split_lengths(ev_all), missing=missing); t_inf = time.time() - t0   # causal filter over ALL rows
            order = np.argsort(m.means_[:, 0])                                           # tempo order: fastest -> slowest
            d[tag] = dict(m=m, sc=sc, col=col, order=order, t_fit=t_fit, t_inf=t_inf, n_inf=len(ev_all), F_all=pd.DataFrame(F[:, order], index=ev_all.index))
            if tag == "norm":       # FIX 3 check: how the real rows spread over the states
                occ = pd.Series(F[:, order][~missing].argmax(1)).value_counts(normalize=True).reindex(range(len(order)), fill_value=0)
                log(f"CHECK | norm HMM state shares on rows with a prior median: {occ.round(3).tolist()} (v3: one state held only the filled first rows; a share near 0 now just means fewer distinct regimes)")
        HMM_CACHE[seed] = d
safe("HMM cache", build_hmm_cache)

STATE = None
def build_state():
    global STATE
    F = HMM_CACHE[SPLITS[0][0]]["raw"]["F_all"]          # HMM of split 1, applied causally to ALL rows (descriptive use, not a performance claim)
    STATE = pd.Series(F.values.argmax(1), index=ev_all.index).map({0: "T1 fastest", 1: "T2", 2: "T3", 3: "T4 slowest"})
safe("STATE", build_state)
STATE_ORDER = ["T1 fastest", "T2", "T3", "T4 slowest"]

RF_GRID = {"randomforestclassifier__n_estimators": [200, 400], "randomforestclassifier__max_depth": [4, 6, 8, 12],
           "randomforestclassifier__min_samples_leaf": [5, 20, 50]}
LGB_GRID = {"num_leaves": [7, 15, 31], "learning_rate": [0.02, 0.05, 0.1], "n_estimators": [150, 300, 500],
            "min_child_samples": [20, 50, 100], "subsample": [0.7, 1.0], "colsample_bytree": [0.7, 1.0]}
BEST_PARAMS = {}
def tuned(est, grid, X, y, groups):
    s = RandomizedSearchCV(est, grid, n_iter=CFG["tune_iter"], cv=GroupKFold(n_splits=3), scoring="roc_auc", random_state=0, n_jobs=-1)
    s.fit(X, y, groups=groups); return s.best_estimator_, s.best_params_

def m_persistence(tr, te, seed): score_model("persistence", seed, te, -te["hist_mean_gap"].values, prob=False)
def m_logreg(tr, te, seed):
    score_model("logreg_history", seed, te, _lr().fit(tr[HIST_FEATS], tr["label"]).predict_proba(te[HIST_FEATS])[:, 1])
def m_logreg_gap(tr, te, seed):
    score_model("logreg_gap_only", seed, te, _lr().fit(tr[GAP_FEATS], tr["label"]).predict_proba(te[GAP_FEATS])[:, 1])
def m_rf(tr, te, seed):
    rf, bp = tuned(make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(random_state=seed, n_jobs=-1)),
                   RF_GRID, tr[HIST_FEATS], tr["label"], tr["Customer ID"]); BEST_PARAMS[("rf", seed)] = bp
    score_model("rf_history_tuned", seed, te, rf.predict_proba(te[HIST_FEATS])[:, 1])
def m_lgb_basic(tr, te, seed):
    m = lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=seed, verbose=-1).fit(tr[BASIC_FEATS], tr["label"])
    score_model("lgbm_basic", seed, te, m.predict_proba(te[BASIC_FEATS])[:, 1])
def m_lgb_tuned(tr, te, seed):
    m, bp = tuned(lgb.LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1), LGB_GRID, tr[HIST_FEATS], tr["label"], tr["Customer ID"])
    BEST_PARAMS[("lgbm", seed)] = bp
    score_model("lgbm_history_tuned", seed, te, m.predict_proba(te[HIST_FEATS])[:, 1])
def m_lgb_pair(tr, te, seed):      # same LightGBM settings with and without the HMM state probabilities as extra features
    F = HMM_CACHE[seed]["raw"]["F_all"]; ren = lambda k: f"hmm_s{k}"
    m0 = lgb.LGBMClassifier(random_state=seed, **LGB_FIXED).fit(tr[HIST_FEATS], tr["label"])
    m1 = lgb.LGBMClassifier(random_state=seed, **LGB_FIXED).fit(tr[HIST_FEATS].join(F.loc[tr.index].rename(columns=ren)), tr["label"])
    score_model("lgbm_fixed_history", seed, te, m0.predict_proba(te[HIST_FEATS])[:, 1])
    score_model("lgbm_fixed_history+hmm", seed, te, m1.predict_proba(te[HIST_FEATS].join(F.loc[te.index].rename(columns=ren)))[:, 1])
def m_hmm(tag, name):
    def f(tr, te, seed):
        F = HMM_CACHE[seed][tag]["F_all"]; score_model(name, seed, te, hmm_scores(F.loc[tr.index], F.loc[te.index], tr["label"].values))
    return f

CLASSIC = [("persistence", m_persistence), ("logreg_history", m_logreg), ("logreg_gap_only", m_logreg_gap), ("rf_history_tuned", m_rf),
           ("lgbm_basic", m_lgb_basic), ("lgbm_history_tuned", m_lgb_tuned), ("lgbm_fixed (+/- hmm features)", m_lgb_pair),
           ("hmm_raw_gap", m_hmm("raw", "hmm_raw_gap")), ("hmm_log_gap", m_hmm("log", "hmm_log_gap")), ("hmm_cadence_norm", m_hmm("norm", "hmm_cadence_norm"))]
for i, (seed, tr_idx, te_idx) in enumerate(SPLITS, 1):
    tr, te = ev.loc[tr_idx], ev.loc[te_idx]
    for name, fn in CLASSIC:
        log(f"BLOCK 2 | split {i}/{len(SPLITS)} (seed {seed}) | model: {name}")
        safe(name, lambda: fn(tr, te, seed))
log("BLOCK 2 done")

# =====================================================================
# BLOCK 3: GRU SEQUENCE MODEL (PyTorch) -- causal, one prediction per order
# =====================================================================
banner("BLOCK 3 | GRU sequence model")
def block3():
    import torch, torch.nn as nn
    SEQ = ["log_gap", "log_norm_gap", "log_n_items", "log_spend", "reorder_ratio", "log_tenure"]
    def to_seq(df_part, mu=None, sd=None):
        X = df_part[SEQ].values.astype(np.float32)
        if mu is None: mu, sd = X.mean(0), X.std(0) + 1e-6
        X = (X - mu) / sd; y = df_part["label"].values.astype(np.float32); lens = split_lengths(df_part)
        N, L = len(lens), lens.max()
        Xp = np.zeros((N, L, X.shape[1]), np.float32); yp = np.zeros((N, L), np.float32); mk = np.zeros((N, L), np.float32); s = 0
        for i, l in enumerate(lens):
            Xp[i, :l], yp[i, :l], mk[i, :l] = X[s:s + l], y[s:s + l], 1.0; s += l
        return Xp, yp, mk, mu, sd
    class GRUNet(nn.Module):
        def __init__(self, d_in, h=32):
            super().__init__(); self.gru = nn.GRU(d_in, h, batch_first=True); self.out = nn.Linear(h, 1)   # unidirectional => step t sees only steps <= t
        def forward(self, x): o, _ = self.gru(x); return self.out(o).squeeze(-1)
    for i, (seed, tr_idx, te_idx) in enumerate(SPLITS, 1):
        log(f"BLOCK 3 | split {i}/{len(SPLITS)} (seed {seed}) | model: gru")
        tr, te = ev.loc[tr_idx], ev.loc[te_idx]
        cust = tr["Customer ID"].unique(); va_c = np.random.default_rng(seed).choice(cust, int(0.15 * len(cust)), replace=False)
        va, tr2 = tr[tr["Customer ID"].isin(va_c)], tr[~tr["Customer ID"].isin(va_c)]
        Xtr, ytr, mtr, mu, sd = to_seq(tr2); Xva, yva, mva, _, _ = to_seq(va, mu, sd); Xte, yte, mte, _, _ = to_seq(te, mu, sd)
        Xtr_t, ytr_t, mtr_t = map(torch.tensor, (Xtr, ytr, mtr)); Xva_t, yva_t, mva_t = map(torch.tensor, (Xva, yva, mva))
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        for rpt in range(GRU_REPEATS):                       # same data and validation split, different initialisation
          torch.manual_seed(seed + 1000 * rpt); net = GRUNet(Xtr.shape[2]); opt = torch.optim.Adam(net.parameters(), lr=5e-3)
          best, best_state, wait = 1e9, None, 0
          for ep in range(CFG["gru_epochs"]):
            net.train(); perm = torch.randperm(len(Xtr_t))
            for j in range(0, len(perm), 64):
                b = perm[j:j + 64]; l = (lossf(net(Xtr_t[b]), ytr_t[b]) * mtr_t[b]).sum() / mtr_t[b].sum()
                opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval()
            with torch.no_grad(): vl = ((lossf(net(Xva_t), yva_t) * mva_t).sum() / mva_t.sum()).item()
            if vl < best - 1e-4: best, best_state, wait = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= CFG["gru_patience"]: break
          net.load_state_dict(best_state)
          with torch.no_grad(): p = torch.sigmoid(net(torch.tensor(Xte))).numpy()
          p_flat = p[mte.astype(bool)]; assert len(p_flat) == len(te)
          name = "gru" if rpt == 0 else f"gru_rep{rpt}"
          score_model(name, seed, te, p_flat); log(f"   {name}: stopped at epoch {ep + 1}, best val loss {best:.4f}")
if RUN_GRU: safe("BLOCK 3 (GRU)", block3)
def gru_spread(rows, key):
    """rows: list of dicts with model, seed, auc (and h for frozen). Prints mean AUC and the spread over GRU repeats per split."""
    d = pd.DataFrame(rows); d = d[d["model"].str.match(r"^gru(_rep\d+)?$")]
    if d.empty or d["model"].nunique() < 2: return
    g = d.groupby(key)["auc"].agg(["mean", "std", "min", "max"]); g["range"] = g["max"] - g["min"]
    print(f"\n=== GRU over {GRU_REPEATS} initialisations (same data) ===\n", g.round(4).to_string())
    print("mean spread (max - min) over repeats:", round(float(g["range"].mean()), 4), "| compare with the gaps between models")
if RUN_GRU: safe("GRU spread (order-time)", lambda: gru_spread(RESULTS, ["seed"]))
else: log("BLOCK 3 skipped (RUN_GRU=False)")

# =====================================================================
# BLOCK 4: BG/NBD (classic buy-till-you-die) + TabPFN (tabular foundation model)
# =====================================================================
banner("BLOCK 4 | BG/NBD, TabPFN")
def block4a():
    from lifetimes import BetaGeoFitter
    gb = sessions_filtered.sort_values(["Customer ID", "order_timestamp"]).groupby("Customer ID")["order_timestamp"]    # includes first sessions
    summ = pd.DataFrame({"frequency": gb.size() - 1, "recency": (gb.max() - gb.min()).dt.total_seconds() / 86400,
                         "T": (T_END - gb.min()).dt.total_seconds() / 86400})                                           # all measured from the FIRST order
    for i, (seed, tr_idx, te_idx) in enumerate(SPLITS, 1):
        log(f"BLOCK 4 | split {i}/{len(SPLITS)} (seed {seed}) | model: bgnbd")
        te = ev.loc[te_idx]; fit_s = summ[~summ.index.isin(SPLIT_CUSTS[seed][1])]    # fit on everyone except test customers (incl. one-time buyers)
        bgf = BetaGeoFitter(penalizer_coef=0.01).fit(fit_s["frequency"], fit_s["recency"], fit_s["T"])
        x = (te["n_orders"] - 1).values.astype(float); t_x = te["tenure_days"].values.astype(float)   # tenure is now from the first order; decision time = just ordered, so T == t_x
        score_model("bgnbd", seed, te, np.asarray(bgf.conditional_expected_number_of_purchases_up_to_time(H, x, t_x, t_x)), prob=False)
if RUN_BGNBD: safe("BLOCK 4a (BG/NBD)", block4a)

def block4b():
    ensure("tabpfn")      # optional; non-commercial licence, off by default
    import torch
    from tabpfn import TabPFNClassifier      # API/version changes often; see the tabpfn README if this errors
    use_gpu = torch.cuda.is_available(); n_train = 10000 if use_gpu else CFG["tabpfn_rows"]
    log(f"TabPFN | GPU available: {use_gpu} | training rows per split: {n_train}")
    for i, (seed, tr_idx, te_idx) in enumerate(SPLITS, 1):
        log(f"BLOCK 4 | split {i}/{len(SPLITS)} (seed {seed}) | model: tabpfn_history"); t0 = time.time()
        tr, te = ev.loc[tr_idx], ev.loc[te_idx]; tr_s = tr.sample(n=min(len(tr), n_train), random_state=seed)
        imp = SimpleImputer(strategy="median").fit(tr_s[HIST_FEATS])
        clf = TabPFNClassifier(random_state=seed).fit(imp.transform(tr_s[HIST_FEATS]), tr_s["label"])
        score_model("tabpfn_history", seed, te, clf.predict_proba(imp.transform(te[HIST_FEATS]))[:, 1])
        mins = (time.time() - t0) / 60; log(f"   tabpfn: {mins:.1f} min for this split")
        if i == 1 and mins > TABPFN_MAX_MIN and len(SPLITS) > 1:
            print(f"   TabPFN is slow here (> {TABPFN_MAX_MIN} min/split): stopping after split 1. Re-run on GPU for all splits."); break
if RUN_TABPFN: safe("BLOCK 4b (TabPFN)", block4b)
else: log("TabPFN skipped (RUN_TABPFN=False)")

# =====================================================================
# BLOCK 5: ROBUSTNESS -- relative target, censoring sensitivity, time split
# =====================================================================
banner("BLOCK 5 | robustness checks")
def part_rel():
    banner("BLOCK 5a | relative target: return within clip(%.1f x own median gap, %d, %d) days -- only rows with that much follow-up" % (REL_K, REL_FLOOR, REL_CAP))
    e = ev_all.copy()                                                  # FULL frame, not thinned by outcome
    e["horizon"] = (REL_K * e["hist_median_gap"]).clip(lower=REL_FLOOR, upper=REL_CAP)
    n0 = len(e); e = e[e["days_to_end"] >= e["horizon"]].copy()        # eligibility: known at order time + calendar only
    e["y"] = (e["next_gap"].notna() & (e["next_gap"] <= e["horizon"])).astype(int)
    late_nr = int((e["next_gap"].isna() & (e["days_to_end"] < H)).sum())
    log(f"REL | rows {n0} -> {len(e)} | base rate {e['y'].mean():.3f} | median horizon {e['horizon'].median():.0f} d | "
        f"horizon-capped share {(REL_K * e['hist_median_gap'] > REL_CAP).mean():.3f} | "
        f"CHECK non-returners inside the last {H} days are present: {late_nr} rows ({'OK' if late_nr > 0 else 'PROBLEM: v2 had 0 here'})")
    out = []
    for seed, _, _ in SPLITS:
        tr, te = rows_of(e, SPLIT_CUSTS[seed][0]), rows_of(e, SPLIT_CUSTS[seed][1]); res = {"norm_gap_rule": -te["norm_gap"].values}
        res["logreg_history"] = _lr().fit(tr[HIST_FEATS], tr["y"]).predict_proba(te[HIST_FEATS])[:, 1]
        res["lgbm_fixed_history"] = lgb.LGBMClassifier(random_state=seed, **LGB_FIXED).fit(tr[HIST_FEATS], tr["y"]).predict_proba(te[HIST_FEATS])[:, 1]
        for tag, name in [("raw", "hmm_raw_gap"), ("log", "hmm_log_gap"), ("norm", "hmm_cadence_norm")]:
            F = HMM_CACHE[seed][tag]["F_all"]; res[name] = hmm_scores(F.loc[tr.index], F.loc[te.index], tr["y"].values)
        for name, p in res.items(): out.append({"model": name, "seed": seed, "auc": roc_auc_score(te["y"], p), "ap": average_precision_score(te["y"], p)})
    print("\n=== Relative target: AUC mean (std) over splits ===")
    print(pd.DataFrame(out).groupby("model")["auc"].agg(["mean", "std"]).sort_values("mean", ascending=False).round(3).to_string())
    if STATE is not None:
        print("\nShare returning within the relative horizon, per HMM tempo state (T4 is unreliable: its typical gap is close to the cap):")
        print(e.groupby(STATE.reindex(e.index), observed=True)["y"].agg(["mean", "size"]).reindex(STATE_ORDER).round(3).to_string())
if RUN_REL: safe("REL", part_rel)

def part_abs():
    banner("BLOCK 5b | censoring sensitivity: v2's rule (legacy) vs calendar eligibility, same models, same customer splits")
    frames = {"legacy (v2 rule)": ev_all.dropna(subset=["label_legacy"]).assign(label=lambda d: d["label_legacy"].astype(int)),
              "calendar (>=30d follow-up)": ev_all.dropna(subset=["label_calendar"]).assign(label=lambda d: d["label_calendar"].astype(int))}
    last = ev_all[ev_all["days_to_end"] < H].dropna(subset=["label_legacy"])
    log(f"ABS | the legacy rule kept {len(last)} rows ({len(last) / len(frames['legacy (v2 rule)']):.1%}) from the last {H} days; share returning there: {last['label_legacy'].mean():.3f}")
    rows = []
    for variant, d in frames.items():
        for seed, _, _ in SPLITS:
            tr, te = rows_of(d, SPLIT_CUSTS[seed][0]), rows_of(d, SPLIT_CUSTS[seed][1])
            res = {"persistence": -te["hist_mean_gap"].values,
                   "logreg_history": _lr().fit(tr[HIST_FEATS], tr["label"]).predict_proba(te[HIST_FEATS])[:, 1],
                   "lgbm_fixed_history": lgb.LGBMClassifier(random_state=seed, **LGB_FIXED).fit(tr[HIST_FEATS], tr["label"]).predict_proba(te[HIST_FEATS])[:, 1]}
            F = HMM_CACHE[seed]["raw"]["F_all"]; res["hmm_raw_gap"] = hmm_scores(F.loc[tr.index], F.loc[te.index], tr["label"].values)
            for name, p in res.items(): rows.append({"variant": variant, "model": name, "seed": seed, "auc": roc_auc_score(te["label"], p)})
    print(pd.DataFrame(rows).pivot_table(index="model", columns="variant", values="auc", aggfunc="mean").round(4).to_string())
if RUN_ABS: safe("ABS", part_abs)

def part_time():
    banner("BLOCK 5c | time split: train before (cutoff - 30d), test = 180 days after cutoff; %d cutoffs" % len(CUT_DATES))
    rows = []
    for cd in CUT_DATES:
        cut = pd.Timestamp(cd)
        tr = ev[ev["order_timestamp"] < cut - pd.Timedelta(days=30)]
        te = ev[(ev["order_timestamp"] >= cut) & (ev["order_timestamp"] < cut + pd.Timedelta(days=TEST_DAYS)) & (ev["days_to_end"] >= H)]
        if len(tr) < 200 or len(te) < 200 or te["label"].nunique() < 2:
            log(f"TIME | cutoff {cd}: not enough rows, skipped"); continue
        log(f"TIME | cutoff {cd} | train rows {len(tr)} | test rows {len(te)} | test base rate {te['label'].mean():.3f}")
        res = {"persistence": -te["hist_mean_gap"].values}
        for name, feats in [("logreg_history", HIST_FEATS), ("logreg_no_calendar", NO_CAL)]:
            res[name] = _lr().fit(tr[feats], tr["label"]).predict_proba(te[feats])[:, 1]
        for name, feats in [("lgbm_history", HIST_FEATS), ("lgbm_no_calendar", NO_CAL)]:
            res[name] = lgb.LGBMClassifier(random_state=0, **LGB_FIXED).fit(tr[feats], tr["label"]).predict_proba(te[feats])[:, 1]
        sc = StandardScaler(); Xtr = sc.fit_transform(tr[["gap"]].values); m = fit_hmm(Xtr, split_lengths(tr), seed=0, restarts=1)
        F_all = pd.DataFrame(forward_filter(m, sc.transform(ev_all[["gap"]].values), split_lengths(ev_all)), index=ev_all.index)   # causal filtering over full sequences
        res["hmm_raw_gap"] = hmm_scores(F_all.loc[tr.index], F_all.loc[te.index], tr["label"].values)
        for name, p in res.items(): rows.append({"cutoff": cd, "model": name, "auc": roc_auc_score(te["label"], p)})
    piv = pd.DataFrame(rows).pivot(index="model", columns="cutoff", values="auc")
    print("\n=== AUC per cutoff (one split each, no confidence intervals; HMM refit with 1 restart) ===\n", piv.round(3).to_string())
    print("\nLightGBM, all features minus no-calendar features:", (piv.loc["lgbm_history"] - piv.loc["lgbm_no_calendar"]).round(3).to_dict())
    print("Logistic regression, same comparison            :", (piv.loc["logreg_history"] - piv.loc["logreg_no_calendar"]).round(3).to_dict())
if RUN_TIME: safe("TIME", part_time)

# =====================================================================
# BLOCK 6: KPI LAYER (Omer's 10 KPIs as of each decision date, trailing 12 months) + forward outcomes
# =====================================================================
banner("BLOCK 6 | KPI layer")
KPI = None
def part_kpi():
    global KPI
    raw = sessions[["Customer ID", "session_group", "order_timestamp", "total_spend"]].rename(columns={"total_spend": "raw_spend"})   # NOT winsorised
    ps = rws.groupby(["Customer ID", "session_group"])["StockCode"].agg(lambda s: frozenset(s)).rename("codes").reset_index()
    ps["nprod"] = ps["codes"].map(len)                                                    # DISTINCT products per order (KPI 9)
    full = raw.merge(ps, on=["Customer ID", "session_group"], how="left")
    full = full[full["Customer ID"].isin(ev_all["Customer ID"].unique())].sort_values(["Customer ID", "order_timestamp"])
    fd = {}
    for cid, g_ in full.groupby("Customer ID", sort=False):
        fd[cid] = (g_["order_timestamp"].values.astype("datetime64[s]").astype("int64") / 86400.0, g_["raw_spend"].values,
                   g_["nprod"].values.astype(float), g_["codes"].values)
    cols = ["spend_12m", "aov_12m", "freq_12m", "med_gap_12m", "gap_var_12m", "gap_cv_12m", "ltv", "basket_distinct", "breadth_12m"]
    vals = np.full((len(ev_all), len(cols)), np.nan)
    tse = ev_all["order_timestamp"].values.astype("datetime64[s]").astype("int64") / 86400.0; cust = ev_all["Customer ID"].values
    for r in range(len(ev_all)):
        ts, sp, npd, cd = fd[cust[r]]; t = tse[r]
        j = np.searchsorted(ts, t); lo = np.searchsorted(ts, t - 365.0, side="right"); hi = j + 1
        n = hi - lo; spend = sp[lo:hi].sum(); gaps = np.diff(ts[lo:hi])
        vals[r, 0] = spend; vals[r, 1] = spend / n; vals[r, 2] = n
        if len(gaps) >= 1: vals[r, 3] = np.median(gaps)
        if len(gaps) >= 2: vals[r, 4] = np.var(gaps, ddof=1); vals[r, 5] = np.std(gaps, ddof=1) / max(np.mean(gaps), 1e-9)
        vals[r, 6] = sp[:hi].sum(); vals[r, 7] = npd[lo:hi].mean(); vals[r, 8] = len(frozenset().union(*cd[lo:hi]))
    k = pd.DataFrame(vals, columns=cols, index=ev_all.index)
    k["breadth_per_order"] = k["breadth_12m"] / k["freq_12m"]
    # forward outcomes: a row is used only if it has `h` days of data after it (calendar rule); NaN otherwise. KPI 6 'churn' cannot be
    # evaluated AT an order (the customer just ordered), so it is a forward outcome here.
    nxt, dte = ev_all["next_gap"], ev_all["days_to_end"]
    def outcome(h, no_order):
        back = nxt.notna() & (nxt <= h); y = (~back if no_order else back).astype(float)
        return y.where(dte >= h)
    hz = (CHURN_K * ev_all["hist_median_gap"]).clip(lower=14, upper=REL_CAP)
    k["return_30d"] = outcome(30.0, False); k["no_order_90d"] = outcome(90.0, True); k["churn_rel"] = outcome(hz, True)
    k["band"] = pd.cut(ev_all["n_orders"], [1, 3, 7, 15, 10_000], labels=["2-3 orders", "4-7", "8-15", "16+"])
    k["state"] = STATE
    sm = pd.concat([PRED[("rf_history_tuned", s)] for s, _, _ in SPLITS]).groupby(level=0).mean()
    k["score_q"] = pd.qcut(sm, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]).reindex(ev_all.index)
    KPI = k
    def fmt(s):
        s = s.dropna(); return "n/a" if len(s) == 0 else "%.1f [%.1f-%.1f]" % (s.median(), s.quantile(.25), s.quantile(.75))
    print("KPI cells show median [Q1-Q3]. KPIs derived from order gaps (freq, med_gap, gap_var, gap_cv) are partly circular for a gap-based HMM.")
    print("\n=== KPIs per HMM tempo state (rows per state:", k["state"].value_counts().to_dict(), ") ===")
    print(k.groupby("state")[cols + ["breadth_per_order"]].agg(fmt).reindex(STATE_ORDER).T.to_string())
    print("\n=== KPIs per score quartile (out-of-sample RF score; rows covered by at least one test set) ===")
    print(k.groupby("score_q", observed=True)[cols + ["breadth_per_order"]].agg(fmt).T.to_string())
    print("\n=== Forward outcomes per state (share; n = rows with enough follow-up) ===")
    t = pd.DataFrame({"return_30d": k.groupby("state")["return_30d"].mean(), "n ": k.groupby("state")["return_30d"].count(),
                      "no_order_90d": k.groupby("state")["no_order_90d"].mean(), "n  ": k.groupby("state")["no_order_90d"].count(),
                      "churn_rel": k.groupby("state")["churn_rel"].mean(), "n   ": k.groupby("state")["churn_rel"].count()}).reindex(STATE_ORDER)
    print(t.round(3).to_string())
    print("\n=== Forward outcomes per lifecycle band x state (share) ===")
    print(k.groupby(["band", "state"], observed=True)[["return_30d", "no_order_90d", "churn_rel"]].mean().round(2).to_string())
    print("\n=== Median KPIs per lifecycle band x state ===")
    print(k.groupby(["band", "state"], observed=True)[["spend_12m", "freq_12m", "ltv", "basket_distinct", "breadth_per_order"]].median().round(1).to_string())
    print("\nKPI 7 (repeat rate) is a population metric: share of customers with 2+ orders =", round(sessions_filtered.groupby("Customer ID").size().ge(2).mean(), 3),
          "(not defined per state). KPI 10 uses distinct product codes (UCI has no brand field). churn_rel = no order within %.0f x own median gap (14-%d days)." % (CHURN_K, REL_CAP))
if RUN_KPI: safe("KPI", part_kpi)

# =====================================================================
# BLOCK 7: COST, BOOTSTRAP, SUMMARY
# =====================================================================
banner("BLOCK 7 | cost, bootstrap, summary")
def part_cost():
    banner("BLOCK 7a | cost (split 1 only; this machine's CPU)")
    seed, tr_idx, te_idx = SPLITS[0]; tr, te = ev.loc[tr_idx], ev.loc[te_idx]; rows = []
    def timed(name, fit_fn, pred_fn, n_params):
        t0 = time.time(); obj = fit_fn(); tf = time.time() - t0
        t0 = time.time(); pred_fn(obj); ti = time.time() - t0
        rows.append({"model": name, "train_s": round(tf, 2), "infer_ms_per_1k_rows": round(ti * 1e6 / len(te), 2), "n_params": n_params})
    timed("logreg_history", lambda: _lr().fit(tr[HIST_FEATS], tr["label"]), lambda m: m.predict_proba(te[HIST_FEATS]), len(HIST_FEATS) + 1)
    bp, bp2 = BEST_PARAMS[("rf", seed)], BEST_PARAMS[("lgbm", seed)]
    timed("rf_history_tuned", lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(random_state=seed, n_jobs=-1)).set_params(**bp).fit(tr[HIST_FEATS], tr["label"]),
          lambda m: m.predict_proba(te[HIST_FEATS]), "see tree nodes")
    timed("lgbm_history_tuned", lambda: lgb.LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1).set_params(**bp2).fit(tr[HIST_FEATS], tr["label"]),
          lambda m: m.predict_proba(te[HIST_FEATS]), "see tree nodes")
    c = HMM_CACHE[seed]["raw"]
    rows.append({"model": f"hmm_raw_gap (restarts={CFG['hmm_restarts']})", "train_s": round(c["t_fit"], 2), "infer_ms_per_1k_rows": round(c["t_inf"] * 1e6 / c["n_inf"], 2), "n_params": 23})
    print(pd.DataFrame(rows).to_string(index=False))
    rf = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(random_state=seed, n_jobs=-1)).set_params(**bp).fit(tr[HIST_FEATS], tr["label"])
    lg = lgb.LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1).set_params(**bp2).fit(tr[HIST_FEATS], tr["label"])
    print("RF total tree nodes:", sum(e.tree_.node_count for e in rf[-1].estimators_), "| LightGBM total tree nodes:", len(lg.booster_.trees_to_dataframe()))
    print("HMM free parameters: 3 (start) + 12 (transitions) + 8 (4 means + 4 variances) = 23 | GRU (hidden 32, 6 inputs): 3,873 weights | BG/NBD: 4 | TabPFN: pre-trained, not fit")
    print("GRU time is in the progress log (training + inference per split). HMM training is a Python/EM loop; its forward filter is plain Python, so inference time is an upper bound.")
if RUN_COST: safe("COST", part_cost)

def bootstrap_table(ref="rf_history_tuned", B=None, rng_seed=0):
    B = CFG["boot_B"] if B is None else B; rng = np.random.default_rng(rng_seed)
    models = sorted({m for (m, s) in PRED if all((m, s2) in PRED for s2, _, _ in SPLITS)}); data = {}
    for s, _, _ in SPLITS:
        idx = PRED[(ref, s)].index; d = ev.loc[idx, ["Customer ID", "label"]]
        codes, uniq = pd.factorize(d["Customer ID"]); groups = [np.where(codes == k)[0] for k in range(len(uniq))]
        data[s] = (d["label"].values, {m: PRED[(m, s)].reindex(idx).values for m in models}, groups)
    auc_b = {m: [] for m in models}
    for b in range(B):
        per = {m: [] for m in models}
        for s, (y_all, P, groups) in data.items():
            sel = rng.integers(0, len(groups), len(groups)); pos = np.concatenate([groups[k] for k in sel]); y = y_all[pos]
            if y.min() == y.max(): continue
            for m in models: per[m].append(roc_auc_score(y, P[m][pos]))
        for m in models: auc_b[m].append(np.mean(per[m]))
    A = pd.DataFrame(auc_b); D = A.sub(A[ref], axis=0)
    out = pd.DataFrame({"auc": A.mean(), "auc_lo": A.quantile(.025), "auc_hi": A.quantile(.975),
                        f"diff_vs_{ref}": D.mean(), "diff_lo": D.quantile(.025), "diff_hi": D.quantile(.975)}).round(4)
    out["CI_excludes_0"] = ((out["diff_lo"] > 0) | (out["diff_hi"] < 0)) & (out.index != ref)
    return out.sort_values("auc", ascending=False)
BOOT = None
def part_boot():
    global BOOT
    banner("BLOCK 7b | bootstrap (B=%d, resampling test customers inside each split)" % CFG["boot_B"])
    BOOT = bootstrap_table(); print(BOOT.to_string())
    print("\nCaution: intervals reflect which customers are in the test sets, not re-training variance or the overlap between splits.")
if RUN_BOOT: safe("BOOT", part_boot)

banner("BLOCK 7c | summary")
res = pd.DataFrame(RESULTS)
summary = (res.groupby("model").agg(auc_mean=("auc", "mean"), auc_std=("auc", "std"), ap_mean=("ap", "mean"),
           logloss=("logloss", "mean"), acc=("acc@0.5", "mean"), n_splits=("seed", "nunique")).sort_values("auc_mean", ascending=False).round(3))
print("=== Overall (customer-level splits, mean over seeds; main target, CENSORING=%s) ===\n" % CENSORING, summary)
bands = pd.cut(ev["n_orders"], [1, 3, 7, 15, 10_000], labels=["2-3 orders", "4-7", "8-15", "16+"]); rows = []
for (name, seed), s in PRED.items():
    d = ev.loc[s.index, ["label"]].assign(p=s.values, band=bands.loc[s.index].values)
    for b, grp in d.groupby("band", observed=True):
        if grp["label"].nunique() == 2 and len(grp) >= 50: rows.append({"model": name, "band": b, "auc": roc_auc_score(grp["label"], grp["p"])})
print("\n=== AUC by lifecycle band (orders so far) ===\n", pd.DataFrame(rows).groupby(["model", "band"], observed=True)["auc"].mean().unstack().round(3))
print("\nrows per band:", bands.value_counts().sort_index().to_dict())
# =====================================================================
# BLOCK 8: FROZEN-DATE DESIGN ("the agent's question")
# Decision point = a fixed calendar date f. Rows: one per (customer with >= 2 orders before f, freeze date).
# Label y_h: an order in [f, f+h]. Every freeze date satisfies f + max(HORIZONS) <= end of data, so all horizons are observed.
# Train = train customers at all freeze dates, test = test customers (same customer splits as BLOCK 1).
# =====================================================================
import contextlib, io
from scipy.stats import norm
FZ_RES, FZ_PRED = [], {}; fz = None; bands_fz = None
def fz_score(name, seed, h, te, p, prob=True):
    y = te[f"y{h}"].values
    r = {"model": name, "seed": seed, "h": h, "auc": roc_auc_score(y, p), "ap": average_precision_score(y, p)}
    if prob: r["logloss"] = log_loss(y, np.clip(p, 1e-4, 1 - 1e-4))
    FZ_RES.append(r); FZ_PRED[(name, seed, h)] = pd.Series(np.asarray(p, float), index=te.index)

def fz_build():
    global fz, FZ_BASE, bands_fz
    banner("BLOCK 8 | frozen date: build rows")
    freezes = pd.date_range(FZ_FIRST, T_END - pd.Timedelta(days=max(HORIZONS)), freq="MS")
    FZ_BASE = ev_all.sort_values(["Customer ID", "order_timestamp"])
    pos_in_cust = FZ_BASE.groupby("Customer ID").cumcount(); parts = []
    for f in freezes:
        last = FZ_BASE[FZ_BASE["order_timestamp"] < f].groupby("Customer ID").tail(1)     # last order before f (n_orders >= 2 by construction)
        d = last[["Customer ID", "order_timestamp", "gap", "gap_lag1", "gap_lag2", "hist_mean_gap", "hist_median_gap", "n_orders",
                  "tenure_days", "clumpiness", "reorder_ratio", "next_gap"]].copy()
        d["src_idx"] = last.index; d["pos"] = pos_in_cust.loc[last.index].values; d["freeze"] = f
        d["elapsed"] = (f - d["order_timestamp"]).dt.total_seconds() / 86400; parts.append(d)
    z = pd.concat(parts, ignore_index=True)
    z["lapse"] = z["elapsed"] / z["hist_median_gap"].clip(lower=7)                       # the agent's rule: recency / max(median gap, 7)
    z["tenure_f"] = z["tenure_days"] + z["elapsed"]
    z["log_pace"] = np.log(z["hist_median_gap"].clip(lower=0.01))
    for h in HORIZONS: z[f"y{h}"] = (z["next_gap"].notna() & ((z["next_gap"] - z["elapsed"]) <= h)).astype(int)
    known = set().union(*[a | b for a, b in SPLIT_CUSTS.values()])
    z = z[z["Customer ID"].isin(known)].reset_index(drop=True)
    assert (z["next_gap"].isna() | (z["next_gap"] >= z["elapsed"] - 1e-9)).all(), "next order must be at or after the freeze date"
    assert (z["freeze"] + pd.Timedelta(days=max(HORIZONS)) <= T_END).all()
    fz = z; bands_fz = pd.cut(fz["n_orders"], [1, 3, 7, 15, 10_000], labels=["2-3", "4-7", "8-15", "16+"])
    log(f"freeze dates: {len(freezes)} ({freezes[0].date()} .. {freezes[-1].date()}) | rows {len(fz)} | customers {fz['Customer ID'].nunique()} | "
        "base rates: " + ", ".join(f"{h}d {fz[f'y{h}'].mean():.3f}" for h in HORIZONS))
    log(f"elapsed days median {fz['elapsed'].median():.0f} | lapse median {fz['lapse'].median():.2f} | share lapse >= 1.6 (agent shortlist): {(fz['lapse'] >= 1.6).mean():.3f} | "
        f"rows per band: {bands_fz.value_counts().sort_index().to_dict()}")

FZ_FEATS = ["elapsed", "lapse", "gap", "gap_lag1", "gap_lag2", "hist_mean_gap", "hist_median_gap", "n_orders", "tenure_f", "clumpiness", "reorder_ratio"]
FZ_NO_ELAPSED = ["gap", "gap_lag1", "gap_lag2", "hist_mean_gap", "hist_median_gap", "n_orders", "tenure_days", "clumpiness", "reorder_ratio"]
def fz_split(seed):
    tr_c, te_c = SPLIT_CUSTS[seed]; return fz[fz["Customer ID"].isin(tr_c)], fz[fz["Customer ID"].isin(te_c)]

# ---------- survival-aware HMM: P(order within h | silent s days) from the HMM's own gap distributions ----------
# Known limitation: the HMM is fit on COMPLETED gaps only (the open gap at the end of each history is not in the fit), so its
# gap distributions are biased towards short gaps. The dropout term is one way to absorb that; a censoring-aware HMM fit would be the proper fix.
def ordered_params(m, order):
    var = np.array([np.diag(c)[0] if np.ndim(c) == 2 else np.atleast_1d(c)[0] for c in m.covars_])
    return m.transmat_[np.ix_(order, order)], m.means_[order, 0], var[order]
def surv_predict(alpha, A, logS, s, horizons):
    """alpha: N x K state posterior at the last order. pi = alpha @ A = state of the next gap. Silence s re-weights pi by S_j(s)."""
    pi = alpha @ A; L0 = logS(s); logw = np.log(np.clip(pi, 1e-300, None)) + L0
    w = np.exp(logw - logsumexp(logw, axis=1, keepdims=True)); out = {"_logSmix": logsumexp(logw, axis=1)}
    for h in horizons: out[h] = (w * (1.0 - np.exp(np.clip(logS(s + h) - L0, None, 0.0)))).sum(1)
    return out
def logS_raw(mu_d, sd_d):              # normal gap in days, truncated at 0
    logZ = norm.logsf(-mu_d / sd_d); return lambda t: norm.logsf((np.asarray(t, float)[:, None] - mu_d) / sd_d) - logZ
def logS_log(mu_l, sd_l):              # log-normal gap
    return lambda t: norm.logsf((np.log(np.clip(np.asarray(t, float), 1e-2, None))[:, None] - mu_l) / sd_l)
def with_dropout(P, d, horizons):
    """One 'gone for good' probability d at the last order (as in BG/NBD): P(alive | silent s) = (1-d)S(s) / ((1-d)S(s) + d)."""
    if d <= 0: return {h: P[h] for h in horizons}
    alive = 1.0 / (1.0 + np.exp(-(np.log1p(-d) + P["_logSmix"] - np.log(d)))); return {h: alive * P[h] for h in horizons}
def fit_dropout(P, Y, horizons):
    grid = np.r_[0.0, np.geomspace(1e-3, 0.8, 300)]; best = (np.inf, 0.0)        # ~2% steps
    for d in grid:
        Q = with_dropout(P, d, horizons); ll = np.mean([log_loss(Y[h], np.clip(Q[h], 1e-4, 1 - 1e-4)) for h in horizons])
        if ll < best[0]: best = (ll, d)
    return best[1]
def hmm_dists(seed, tag):
    c = HMM_CACHE[seed][tag]; A_, mu, var = ordered_params(c["m"], c["order"]); m0, s0 = c["sc"].mean_[0], c["sc"].scale_[0]
    mu_x, sd_x = m0 + s0 * mu, s0 * np.sqrt(var)
    return c["F_all"], A_, (logS_raw(mu_x, sd_x) if tag == "raw" else logS_log(mu_x, sd_x)), mu_x, sd_x
FZ_DROPOUT = {}

def fz_classic():
    banner("BLOCK 8 | frozen date: classical models, naive and survival HMMs")
    for i, (seed, _, _) in enumerate(SPLITS, 1):
        tr, te = fz_split(seed); log(f"FZ | split {i}/{len(SPLITS)} (seed {seed})")
        for h in HORIZONS:
            yk = f"y{h}"
            fz_score("persistence (mean gap)", seed, h, te, -te["hist_mean_gap"].values, prob=False)
            fz_score("agent lapse rule", seed, h, te, -te["lapse"].values, prob=False)
            LP = ["lapse", "log_pace"]                     # the agent's number + the customer's pace, nothing else
            fz_score("logreg lapse + pace only", seed, h, te, _lr().fit(tr[LP], tr[yk]).predict_proba(te[LP])[:, 1])
            fz_score("logreg", seed, h, te, _lr().fit(tr[FZ_FEATS], tr[yk]).predict_proba(te[FZ_FEATS])[:, 1])
            fz_score("lgbm", seed, h, te, lgb.LGBMClassifier(random_state=seed, **LGB_FIXED).fit(tr[FZ_FEATS], tr[yk]).predict_proba(te[FZ_FEATS])[:, 1])
            fz_score("lgbm WITHOUT elapsed", seed, h, te, lgb.LGBMClassifier(random_state=seed, **LGB_FIXED).fit(tr[FZ_NO_ELAPSED], tr[yk]).predict_proba(te[FZ_NO_ELAPSED])[:, 1])
        for tag in ["raw", "log"]:
            if tag not in HMM_CACHE.get(seed, {}): continue
            F_all, A_, logS, mu_x, sd_x = hmm_dists(seed, tag); lab = f"{tag}-gap HMM"
            for h in HORIZONS:                     # naive: state at the last order -> return rate learned on train rows; ignores the silence
                fz_score(f"hmm naive ({lab})", seed, h, te, hmm_scores(F_all.loc[tr["src_idx"]].set_axis(tr.index), F_all.loc[te["src_idx"]].set_axis(te.index), tr[f"y{h}"].values))
            P = surv_predict(F_all.loc[te["src_idx"]].values, A_, logS, te["elapsed"].values, HORIZONS)
            for h in HORIZONS: fz_score(f"hmm survival ({lab})", seed, h, te, P[h])
            if tag == "log":                       # + dropout, one number chosen on TRAIN rows
                Ptr = surv_predict(F_all.loc[tr["src_idx"]].values, A_, logS, tr["elapsed"].values, HORIZONS)
                d = fit_dropout(Ptr, {h: tr[f"y{h}"].values for h in HORIZONS}, HORIZONS); FZ_DROPOUT[seed] = round(float(d), 4)
                Q = with_dropout(P, d, HORIZONS)
                for h in HORIZONS: fz_score("hmm survival + dropout (log-gap HMM)", seed, h, te, Q[h])
                log(f"   log-gap HMM state medians (days): {np.exp(mu_x).round(1)} | dropout d = {FZ_DROPOUT[seed]}")

def fz_bgnbd():
    from lifetimes import BetaGeoFitter
    banner("BLOCK 8 | frozen date: BG/NBD (one fit per freeze date, without test customers)")
    sf = sessions_filtered.sort_values(["Customer ID", "order_timestamp"])
    for i, (seed, _, _) in enumerate(SPLITS, 1):
        te_c = SPLIT_CUSTS[seed][1]; _, te = fz_split(seed); P = {h: pd.Series(np.nan, index=te.index) for h in HORIZONS}; prev = None; notes = []
        for f, te_f in te.groupby("freeze"):
            g_ = sf[sf["order_timestamp"] < f].groupby("Customer ID")["order_timestamp"]      # everyone with >= 1 order before f, incl. one-time buyers
            s = pd.DataFrame({"frequency": g_.size() - 1, "recency": (g_.max() - g_.min()).dt.total_seconds() / 86400, "T": (f - g_.min()).dt.total_seconds() / 86400})
            fit_s = s[~s.index.isin(te_c)]
            x = (te_f["n_orders"] - 1).values.astype(float); t_x = te_f["tenure_days"].values.astype(float); T = te_f["tenure_f"].values.astype(float)
            pred = lambda m: {h: np.asarray(m.conditional_expected_number_of_purchases_up_to_time(h, x, t_x, T), float) for h in HORIZONS}
            got = None
            for pen in [0.1, 1.0, 10.0]:
                try:
                    with contextlib.redirect_stdout(io.StringIO()): m = BetaGeoFitter(penalizer_coef=pen).fit(fit_s["frequency"], fit_s["recency"], fit_s["T"])
                    pr = pred(m)
                    if all(np.isfinite(v).all() for v in pr.values()): got = (m, pr, pen); break
                except Exception: pass
            if got is None:
                if prev is None: raise RuntimeError(f"BG/NBD failed at the first freeze date {f.date()}; set FZ_FIRST later")
                pr = pred(prev); notes.append(f"{f.date()}: previous fit")
            else:
                prev, pr = got[0], got[1]
                if got[2] != 0.1: notes.append(f"{f.date()}: penalizer {got[2]}")
            for h in HORIZONS: P[h].loc[te_f.index] = pr[h]
        for h in HORIZONS: fz_score("bgnbd", seed, h, te, P[h].values, prob=False)
        log(f"FZ | BG/NBD split {i}/{len(SPLITS)} (seed {seed}) done" + (f" | fallbacks: {notes}" if notes else ""))

def fz_gru():
    import torch, torch.nn as nn
    banner("BLOCK 8 | frozen date: GRU (order sequence + one silent step, one output per horizon)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    SEQ = ["log_gap", "log_norm_gap", "log_n_items", "log_spend", "reorder_ratio", "log_tenure"]
    seq_all = FZ_BASE[SEQ].fillna(0.0).values.astype(np.float32)
    start = FZ_BASE.groupby("Customer ID").cumcount().eq(0).values
    cust_start = {c: i for c, i in zip(FZ_BASE["Customer ID"].values[start], np.where(start)[0])}
    D, N, L = len(SEQ) + 1, len(fz), FZ_MAX_LEN
    Xraw = np.zeros((N, L, D), np.float32); lens = np.zeros(N, np.int64); is_order = np.zeros((N, L), bool)
    s0 = fz["Customer ID"].map(cust_start).values; pos = fz["pos"].values
    fin = np.column_stack([np.log(fz["elapsed"].clip(lower=0.01)), np.log((fz["elapsed"] / fz["hist_median_gap"]).clip(0.05, 20)),
                           np.zeros(N), np.zeros(N), np.zeros(N), np.log1p(fz["tenure_f"])]).astype(np.float32)
    for r in range(N):
        a = s0[r] + max(0, pos[r] + 1 - (L - 1)); b = s0[r] + pos[r] + 1; k = b - a
        Xraw[r, :k, :-1] = seq_all[a:b]; is_order[r, :k] = True; Xraw[r, k, :-1] = fin[r]; Xraw[r, k, -1] = 1.0; lens[r] = k + 1
    Y = fz[[f"y{h}" for h in HORIZONS]].values.astype(np.float32)
    class Net(nn.Module):
        def __init__(s, d_in, h=32, k=len(HORIZONS)):
            super().__init__(); s.gru = nn.GRU(d_in, h, batch_first=True); s.out = nn.Linear(h, k)
        def forward(s, x, ln): o, _ = s.gru(x); return s.out(o[torch.arange(len(ln), device=x.device), ln - 1])
    for i, (seed, _, _) in enumerate(SPLITS, 1):
        t0 = time.time(); tr_c, te_c = SPLIT_CUSTS[seed]
        tr_i = np.where(fz["Customer ID"].isin(tr_c).values)[0]; te_i = np.where(fz["Customer ID"].isin(te_c).values)[0]
        va_c = set(np.random.default_rng(seed).choice(np.array(sorted(tr_c)), int(0.15 * len(tr_c)), replace=False))
        va_m = fz["Customer ID"].iloc[tr_i].isin(va_c).values; va_i, tr2_i = tr_i[va_m], tr_i[~va_m]
        st = Xraw[tr2_i][is_order[tr2_i]][:, :-1]; mu, sd = st.mean(0), st.std(0) + 1e-6
        X = Xraw.copy(); X[..., :-1] = (X[..., :-1] - mu) / sd; X[np.arange(L)[None, :] >= lens[:, None]] = 0.0
        Tt = lambda a: torch.tensor(a, device=dev); Xt, Yt, Lt = Tt(X), Tt(Y), Tt(lens)
        lossf = nn.BCEWithLogitsLoss(); te = fz.iloc[te_i]
        for rpt in range(GRU_REPEATS):                       # same data and validation split, different initialisation and batch order
          sd_r = seed + 1000 * rpt
          torch.manual_seed(sd_r); net = Net(D).to(dev); opt = torch.optim.Adam(net.parameters(), lr=3e-3)
          best, best_state, wait = 1e9, None, 0
          for ep in range(30):
            net.train(); perm = Tt(np.random.default_rng(sd_r * 1000 + ep).permutation(tr2_i))
            for j in range(0, len(perm), 256):
                b = perm[j:j + 256]; l = lossf(net(Xt[b], Lt[b]), Yt[b]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval()
            with torch.no_grad(): vi = Tt(va_i); vl = lossf(net(Xt[vi], Lt[vi]), Yt[vi]).item()
            if vl < best - 1e-4: best, best_state, wait = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 4: break
          net.load_state_dict(best_state)
          with torch.no_grad(): P = torch.sigmoid(net(Xt[Tt(te_i)], Lt[Tt(te_i)])).cpu().numpy()
          name = "gru" if rpt == 0 else f"gru_rep{rpt}"
          for k, h in enumerate(HORIZONS): fz_score(name, seed, h, te, P[:, k])
          log(f"FZ | {name} split {i}/{len(SPLITS)} (seed {seed}) | epochs {ep + 1} | best val loss {best:.4f} | {time.time() - t0:.0f}s on {dev}")

def fz_tabpfn():
    from tabpfn import TabPFNClassifier
    banner("BLOCK 8 | frozen date: TabPFN")
    for seed, _, _ in SPLITS:
        tr, te = fz_split(seed); tr_s = tr.sample(n=min(len(tr), 10000), random_state=seed); imp = SimpleImputer(strategy="median").fit(tr_s[FZ_FEATS])
        for h in HORIZONS:
            clf = TabPFNClassifier(random_state=seed).fit(imp.transform(tr_s[FZ_FEATS]), tr_s[f"y{h}"])
            fz_score("tabpfn", seed, h, te, clf.predict_proba(imp.transform(te[FZ_FEATS]))[:, 1])

def fz_boot(h, ref="lgbm", B=None, rng_seed=0):
    """Customer-level bootstrap inside each split (a customer appears at several freeze dates: resample customers, not rows)."""
    B = FZ_BOOT_B if B is None else B; rng = np.random.default_rng(rng_seed)
    models = sorted({m for (m, s, hh) in FZ_PRED if hh == h and all((m, s2, h) in FZ_PRED for s2, _, _ in SPLITS)}); data = {}
    for s, _, _ in SPLITS:
        idx = FZ_PRED[(ref, s, h)].index; codes, uniq = pd.factorize(fz.loc[idx, "Customer ID"].values)
        order = np.argsort(codes, kind="stable"); bnd = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
        data[s] = (fz.loc[idx, f"y{h}"].values, {m: FZ_PRED[(m, s, h)].reindex(idx).values for m in models}, [order[bnd[k]:bnd[k + 1]] for k in range(len(uniq))])
    A = {m: [] for m in models}
    for _ in range(B):
        per = {m: [] for m in models}
        for s, (y_all, P, groups) in data.items():
            pos_ = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]); y = y_all[pos_]
            for m in models: per[m].append(roc_auc_score(y, P[m][pos_]))
        for m in models: A[m].append(np.mean(per[m]))
    A = pd.DataFrame(A); Dd = A.sub(A[ref], axis=0)
    out = pd.DataFrame({"auc": A.mean(), "lo": A.quantile(.025), "hi": A.quantile(.975), f"diff_vs_{ref}": Dd.mean(),
                        "d_lo": Dd.quantile(.025), "d_hi": Dd.quantile(.975)}).round(4)
    out["CI_excl_0"] = ((out["d_lo"] > 0) | (out["d_hi"] < 0)) & (out.index != ref)
    return out.sort_values("auc", ascending=False)

FZ_SUMMARY = None
def fz_report():
    global FZ_SUMMARY
    banner("BLOCK 8 | frozen date: results")
    R = pd.DataFrame(FZ_RES)
    FZ_SUMMARY = R.pivot_table(index="model", columns="h", values="auc", aggfunc="mean").sort_values(30, ascending=False)
    print("=== AUC per horizon (mean over customer splits) ===\n", FZ_SUMMARY.round(3).to_string())
    print("\n=== AUC std over splits ===\n", R.pivot_table(index="model", columns="h", values="auc", aggfunc="std").reindex(FZ_SUMMARY.index).round(3).to_string())
    print("\n=== Log-loss per horizon (probabilistic models) ===\n",
          R.dropna(subset=["logloss"]).pivot_table(index="model", columns="h", values="logloss", aggfunc="mean").sort_values(30).round(3).to_string())
    for h in [7, 30, 90]: print(f"\n=== Bootstrap h={h} (B={FZ_BOOT_B}, resampling test customers) ===\n", fz_boot(h).to_string())
    rows = []
    for (m, s, h), p in FZ_PRED.items():
        if h != 30: continue
        d = fz.loc[p.index, ["y30"]].assign(p=p.values, band=bands_fz.loc[p.index].values)
        for b, g_ in d.groupby("band", observed=True):
            if g_["y30"].nunique() == 2: rows.append({"model": m, "band": b, "auc": roc_auc_score(g_["y30"], g_["p"])})
    print("\n=== h=30, AUC by lifecycle band ===\n", pd.DataFrame(rows).groupby(["model", "band"], observed=True)["auc"].mean().unstack().round(3).to_string())
    s0 = SPLITS[0][0]
    for name in ["hmm survival + dropout (log-gap HMM)", "lgbm", "gru"]:
        if (name, s0, 30) in FZ_PRED:
            p = FZ_PRED[(name, s0, 30)]; y = fz.loc[p.index, "y30"]
            cal = pd.DataFrame({"pred": p, "obs": y}).groupby(pd.qcut(p.rank(method="first"), 10, labels=False)).mean().round(3)
            print(f"\nCalibration h=30, split 1, {name}: mean predicted vs observed per decile\n", cal.T.to_string())
    if FZ_DROPOUT: print("\nDropout d per split (log-gap HMM):", FZ_DROPOUT)


# ---------- BLOCK 8b (v4.1): frozen-date TIME split ----------
FZ_TIME = None
def fz_time_split():
    """Train on early freeze dates, test on later ones (all customers). Train labels end before the test period starts.
    Every model is fit only on information from before the test period: the HMM is refit on orders before FZ_TIME_TEST_FIRST,
    BG/NBD is fit at each test freeze date on history before that date."""
    global FZ_TIME
    banner("BLOCK 8b | frozen date: TIME split (train early freeze dates, test later ones)")
    tl, tf = pd.Timestamp(FZ_TIME_TRAIN_LAST), pd.Timestamp(FZ_TIME_TEST_FIRST)
    assert tl + pd.Timedelta(days=max(HORIZONS)) <= tf, "train labels would reach into the test period"
    tr, te = fz[fz["freeze"] <= tl], fz[fz["freeze"] >= tf]
    log(f"TIME-FZ | train freeze dates {tr['freeze'].min().date()}..{tr['freeze'].max().date()} ({len(tr)} rows) | "
        f"test {te['freeze'].min().date()}..{te['freeze'].max().date()} ({len(te)} rows) | test base rate 30d {te['y30'].mean():.3f}")
    # log-gap HMM refit on orders before the test period (1 restart), filtered causally over all rows
    pre = ev_all[ev_all["order_timestamp"] < tf]; sc = StandardScaler(); Xp = sc.fit_transform(pre[["log_gap"]].values)
    m = fit_hmm(Xp, split_lengths(pre), seed=0, restarts=1)
    F = forward_filter(m, sc.transform(ev_all[["log_gap"]].values), split_lengths(ev_all)); order = np.argsort(m.means_[:, 0])
    F_all = pd.DataFrame(F[:, order], index=ev_all.index); A_, mu, var = ordered_params(m, order)
    logS = logS_log(sc.mean_[0] + sc.scale_[0] * mu, sc.scale_[0] * np.sqrt(var))
    a_tr, a_te = F_all.loc[tr["src_idx"]].set_axis(tr.index), F_all.loc[te["src_idx"]].set_axis(te.index)
    P_te = surv_predict(a_te.values, A_, logS, te["elapsed"].values, HORIZONS)
    P_tr = surv_predict(a_tr.values, A_, logS, tr["elapsed"].values, HORIZONS)
    d = fit_dropout(P_tr, {h: tr[f"y{h}"].values for h in HORIZONS}, HORIZONS); Q_te = with_dropout(P_te, d, HORIZONS)
    # BG/NBD: one fit per test freeze date on everyone's history before that date
    from lifetimes import BetaGeoFitter
    sf = sessions_filtered.sort_values(["Customer ID", "order_timestamp"]); BG = {h: pd.Series(np.nan, index=te.index) for h in HORIZONS}
    for f, te_f in te.groupby("freeze"):
        g_ = sf[sf["order_timestamp"] < f].groupby("Customer ID")["order_timestamp"]
        s_ = pd.DataFrame({"frequency": g_.size() - 1, "recency": (g_.max() - g_.min()).dt.total_seconds() / 86400, "T": (f - g_.min()).dt.total_seconds() / 86400})
        x = (te_f["n_orders"] - 1).values.astype(float); t_x = te_f["tenure_days"].values.astype(float); T = te_f["tenure_f"].values.astype(float)
        pr = None
        for pen in [0.1, 1.0, 10.0]:
            try:
                with contextlib.redirect_stdout(io.StringIO()): mb = BetaGeoFitter(penalizer_coef=pen).fit(s_["frequency"], s_["recency"], s_["T"])
                cand = {h: np.asarray(mb.conditional_expected_number_of_purchases_up_to_time(h, x, t_x, T), float) for h in HORIZONS}
                if all(np.isfinite(v).all() for v in cand.values()): pr = cand; break
            except Exception: pass
        if pr is None: print(f"   BG/NBD failed at {f.date()} in the time split; bgnbd is left out of this table")
        else:
            for h in HORIZONS: BG[h].loc[te_f.index] = pr[h]
    rows = []
    LP = ["lapse", "log_pace"]
    for h in HORIZONS:
        yk = f"y{h}"; y = te[yk].values; res = {}
        res["persistence (mean gap)"] = (-te["hist_mean_gap"].values, False)
        res["agent lapse rule"] = (-te["lapse"].values, False)
        res["logreg lapse + pace only"] = (_lr().fit(tr[LP], tr[yk]).predict_proba(te[LP])[:, 1], True)
        res["logreg"] = (_lr().fit(tr[FZ_FEATS], tr[yk]).predict_proba(te[FZ_FEATS])[:, 1], True)
        res["lgbm"] = (lgb.LGBMClassifier(random_state=0, **LGB_FIXED).fit(tr[FZ_FEATS], tr[yk]).predict_proba(te[FZ_FEATS])[:, 1], True)
        res["lgbm WITHOUT elapsed"] = (lgb.LGBMClassifier(random_state=0, **LGB_FIXED).fit(tr[FZ_NO_ELAPSED], tr[yk]).predict_proba(te[FZ_NO_ELAPSED])[:, 1], True)
        res["hmm naive (log-gap HMM)"] = (hmm_scores(a_tr, a_te, tr[yk].values), True)
        res["hmm survival (log-gap HMM)"] = (P_te[h], True)
        res["hmm survival + dropout (log-gap HMM)"] = (Q_te[h], True)
        if BG[h].notna().all(): res["bgnbd"] = (BG[h].values, False)
        for name, (p, is_prob) in res.items():
            r = {"model": name, "h": h, "auc": roc_auc_score(y, p)}
            if is_prob: r["logloss"] = log_loss(y, np.clip(p, 1e-4, 1 - 1e-4))
            rows.append(r)
    FZ_TIME = pd.DataFrame(rows)
    print("=== TIME split, AUC per horizon (one split, no confidence intervals; HMM refit with 1 restart) ===\n",
          FZ_TIME.pivot(index="model", columns="h", values="auc").sort_values(30, ascending=False).round(3).to_string())
    print("\n=== TIME split, log-loss ===\n", FZ_TIME.dropna(subset=["logloss"]).pivot(index="model", columns="h", values="logloss").sort_values(30).round(3).to_string())
    print(f"dropout d (fit on train freeze dates): {round(float(d), 4)} | log-gap HMM state medians (days): {np.exp(sc.mean_[0] + sc.scale_[0] * mu).round(1)}")

if RUN_FROZEN:
    safe("FZ build", fz_build)
    if fz is not None:
        safe("FZ classic + HMMs", fz_classic)
        if RUN_BGNBD: safe("FZ BG/NBD", fz_bgnbd)
        if RUN_GRU: safe("FZ GRU", fz_gru)
        if RUN_TABPFN: safe("FZ TabPFN", fz_tabpfn)
        safe("FZ report", fz_report)
        if RUN_GRU: safe("GRU spread (frozen)", lambda: gru_spread(FZ_RES, ["h", "seed"]))
        if RUN_FZ_TIME: safe("FZ time split", fz_time_split)
else: log("BLOCK 8 skipped (RUN_FROZEN=False)")

# =====================================================================
# BLOCK 9: SAVE
# =====================================================================
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
try:
    res.to_csv(f"{OUT_DIR}/eval_v4_results.csv", index=False); summary.to_csv(f"{OUT_DIR}/eval_v4_summary.csv")
    if BOOT is not None: BOOT.to_csv(f"{OUT_DIR}/eval_v4_bootstrap.csv")
    if KPI is not None: KPI.to_csv(f"{OUT_DIR}/eval_v4_kpi_rows.csv")
    if FZ_RES: pd.DataFrame(FZ_RES).to_csv(f"{OUT_DIR}/eval_v4_frozen_results.csv", index=False)
    if FZ_SUMMARY is not None: FZ_SUMMARY.to_csv(f"{OUT_DIR}/eval_v4_frozen_summary.csv")
    if FZ_TIME is not None: FZ_TIME.to_csv(f"{OUT_DIR}/eval_v4_frozen_timesplit.csv", index=False)
    log(f"saved to {OUT_DIR}/eval_v4_*.csv")
except Exception as e: print("could not save csv:", e)
log("ALL DONE   (bootstrap_table() and fz_boot(h) can be called again after adding models)")