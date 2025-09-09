import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from scipy import stats
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# -------------------- Configuration --------------------
# File paths (update here if file names differ)
fn1 = "/mnt/data/dataset1 (1).csv"
fn2 = "/mnt/data/dataset2 (1).csv"

# Output folder (ensure writable)
out_dir = "/mnt/data"
os.makedirs(out_dir, exist_ok=True)

# -------------------- Helper functions --------------------
def load_csv_robust(path):
    """Load CSV trying default encoding then latin1. Return DataFrame or raise FileNotFoundError."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, encoding="latin1")
    return df

def find_col(df, candidates):
    """
    Find a column in df whose name matches one of the candidates.
    Matching logic:
      - exact case-insensitive match
      - token-based partial match (all tokens appear in a column name)
    Returns the actual column name if found, else None.
    """
    cols = {c.lower(): c for c in df.columns}
    # exact match
    for cand in candidates:
        lc = cand.lower()
        if lc in cols:
            return cols[lc]
    # token-based fuzzy match
    for cand in candidates:
        tokens = cand.lower().split()
        for c_lower, orig in cols.items():
            if all(tok in c_lower for tok in tokens):
                return orig
    return None

def month_to_season_label(month_int, hemisphere='unknown'):
    """
    Convert month integer to a generic season label.
    hemisphere param currently unused for precise seasons; we use generic named bins so the script
    does not assume hemisphere (the report uses seasons but may not specify hemisphere).
    """
    try:
        m = int(month_int)
    except Exception:
        return np.nan
    # simple 4-season partition to ensure consistent grouping
    if m in [12, 1, 2]:
        return "Season_DecJanFeb"
    elif m in [3, 4, 5]:
        return "Season_MarAprMay"
    elif m in [6, 7, 8]:
        return "Season_JunJulAug"
    elif m in [9, 10, 11]:
        return "Season_SepOctNov"
    else:
        return np.nan

def to_bool_flag(series):
    """
    Convert a series of mixed values (1/0, yes/no, True/False, 'risk') to numeric 1/0 with NaN for unknown.
    """
    def _map_val(x):
        if pd.isna(x):
            return np.nan
        s = str(x).strip().lower()
        if s in ('1','true','t','yes','y','risk','reward','r','ok','present'):
            return 1
        if s in ('0','false','f','no','n','none','absent'):
            return 0
        # numeric
        try:
            if float(s) == 1.0:
                return 1
            if float(s) == 0.0:
                return 0
        except Exception:
            pass
        return np.nan
    return series.map(_map_val)

# -------------------- Load datasets --------------------
print("Loading datasets...")
df1 = load_csv_robust(fn1)
df2 = load_csv_robust(fn2)
print(f"Loaded Dataset1 shape: {df1.shape}")
print(f"Loaded Dataset2 shape: {df2.shape}\n")

print("Dataset1 columns:", df1.columns.tolist())
print("Dataset2 columns:", df2.columns.tolist(), "\n")

# -------------------- Map likely columns (Dataset 1) --------------------
# Common candidate names (expand the list if your files use different labels)
d1_map = {
    'time_to_food': ["landing_to_food", "bat_landing_to_food", "time_to_food", "time_between_landing_and_food",
                     "time_to_feed", "landing_to_food_time", "bat_landing_to_food_minutes"],
    'risk': ["risk", "risk_flag", "rat_period_start...reward", "risk_event", "is_risk", "rat_period_start...reward"],
    'reward': ["reward", "reward_flag", "is_reward", "rat_period_start...reward"],
    'datetime': ["datetime", "date_time", "date", "start_time", "timestamp"],
    'month': ["month", "month_name"],
    'season': ["season"],
    'rat_minutes': ["rat_minutes", "rat_min", "rat_time", "rat_activity"],
    'food': ["food_availability", "food", "food_level", "food_score"],
    'habit': ["habit", "habit_type", "type_of_habit"]
}

# Discover columns
d1_cols_found = {}
for logical, candidates in d1_map.items():
    found = find_col(df1, candidates)
    d1_cols_found[logical] = found

print("Guessed Dataset1 column mapping:")
for k,v in d1_cols_found.items():
    print(f"  {k}: {v}")

# -------------------- Map likely columns (Dataset 2) --------------------
d2_map = {
    'landings': ["landings","bat_landing_number","bat_landing_number","bat_landing_count","bat_landing_no","bat_landing","bat_landing_number","bat_landing"],
    'food': ["food_availability","food","food_level","food_score","availability_of_food"],
    'rat_minutes': ["rat_minutes","rat_min","rat_activity"],
    'rat_arrival': ["rat_arrival_number","rat_arrival","rat_arrival_hours_after_sunset"],
    'datetime': ["datetime","date","time","night_date"],
    'month': ["month","month_name"],
    'season': ["season"]
}

d2_cols_found = {}
for logical, candidates in d2_map.items():
    found = find_col(df2, candidates)
    d2_cols_found[logical] = found

print("\nGuessed Dataset2 column mapping:")
for k,v in d2_cols_found.items():
    print(f"  {k}: {v}")

# -------------------- Standardize and clean Dataset 1 --------------------
df1c = df1.copy()

# Parse datetime if available
if d1_cols_found['datetime'] and d1_cols_found['datetime'] in df1c.columns:
    try:
        df1c['_parsed_datetime'] = pd.to_datetime(df1c[d1_cols_found['datetime']], errors='coerce')
    except Exception:
        df1c['_parsed_datetime'] = pd.to_datetime(df1c[d1_cols_found['datetime']], dayfirst=True, errors='coerce')
else:
    df1c['_parsed_datetime'] = pd.NaT

# Month & month_name
if df1c['_parsed_datetime'].notna().any():
    df1c['month'] = df1c['_parsed_datetime'].dt.month
    df1c['month_name'] = df1c['_parsed_datetime'].dt.month_name()
else:
    if d1_cols_found['month'] and d1_cols_found['month'] in df1c.columns:
        # try to coerce numeric month or map names
        df1c['month'] = pd.to_numeric(df1c[d1_cols_found['month']], errors='coerce')
        df1c['month_name'] = df1c[d1_cols_found['month']].astype(str)
    else:
        df1c['month'] = pd.NA
        df1c['month_name'] = pd.NA

# Season
if d1_cols_found['season'] and d1_cols_found['season'] in df1c.columns:
    df1c['season'] = df1c[d1_cols_found['season']]
else:
    df1c['season'] = df1c['month'].apply(lambda x: month_to_season_label(x) if pd.notna(x) else np.nan)

# time_to_food numeric
if d1_cols_found['time_to_food'] and d1_cols_found['time_to_food'] in df1c.columns:
    df1c['time_to_food'] = pd.to_numeric(df1c[d1_cols_found['time_to_food']], errors='coerce')
else:
    # attempt to find any column with tokens 'landing' and 'food' or 'landing_to_food'
    fallback = None
    for c in df1c.columns:
        lc = c.lower()
        if ('landing' in lc and 'food' in lc) or ('landing_to_food' in lc) or ('bat_landing' in lc and 'food' in lc):
            fallback = c
            break
    if fallback:
        df1c['time_to_food'] = pd.to_numeric(df1c[fallback], errors='coerce')
    else:
        df1c['time_to_food'] = np.nan

# risk_flag and reward_flag
if d1_cols_found['risk'] and d1_cols_found['risk'] in df1c.columns:
    df1c['risk_flag'] = to_bool_flag(df1c[d1_cols_found['risk']])
else:
    # try to find columns with name including 'risk'
    poss = [c for c in df1c.columns if 'risk' in c.lower() or 'danger' in c.lower()]
    df1c['risk_flag'] = to_bool_flag(df1c[poss[0]]) if poss else np.nan

if d1_cols_found['reward'] and d1_cols_found['reward'] in df1c.columns:
    df1c['reward_flag'] = to_bool_flag(df1c[d1_cols_found['reward']])
else:
    poss = [c for c in df1c.columns if 'reward' in c.lower() or 'return' in c.lower()]
    df1c['reward_flag'] = to_bool_flag(df1c[poss[0]]) if poss else np.nan

# rat_minutes
if d1_cols_found['rat_minutes'] and d1_cols_found['rat_minutes'] in df1c.columns:
    df1c['rat_minutes'] = pd.to_numeric(df1c[d1_cols_found['rat_minutes']], errors='coerce')
else:
    poss = [c for c in df1c.columns if 'rat' in c.lower() and ('min' in c.lower() or 'minute' in c.lower() or 'time' in c.lower())]
    df1c['rat_minutes'] = pd.to_numeric(df1c[poss[0]], errors='coerce') if poss else np.nan

# food availability in dataset1 (if present)
if d1_cols_found['food'] and d1_cols_found['food'] in df1c.columns:
    df1c['food_availability'] = pd.to_numeric(df1c[d1_cols_found['food']], errors='coerce')
else:
    poss = [c for c in df1c.columns if 'food' in c.lower() or 'availability' in c.lower()]
    df1c['food_availability'] = pd.to_numeric(df1c[poss[0]], errors='coerce') if poss else np.nan

# habit - keep as is if present
if d1_cols_found['habit'] and d1_cols_found['habit'] in df1c.columns:
    df1c['habit'] = df1c[d1_cols_found['habit']]
else:
    df1c['habit'] = np.nan

# Save a cleaned copy for downstream
dataset1_clean = df1c.copy()
print("\nDataset1 cleaning complete. Preview:")
print(dataset1_clean.head().to_string(index=False))

# -------------------- Standardize and clean Dataset 2 --------------------
df2c = df2.copy()

# Parse datetime if available
if d2_cols_found['datetime'] and d2_cols_found['datetime'] in df2c.columns:
    try:
        df2c['_parsed_datetime'] = pd.to_datetime(df2c[d2_cols_found['datetime']], errors='coerce')
    except Exception:
        df2c['_parsed_datetime'] = pd.to_datetime(df2c[d2_cols_found['datetime']], dayfirst=True, errors='coerce')
else:
    df2c['_parsed_datetime'] = pd.NaT

# month & month_name
if df2c['_parsed_datetime'].notna().any():
    df2c['month'] = df2c['_parsed_datetime'].dt.month
    df2c['month_name'] = df2c['_parsed_datetime'].dt.month_name()
else:
    if d2_cols_found['month'] and d2_cols_found['month'] in df2c.columns:
        df2c['month'] = pd.to_numeric(df2c[d2_cols_found['month']], errors='coerce')
        df2c['month_name'] = df2c[d2_cols_found['month']].astype(str)
    else:
        df2c['month'] = np.nan
        df2c['month_name'] = np.nan

# season
if d2_cols_found['season'] and d2_cols_found['season'] in df2c.columns:
    df2c['season'] = df2c[d2_cols_found['season']]
else:
    df2c['season'] = df2c['month'].apply(lambda x: month_to_season_label(x) if pd.notna(x) else np.nan)

# landings
if d2_cols_found['landings'] and d2_cols_found['landings'] in df2c.columns:
    df2c['landings'] = pd.to_numeric(df2c[d2_cols_found['landings']], errors='coerce')
else:
    poss = [c for c in df2c.columns if 'landing' in c.lower() or 'bat_landing' in c.lower()]
    df2c['landings'] = pd.to_numeric(df2c[poss[0]], errors='coerce') if poss else np.nan

# food availability
if d2_cols_found['food'] and d2_cols_found['food'] in df2c.columns:
    df2c['food_availability'] = pd.to_numeric(df2c[d2_cols_found['food']], errors='coerce')
else:
    poss = [c for c in df2c.columns if 'food' in c.lower() or 'availability' in c.lower()]
    df2c['food_availability'] = pd.to_numeric(df2c[poss[0]], errors='coerce') if poss else np.nan

# rat_minutes
if d2_cols_found['rat_minutes'] and d2_cols_found['rat_minutes'] in df2c.columns:
    df2c['rat_minutes'] = pd.to_numeric(df2c[d2_cols_found['rat_minutes']], errors='coerce')
else:
    poss = [c for c in df2c.columns if 'rat' in c.lower() and ('min' in c.lower() or 'minute' in c.lower() or 'activity' in c.lower())]
    df2c['rat_minutes'] = pd.to_numeric(df2c[poss[0]], errors='coerce') if poss else np.nan

# rat_arrival (if present) - keep as numeric
if d2_cols_found['rat_arrival'] and d2_cols_found['rat_arrival'] in df2c.columns:
    df2c['rat_arrival'] = pd.to_numeric(df2c[d2_cols_found['rat_arrival']], errors='coerce')
else:
    df2c['rat_arrival'] = np.nan

dataset2_clean = df2c.copy()
print("\nDataset2 cleaning complete. Preview:")
print(dataset2_clean.head().to_string(index=False))

# -------------------- Descriptive summaries --------------------
print("
--- Descriptive summaries ---")

print(f"Dataset1 rows: {dataset1_clean.shape[0]}")
if 'time_to_food' in dataset1_clean.columns:
    print("Dataset1 mean time_to_food:", dataset1_clean['time_to_food'].mean(skipna=True))
else:
    print("Dataset1: time_to_food not found")

if 'risk_flag' in dataset1_clean.columns:
    n_risk = dataset1_clean['risk_flag'].dropna().shape[0]
    if n_risk > 0:
        print("Dataset1 proportion risk:", dataset1_clean['risk_flag'].mean(skipna=True))
    else:
        print("Dataset1 risk_flag present but all values missing")
else:
    print("Dataset1: risk_flag not found")

if 'reward_flag' in dataset1_clean.columns:
    n_reward = dataset1_clean['reward_flag'].dropna().shape[0]
    if n_reward > 0:
        print("Dataset1 proportion reward:", dataset1_clean['reward_flag'].mean(skipna=True))
    else:
        print("Dataset1 reward_flag present but all values missing")
else:
    print("Dataset1: reward_flag not found")

print(f"
Dataset2 rows: {dataset2_clean.shape[0]}")
if 'landings' in dataset2_clean.columns:
    print("Dataset2 mean landings:", dataset2_clean['landings'].mean(skipna=True))
else:
    print("Dataset2: landings not found")

# -------------------- Monthly summaries --------------------
print("
--- Monthly summaries (Dataset1) ---")
if dataset1_clean['month'].notna().any():
    d1_monthly = dataset1_clean.groupby('month').agg(
        n_events = ('time_to_food', 'count'),
        mean_time_to_food = ('time_to_food', 'mean'),
        prop_risk = ('risk_flag', lambda x: np.nan if x.dropna().size == 0 else x.mean()),
        prop_reward = ('reward_flag', lambda x: np.nan if x.dropna().size == 0 else x.mean())
    ).reset_index().sort_values('month')
    print(d1_monthly.to_string(index=False))
    d1_monthly.to_csv(os.path.join(out_dir, "dataset1_monthly_summary.csv"), index=False)
else:
    print("No month data in dataset1; skipping monthly summary.")

print("
--- Monthly summaries (Dataset2) ---")
if dataset2_clean['month'].notna().any():
    d2_monthly = dataset2_clean.groupby('month').agg(
        n_intervals = ('landings', 'count'),
        mean_landings = ('landings', 'mean'),
        mean_food = ('food_availability', 'mean'),
        mean_rat_minutes = ('rat_minutes','mean')
    ).reset_index().sort_values('month')
    print(d2_monthly.to_string(index=False))
    d2_monthly.to_csv(os.path.join(out_dir, "dataset2_monthly_summary.csv"), index=False)
else:
    print("No month data in dataset2; skipping monthly summary.")

# -------------------- Inference: time_to_food vs risk (t-test) --------------------
print("
--- t-test: time_to_food by risk_flag (Dataset1) ---")
if 'time_to_food' in dataset1_clean.columns and 'risk_flag' in dataset1_clean.columns:
    group_risk = dataset1_clean.loc[dataset1_clean['risk_flag']==1,'time_to_food'].dropna()
    group_no_risk = dataset1_clean.loc[dataset1_clean['risk_flag']==0,'time_to_food'].dropna()
    if len(group_risk) >= 2 and len(group_no_risk) >= 2:
        t_res = stats.ttest_ind(group_risk, group_no_risk, equal_var=False, nan_policy='omit')
        print("n_risk:", len(group_risk), "n_no_risk:", len(group_no_risk))
        print("T-statistic:", t_res.statistic, "p-value:", t_res.pvalue)
    else:
        print("Not enough non-missing paired data for t-test (need at least 2 observations per group).")
else:
    print("time_to_food or risk_flag not available in dataset1; skipping t-test.")

# -------------------- Chi-square: risk/reward distribution across seasons --------------------
print("
--- Chi-square: season x (Risk/Reward/Neither/Both) (Dataset1) ---")
if 'season' in dataset1_clean.columns and 'risk_flag' in dataset1_clean.columns and 'reward_flag' in dataset1_clean.columns:
    def categorize(r):
        r_risk = 1 if r.get('risk_flag') == 1 else 0
        r_reward = 1 if r.get('reward_flag') == 1 else 0
        if r_risk and r_reward:
            return "Both"
        if r_risk:
            return "Risk"
        if r_reward:
            return "Reward"
        return "Neither"
    df_tmp = dataset1_clean.copy()
    df_tmp['risk_or_reward'] = df_tmp.apply(categorize, axis=1)
    contingency = pd.crosstab(df_tmp['season'], df_tmp['risk_or_reward']).fillna(0)
    print("Contingency table:
", contingency.to_string())
    try:
        chi2, p, dof, expected = stats.chi2_contingency(contingency.values)
        print(f"Chi-square statistic: {chi2:.4f}, p-value: {p:.6f}, dof: {dof}")
        # Save contingency to CSV
        contingency.to_csv(os.path.join(out_dir, "dataset1_season_risk_reward_contingency.csv"))
    except Exception as e:
        print("Chi-square test failed:", e)
else:
    print("Insufficient columns for chi-square test (need season, risk_flag, reward_flag).")

# -------------------- Correlations (Dataset2) --------------------
print("
--- Pearson correlations (Dataset2) ---")
corr_results = []
if 'landings' in dataset2_clean.columns and 'food_availability' in dataset2_clean.columns:
    tmp = dataset2_clean[['landings','food_availability']].dropna()
    if len(tmp) > 1:
        r, p = stats.pearsonr(tmp['landings'], tmp['food_availability'])
        corr_results.append({'metric':'landings_vs_food','r':r,'p':p,'n':len(tmp)})
        print("landings vs food: r={:.4f}, p={:.6f}, n={}".format(r,p,len(tmp)))
    else:
        print("Not enough paired observations for landings vs food correlation.")
else:
    print("landings or food_availability missing in dataset2; skipping that correlation.")

if 'landings' in dataset2_clean.columns and 'rat_minutes' in dataset2_clean.columns:
    tmp2 = dataset2_clean[['landings','rat_minutes']].dropna()
    if len(tmp2) > 1:
        r2, p2 = stats.pearsonr(tmp2['landings'], tmp2['rat_minutes'])
        corr_results.append({'metric':'landings_vs_rat_minutes','r':r2,'p':p2,'n':len(tmp2)})
        print("landings vs rat_minutes: r={:.4f}, p={:.6f}, n={}".format(r2,p2,len(tmp2)))
    else:
        print("Not enough paired observations for landings vs rat_minutes correlation.")
else:
    print("landings or rat_minutes missing in dataset2; skipping that correlation.")

# Save correlations
if corr_results:
    corr_df = pd.DataFrame(corr_results)
    corr_df.to_csv(os.path.join(out_dir, "dataset2_correlations.csv"), index=False)

# -------------------- Cross-dataset merge (monthly) --------------------
print("
--- Cross-dataset monthly merge ---")
if 'month' in dataset1_clean.columns and 'month' in dataset2_clean.columns and dataset1_clean['month'].notna().any() and dataset2_clean['month'].notna().any():
    # Build simple monthly aggregations from dataset1 and dataset2
    d1_monthly_simple = dataset1_clean.groupby('month').agg(
        mean_time_to_food = ('time_to_food','mean'),
        prop_risk = ('risk_flag', lambda x: np.nan if x.dropna().size==0 else x.mean()),
        prop_reward = ('reward_flag', lambda x: np.nan if x.dropna().size==0 else x.mean())
    ).reset_index().sort_values('month')
    if 'd2_monthly' in locals():
        merged_monthly = pd.merge(d2_monthly, d1_monthly_simple, on='month', how='outer', sort=True)
    else:
        merged_monthly = pd.merge(dataset2_clean.groupby('month').agg(mean_landings=('landings','mean')).reset_index(),
                                  d1_monthly_simple, on='month', how='outer', sort=True)
    print(merged_monthly.to_string(index=False))
    merged_monthly.to_csv(os.path.join(out_dir, "merged_monthly_summary.csv"), index=False)
else:
    print("Insufficient month info in one or both data sets to produce merged monthly summary.")

# -------------------- Plots --------------------
print("
--- Creating plots ---")
plot_files = []

# Plot 1: Dataset2 mean landings by month (line)
if 'd2_monthly' in locals() and not d2_monthly.empty:
    plt.figure(figsize=(8,5))
    plt.plot(d2_monthly['month'], d2_monthly['mean_landings'], marker='o')
    plt.title("Mean landings by month (Dataset2)")
    plt.xlabel("Month (number)")
    plt.ylabel("Mean landings")
    plt.grid(True)
    fpath = os.path.join(out_dir, "plot_dataset2_mean_landings_by_month.png")
    plt.savefig(fpath, bbox_inches='tight')
    plt.close()
    plot_files.append(fpath)
    print("Saved:", fpath)

# Plot 2: Dataset1 mean time_to_food by month (line)
if 'd1_monthly' in locals() and not d1_monthly.empty:
    plt.figure(figsize=(8,5))
    plt.plot(d1_monthly['month'], d1_monthly['mean_time_to_food'], marker='o')
    plt.title("Mean landing-to-food time by month (Dataset1)")
    plt.xlabel("Month (number)")
    plt.ylabel("Mean time to food")
    plt.grid(True)
    fpath = os.path.join(out_dir, "plot_dataset1_mean_time_to_food_by_month.png")
    plt.savefig(fpath, bbox_inches='tight')
    plt.close()
    plot_files.append(fpath)
    print("Saved:", fpath)

# Plot 3: Scatter - landings vs rat_minutes
if 'landings' in dataset2_clean.columns and 'rat_minutes' in dataset2_clean.columns:
    tmp = dataset2_clean[['landings','rat_minutes']].dropna()
    if len(tmp) > 1:
        plt.figure(figsize=(6,6))
        plt.scatter(tmp['rat_minutes'], tmp['landings'])
        # regression line
        m,b = np.polyfit(tmp['rat_minutes'], tmp['landings'], 1)
        xs = np.array([tmp['rat_minutes'].min(), tmp['rat_minutes'].max()])
        plt.plot(xs, m*xs + b)
        plt.xlabel("Rat minutes")
        plt.ylabel("Landings")
        plt.title("Landings vs Rat minutes (Dataset2)")
        fpath = os.path.join(out_dir, "plot_landings_vs_rat_minutes.png")
        plt.savefig(fpath, bbox_inches='tight')
        plt.close()
        plot_files.append(fpath)
        print("Saved:", fpath)

# Plot 4: Scatter - landings vs food_availability
if 'landings' in dataset2_clean.columns and 'food_availability' in dataset2_clean.columns:
    tmp2 = dataset2_clean[['landings','food_availability']].dropna()
    if len(tmp2) > 1:
        plt.figure(figsize=(6,6))
        plt.scatter(tmp2['food_availability'], tmp2['landings'])
        m2,b2 = np.polyfit(tmp2['food_availability'], tmp2['landings'], 1)
        xs2 = np.array([tmp2['food_availability'].min(), tmp2['food_availability'].max()])
        plt.plot(xs2, m2*xs2 + b2)
        plt.xlabel("Food availability")
        plt.ylabel("Landings")
        plt.title("Landings vs Food availability (Dataset2)")
        fpath = os.path.join(out_dir, "plot_landings_vs_food.png")
        plt.savefig(fpath, bbox_inches='tight')
        plt.close()
        plot_files.append(fpath)
        print("Saved:", fpath)

print("
Plots saved:")
for p in plot_files:
    print(" -", p)

# -------------------- Final saved summary list --------------------
print("
--- Files written to", out_dir, "---")
expected_outputs = [
    "dataset1_monthly_summary.csv",
    "dataset2_monthly_summary.csv",
    "dataset1_season_risk_reward_contingency.csv",
    "dataset2_correlations.csv",
    "merged_monthly_summary.csv",
    "plot_dataset2_mean_landings_by_month.png",
    "plot_dataset1_mean_time_to_food_by_month.png",
    "plot_landings_vs_rat_minutes.png",
    "plot_landings_vs_food.png",
]
for fn in expected_outputs:
    path = os.path.join(out_dir, fn)
    if os.path.exists(path):
        print("  -", path)
    else:
        print("  - (not created) ", path)

print(f"Dataset1 rows: {dataset1_clean.shape[0]}")
if 'time_to_food' in dataset1_clean.columns:
    print("Dataset1 mean time_to_food:", dataset1_clean['time_to_food'].mean(skipna=True))
else:
    print("Dataset1: time_to_food not found")

if 'risk_flag' in dataset1_clean.columns:
    if dataset1_clean['risk_flag'].notna().any():
        print("Dataset1 proportion risk:", dataset1_clean['risk_flag'].mean(skipna=True))

if 'reward_flag' in dataset1_clean.columns:
    if dataset1_clean['reward_flag'].notna().any():
        print("Dataset1 proportion reward:", dataset1_clean['reward_flag'].mean(skipna=True))

print(f"\nDataset2 rows: {dataset2_clean.shape[0]}")
if 'landings' in dataset2_clean.columns:
    print("Dataset2 mean landings:", dataset2_clean['landings'].mean(skipna=True))

# -------------------- Monthly summaries --------------------
print("\n--- Monthly summaries (Dataset1) ---")
if dataset1_clean['month'].notna().any():
    d1_monthly = dataset1_clean.groupby('month').agg(
        n_events=('time_to_food', 'count'),
        mean_time_to_food=('time_to_food', 'mean'),
        prop_risk=('risk_flag', lambda x: np.nan if x.dropna().size == 0 else x.mean()),
        prop_reward=('reward_flag', lambda x: np.nan if x.dropna().size == 0 else x.mean())
    ).reset_index()
    print(d1_monthly)
    d1_monthly.to_csv(os.path.join(out_dir, "dataset1_monthly_summary.csv"), index=False)

print("\n--- Monthly summaries (Dataset2) ---")
if dataset2_clean['month'].notna().any():
    d2_monthly = dataset2_clean.groupby('month').agg(
        n_intervals=('landings', 'count'),
        mean_landings=('landings', 'mean'),
        mean_food=('food_availability', 'mean'),
        mean_rat_minutes=('rat_minutes', 'mean')
    ).reset_index()
    print(d2_monthly)
    d2_monthly.to_csv(os.path.join(out_dir, "dataset2_monthly_summary.csv"), index=False)

# -------------------- t-test (Dataset1) --------------------
print("\n--- t-test: time_to_food by risk_flag (Dataset1) ---")
if 'time_to_food' in dataset1_clean and 'risk_flag' in dataset1_clean:
    risk = dataset1_clean.loc[dataset1_clean['risk_flag']==1,'time_to_food'].dropna()
    no_risk = dataset1_clean.loc[dataset1_clean['risk_flag']==0,'time_to_food'].dropna()
    if len(risk) > 1 and len(no_risk) > 1:
        t_res = stats.ttest_ind(risk, no_risk, equal_var=False)
        print("t-statistic:", t_res.statistic, "p-value:", t_res.pvalue)

# -------------------- Chi-square test (Dataset1) --------------------
print("\n--- Chi-square: season x risk/reward (Dataset1) ---")
if 'season' in dataset1_clean and 'risk_flag' in dataset1_clean and 'reward_flag' in dataset1_clean:
    def classify(r):
        if r['risk_flag'] == 1 and r['reward_flag'] == 1:
            return 'Both'
        if r['risk_flag'] == 1:
            return 'Risk'
        if r['reward_flag'] == 1:
            return 'Reward'
        return 'Neither'
    dataset1_clean['risk_reward'] = dataset1_clean.apply(classify, axis=1)
    contingency = pd.crosstab(dataset1_clean['season'], dataset1_clean['risk_reward'])
    print(contingency)
    chi2, p, dof, exp = stats.chi2_contingency(contingency)
    print("Chi-square:", chi2, "p-value:", p)
    contingency.to_csv(os.path.join(out_dir, "dataset1_season_risk_reward_contingency.csv"))

# -------------------- Correlations (Dataset2) --------------------
print("\n--- Correlations (Dataset2) ---")
corrs = []
if 'landings' in dataset2_clean and 'food_availability' in dataset2_clean:
    tmp = dataset2_clean[['landings','food_availability']].dropna()
    if len(tmp) > 1:
        r, p = stats.pearsonr(tmp['landings'], tmp['food_availability'])
        corrs.append({'metric':'landings_vs_food','r':r,'p':p})

if 'landings' in dataset2_clean and 'rat_minutes' in dataset2_clean:
    tmp = dataset2_clean[['landings','rat_minutes']].dropna()
    if len(tmp) > 1:
        r, p = stats.pearsonr(tmp['landings'], tmp['rat_minutes'])
        corrs.append({'metric':'landings_vs_rat_minutes','r':r,'p':p})

if corrs:
    pd.DataFrame(corrs).to_csv(os.path.join(out_dir, "dataset2_correlations.csv"), index=False)

# -------------------- Merge monthly summaries --------------------
if 'd1_monthly' in locals() and 'd2_monthly' in locals():
    merged = pd.merge(d1_monthly, d2_monthly, on='month', how='outer')
    print("\n--- Merged monthly summary ---")
    print(merged)
    merged.to_csv(os.path.join(out_dir, "merged_monthly_summary.csv"), index=False)

# -------------------- Plots --------------------
print("\n--- Creating plots ---")
if 'd1_monthly' in locals():
    plt.plot(d1_monthly['month'], d1_monthly['mean_time_to_food'], marker='o')
    plt.title("Mean time_to_food by month (Dataset1)")
    plt.savefig(os.path.join(out_dir, "plot_dataset1_mean_time_to_food_by_month.png"))
    plt.close()

if 'd2_monthly' in locals():
    plt.plot(d2_monthly['month'], d2_monthly['mean_landings'], marker='o')
    plt.title("Mean landings by month (Dataset2)")
    plt.savefig(os.path.join(out_dir, "plot_dataset2_mean_landings_by_month.png"))
    plt.close()

print("\nAll outputs saved in:", out_dir)
