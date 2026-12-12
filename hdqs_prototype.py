"""HDQS reference prototype: synthetic multi-payer benchmark, baselines B1-B5, HDQS, ablation.
Author: Prashant Sharma. Requires numpy, pandas. Run: python hdqs_prototype.py
"""
import numpy as np, pandas as pd, time, os

PAYERS = np.array(['MCD', 'MA', 'ACA', 'COM'])
PAYER_P = [.40, .25, .15, .20]
BASE_COST = {'MCD': 120, 'MA': 180, 'ACA': 150, 'COM': 220}
CATS = ['structural', 'referential', 'temporal', 'financial', 'duplicate', 'payer', 'drift', 'retro_legit']

# ---------------- Synthetic dataset ----------------
def generate(seed, prev, M=10000, C=100000):
    rng = np.random.default_rng(seed)
    mem_payer = rng.choice(PAYERS, M, p=PAYER_P)
    es = rng.integers(0, 90, M); ee = rng.integers(270, 366, M)          # eligibility valid-time (day of year)
    mid = rng.integers(0, M, C); payer = mem_payer[mid].copy()
    svc = rng.integers(es[mid], ee[mid]); proc = rng.integers(0, 50, C)
    mu = np.array([BASE_COST[p] for p in payer]) * (1 + proc / 50)
    billed = rng.lognormal(np.log(mu), 0.35); allowed = billed * rng.uniform(.6, .95, C)
    units = rng.integers(1, 5, C); units[(payer == 'ACA') & (units > 3)] = 3
    dx = np.ones(C, bool); known = np.ones(C, bool); retro = np.zeros(C, bool)
    pt = svc + rng.integers(1, 30, C)                                     # transaction time
    y = np.zeros(C, int); cat = np.array(['none'] * C, dtype=object)
    idx = rng.choice(C, int(C * prev), replace=False)
    assign = np.array(CATS)[rng.integers(0, len(CATS), len(idx))]
    dups = []
    for i, c in zip(idx, assign):
        cat[i] = c
        if c == 'structural': dx[i] = False; payer[i] = 'MA'; y[i] = 1
        elif c == 'referential': known[i] = False; y[i] = 1
        elif c == 'temporal': svc[i] = ee[mid[i]] + rng.integers(5, 60); pt[i] = svc[i] + 5; y[i] = 1
        elif c == 'financial': allowed[i] = billed[i] * rng.uniform(1.05, 1.5); y[i] = 1
        elif c == 'duplicate': dups.append(i); y[i] = 1
        elif c == 'payer':
            if payer[i] == 'ACA': units[i] = rng.integers(5, 9)
            else: payer[i] = 'MA'; dx[i] = False
            y[i] = 1
        elif c == 'drift': billed[i] *= rng.uniform(3, 6); allowed[i] = billed[i] * .8; y[i] = 1
        elif c == 'retro_legit':   # legitimate: coverage retroactively extended -> NOT a defect
            svc[i] = max(0, es[mid[i]] - rng.integers(5, 30)); pt[i] = svc[i] + 3; retro[i] = True
    df = pd.DataFrame(dict(claim_id=np.arange(C), member_id=mid, payer=payer, service_day=svc, proc=proc,
                           billed=billed.round(2), allowed=allowed.round(2), units=units, dx_present=dx,
                           member_known=known, txn_day=pt, retro_corrected=retro, label=y, category=cat))
    key = ['member_id', 'payer', 'service_day', 'proc', 'billed', 'allowed', 'units']
    for i in dups:
        j = rng.integers(0, C); df.loc[i, key] = df.loc[j, key].values
    df['elig_start'] = es[df.member_id.astype(int)]; df['elig_end'] = ee[df.member_id.astype(int)]
    df['elig_start_corrected'] = np.where(df.retro_corrected, df.service_day - 1, df.elig_start)
    return df

# ---------------- Isolation Forest (numpy, Liu et al. 2008) ----------------
def _c(n): return 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n if n > 2 else (1.0 if n == 2 else 0.0)
def _build(X, d, lim, rng):
    if d >= lim or len(X) <= 1: return ('leaf', len(X))
    f = rng.integers(X.shape[1]); lo, hi = X[:, f].min(), X[:, f].max()
    if lo == hi: return ('leaf', len(X))
    s = rng.uniform(lo, hi); m = X[:, f] < s
    return ('node', f, s, _build(X[m], d + 1, lim, rng), _build(X[~m], d + 1, lim, rng))
def _path(X, t, d):
    if t[0] == 'leaf': return np.full(len(X), d + _c(t[1]))
    _, f, s, l, r = t; out = np.empty(len(X)); m = X[:, f] < s
    out[m] = _path(X[m], l, d + 1); out[~m] = _path(X[~m], r, d + 1); return out
def isolation_forest(X, n_trees=100, psi=256, seed=0):
    rng = np.random.default_rng(seed); lim = int(np.ceil(np.log2(psi)))
    trees = [_build(X[rng.choice(len(X), psi, replace=False)], 0, lim, rng) for _ in range(n_trees)]
    h = np.mean([_path(X, t, 0) for t in trees], axis=0)
    return 2 ** (-h / _c(psi))

# ---------------- Detectors ----------------
def detect(df, contamination=None):
    struct = (~df.dx_present & (df.payer == 'MA')) | (~df.member_known)
    fin = df.allowed > df.billed
    dup = df.duplicated(['member_id', 'service_day', 'proc', 'billed'], keep=False)
    static = (~df.member_known) | fin | dup
    payer_rule = ((df.payer == 'ACA') & (df.units > 3)) | (~df.dx_present & (df.payer == 'MA'))
    elig_now = (df.service_day < df.elig_start) | (df.service_day >= df.elig_end)
    elig_bt = (df.service_day < df.elig_start_corrected) | (df.service_day >= df.elig_end)
    lb = np.log(df.billed); g = lb.groupby([df.payer, df.proc])
    med = g.transform('median'); mad = (lb - med).abs().groupby([df.payer, df.proc]).transform('median')
    z = (lb - med) / (1.4826 * mad + 1e-9); stat = z.abs() > 3.5
    X = np.c_[z.values, (df.allowed / df.billed).values, df.units.values]
    s = isolation_forest(X); thr = np.quantile(s, 1 - (contamination or 0.05)); iforest = pd.Series(s > thr, index=df.index)
    return {
        'B1 Static rules': static | elig_now,
        'B2 Payer-aware rules': static | payer_rule | elig_now,
        'B3 Statistical (robust z)': stat,
        'B4 Isolation Forest': iforest,
        'B5 Payer-aware + temporal': static | payer_rule | elig_bt,
        'HDQS integrated': static | payer_rule | elig_bt | stat,
    }, dict(static=static, payer=payer_rule, bt=elig_bt, now=elig_now, stat=stat)

def metrics(y, p):
    p = np.asarray(p); tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum()); fn = int((~p & (y == 1)).sum())
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
    return P, R, (2 * P * R / (P + R) if P + R else 0), fp / max(1, int((y == 0).sum()))

def main(out='results'):
    os.makedirs(out, exist_ok=True); rows, abl, retro, recall_cat = [], [], [], []
    for prev in [.01, .05, .10, .20]:
        for k in range(5):
            df = generate(1000 * k + int(prev * 100), prev); y = df.label.values
            res, parts = detect(df, contamination=prev)
            for m, p in res.items(): rows.append((prev, k, m) + metrics(y, p))
            if prev == .10:
                st, pr, bt, nw, sa = (parts[x] for x in ['static', 'payer', 'bt', 'now', 'stat'])
                for name, p in {'Full HDQS': st | pr | bt | sa, 'w/o payer rules': st | bt | sa,
                                'w/o anomaly detection': st | pr | bt, 'w/o bi-temporal': st | pr | nw | sa}.items():
                    abl.append((k, name) + metrics(y, p))
                r = df.retro_corrected.values; retro.append(((~nw.values[r]).mean(), (~bt.values[r]).mean()))
                for c in CATS[:-1]:
                    m = df.category.values == c
                    for meth in ['B1 Static rules', 'B4 Isolation Forest', 'HDQS integrated']:
                        recall_cat.append((k, c, meth, res[meth].values[m].mean()))
                if k == 0: df.to_csv(f'{out}/hdqs_synthetic_claims_10pct_seed0.csv', index=False)
    cols = ['P', 'R', 'F1', 'FPR']
    pd.DataFrame(rows, columns=['prev', 'seed', 'method'] + cols).to_csv(f'{out}/baseline_runs.csv', index=False)
    pd.DataFrame(abl, columns=['seed', 'config'] + cols).to_csv(f'{out}/ablation_runs.csv', index=False)
    pd.DataFrame(recall_cat, columns=['seed', 'category', 'method', 'recall']).to_csv(f'{out}/recall_by_category.csv', index=False)
    pd.DataFrame(retro, columns=['current_state_correct', 'bitemporal_correct']).to_csv(f'{out}/retro_eligibility.csv', index=False)
    sc = []
    for n in [10000, 100000, 1000000]:
        d = generate(7, .05, M=max(1000, n // 10), C=n); t0 = time.perf_counter()
        st = (~d.member_known) | (d.allowed > d.billed) | d.duplicated(['member_id', 'service_day', 'proc', 'billed'], keep=False)
        lb = np.log(d.billed); md = lb.groupby([d.payer, d.proc]).transform('median')
        _ = st | ((d.service_day < d.elig_start_corrected) | (d.service_day >= d.elig_end)) | ((lb - md).abs() > 1)
        dt = time.perf_counter() - t0; sc.append((n, dt, n / dt))
    pd.DataFrame(sc, columns=['records', 'seconds', 'records_per_sec']).to_csv(f'{out}/scalability.csv', index=False)

if __name__ == '__main__':
    main()
