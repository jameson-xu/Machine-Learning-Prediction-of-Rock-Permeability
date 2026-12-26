"""
permeability_models_revised.py  --  analyses requested in the review, as separate sections.

usage
    python permeability_models_revised.py data.xlsx                       # everything (main section is slow)
    python permeability_models_revised.py data.xlsx --quick               # tiny smoke test
    python permeability_models_revised.py data.xlsx --sections leak,paired,rocktypes
    python permeability_models_revised.py data.xlsx --out my_outputs

needs: pandas, openpyxl, numpy, scipy, scikit-learn, matplotlib, xgboost (falls back to sklearn
HistGradientBoostingRegressor if xgboost is missing; the label then says so)

sections (run in this order)                              reviewer item
  repro         checksum, versions, counts, duplicate rule, seeds        Major 7
  ceiling       entries per sub-volume, R2 ceiling, conflicting rows     Major 3
  distributions k-bin table (raw vs unique), per-rock-type summary       Major 4, 8
  baselines     porosity-only baselines on the SAME grouped splits       Major 6, Rec 2, 3
  paired        20 repeats, paired differences with corrected CIs        Rec 1
  leak          FIXED test set, vary what training contains             Major 4
  rocktypes     per-type results, rock type as input, leave-one-type-out Major 8
  spatial       casename lag diagnostic + blocked split with buffer      Major 1
  directions    scalar target + sorted multi-output on 3-entry sub-vols  Major 3
  main          original experiments again, plus: test-set stats, all-split importances,
                permutation importance, residual/bias by k range, split indices   Major 4, 6; Rec 4

conventions (state these in the paper)
  target = log10(k);  porosity feature = log10(porosity);  effective porosity feature = log10(eff_porosity)
  duplicate = exact match on all of casename, porosity, eff_porosity, rock_type, AR, DOA, k
  sub-volume = rock_type + casename
  hyperparameters: 'main' tunes with GridSearchCV (3-fold on the training part only, grouped in grouped mode).
  All other sections use FIXED hyperparameters (no tuning) so differences are not tuning noise:
    'regularized' = values most often chosen by the tuned grouped runs
    'flexible'    = values most often chosen by the tuned naive runs
  AR and DOA are computed from the directional permeabilities of the sub-volume (DOA matches the anisotropy index
  of Elmorsy et al. 2022, Eq. 2). Every experiment using them is labelled exploratory.
"""
import sys, os, json, hashlib, platform, argparse, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sklearn, scipy.stats as st
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import ShuffleSplit, GroupShuffleSplit, KFold, GroupKFold, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
warnings.filterwarnings('ignore')
try:
    import xgboost
    from xgboost import XGBRegressor; HAVE_XGB = True
except Exception:
    HAVE_XGB = False
BOOST = 'XGBoost' if HAVE_XGB else 'HistGradientBoosting (XGBoost not installed)'

ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('--quick', action='store_true')
ap.add_argument('--sections', default='all'); ap.add_argument('--out', default='revised_out')
args = ap.parse_args()
QUICK = args.quick; OUT = args.out; os.makedirs(OUT, exist_ok=True)
SEED = 42; JOBS = -1
N_SPLITS = 2 if QUICK else 5          # outer repeats for most sections
N_PAIRED = 3 if QUICK else 20         # repeats for the paired-difference section
RF_N = 50 if QUICK else 200
ALL_SECTIONS = ['repro', 'ceiling', 'distributions', 'baselines', 'paired', 'leak', 'rocktypes', 'spatial', 'directions', 'main']
WANT = ALL_SECTIONS if args.sections == 'all' else [s.strip() for s in args.sections.split(',')]

# ---------------- data ----------------
KEY = ['casename', 'porosity', 'eff_porosity', 'rock_type', 'AR', 'DOA', 'k']
raw = pd.read_excel(args.data)
raw.columns = KEY
n_missing = int(raw[KEY].isna().sum().sum())
if n_missing: print(f'WARNING: {n_missing} missing values; this script does not impute them (drop or fix first).')
raw['y'] = np.log10(raw.k)
raw['lpor'] = np.log10(raw.porosity)
raw['leff'] = np.log10(raw.eff_porosity)
raw['group'] = raw.rock_type.astype(str) + '_' + raw.casename.astype(str)   # one sub-volume
raw['row_id'] = raw.groupby(KEY).ngroup()                                    # identical rows share a row_id
raw['mult'] = raw.groupby('row_id').row_id.transform('size')                 # copies of this row in the raw file
dedup = raw.drop_duplicates(subset=KEY).reset_index(drop=True)
T3raw = raw[raw.rock_type == 3].reset_index(drop=True)
T3 = dedup[dedup.rock_type == 3].reset_index(drop=True)
print(f'rows: {len(raw)} raw -> {len(dedup)} unique | type 3: {len(T3raw)} raw -> {len(T3)} unique, {T3.group.nunique()} sub-volumes')
dedup[['rock_type', 'casename', 'group', 'porosity', 'eff_porosity', 'AR', 'DOA', 'k']].rename(
    columns={'group': 'subvolume_id'}).to_csv(os.path.join(OUT, 'data_deduplicated.csv'), index=False)

# ---------------- helpers ----------------
def mets(y, p, w=None):
    return (r2_score(y, p, sample_weight=w), mean_squared_error(y, p, sample_weight=w) ** .5,
            mean_absolute_error(y, p, sample_weight=w))

def boost(max_depth, lr, mcw, n):
    if HAVE_XGB:
        return XGBRegressor(random_state=SEED, n_jobs=JOBS, max_depth=max_depth, learning_rate=lr,
                            min_child_weight=mcw, n_estimators=n)
    return HistGradientBoostingRegressor(random_state=SEED, max_depth=max_depth, learning_rate=lr,
                                         min_samples_leaf=mcw, max_iter=n)

def fixed_models(cfg):
    if cfg == 'regularized':
        dt = DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=SEED)
        rf = RandomForestRegressor(n_estimators=RF_N, max_depth=4, min_samples_leaf=5, random_state=SEED, n_jobs=JOBS)
        gb = boost(3, .03, 5, 200)
    else:   # flexible
        dt = DecisionTreeRegressor(max_depth=8, min_samples_leaf=50, random_state=SEED)
        rf = RandomForestRegressor(n_estimators=RF_N, max_depth=8, min_samples_leaf=1, random_state=SEED, n_jobs=JOBS)
        gb = boost(8, .1, 5, 200)
    return {'Linear Regression': LinearRegression(), 'Decision Tree': dt, 'Random Forest': rf, BOOST: gb}

def tuned_models():
    m = {'Linear Regression': (LinearRegression(), {}),
         'Decision Tree': (DecisionTreeRegressor(random_state=SEED), {'max_depth': [2, 3, 4, 6, 8], 'min_samples_leaf': [5, 20, 50]}),
         'Random Forest': (RandomForestRegressor(n_estimators=RF_N, random_state=SEED, n_jobs=JOBS),
                           {'max_depth': [4, 6, 8], 'min_samples_leaf': [1, 5, 20]})}
    if HAVE_XGB:
        m[BOOST] = (XGBRegressor(random_state=SEED, n_jobs=JOBS), {'max_depth': [3, 5, 8], 'learning_rate': [.03, .05, .1],
                    'min_child_weight': [5, 10], 'n_estimators': [200, 400]})
    else:
        m[BOOST] = (HistGradientBoostingRegressor(random_state=SEED), {'max_depth': [3, 5, 8], 'learning_rate': [.03, .05, .1],
                    'min_samples_leaf': [5, 10], 'max_iter': [200, 400]})
    if QUICK:
        for k, (est, g) in list(m.items()):
            m[k] = (est, {p: v[:1] for p, v in g.items()} if g else g)
    return m

class KozenyCarmanForm(BaseEstimator, RegressorMixin):
    """log10(k) = a + log10(phi^3 / (1-phi)^2); only the constant a is fitted. Needs raw porosity (one column)."""
    def fit(self, X, y):
        phi = np.asarray(X, float).ravel()
        self.a_ = float(np.mean(np.asarray(y) - np.log10(phi ** 3 / (1 - phi) ** 2))); return self
    def predict(self, X):
        phi = np.asarray(X, float).ravel(); return self.a_ + np.log10(phi ** 3 / (1 - phi) ** 2)

def baseline_specs():
    return {'Mean predictor': (DummyRegressor(), ['lpor']),
            'Power law (linear in log-log)': (LinearRegression(), ['lpor']),
            'Quadratic in log-log': (make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()), ['lpor']),
            'Kozeny-Carman form': (KozenyCarmanForm(), ['porosity'])}

def ml_specs(cfg, feats):
    return {n: (e, feats) for n, e in fixed_models(cfg).items()}

def score_specs(specs, tr, te, w=None):
    out = {}
    for n, (est, f) in specs.items():
        m = clone(est).fit(tr[f], tr.y); p = m.predict(te[f])
        out[n] = mets(te.y, p) + ((mets(te.y, p, w)[0], mets(te.y, p, w)[1]) if w is not None else ())
    return out

def grouped_splits(df, n, seed=SEED):
    return list(GroupShuffleSplit(n, test_size=.2, random_state=seed).split(df, groups=df.group))
def random_splits(df, n, seed=SEED):
    return list(ShuffleSplit(n, test_size=.2, random_state=seed).split(df))

def summarize(df, keys, cols=('R2', 'RMSE', 'MAE')):
    g = df.groupby(keys)
    rows = []
    for k, d in g:
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        for c in cols: r[c] = f'{d[c].mean():.3f} +/- {d[c].std(ddof=0):.3f}'
        r['n_repeats'] = len(d); rows.append(r)
    return pd.DataFrame(rows)

def nb_ci(d, ratio, alpha=.05):
    """Nadeau & Bengio (2003) corrected resampled t interval for repeated hold-out splits.
    Plain SD/CI across overlapping splits is too optimistic; the (1/J + n_test/n_train) factor corrects for that."""
    d = np.asarray(d, float); J = len(d); m = d.mean(); s2 = d.var(ddof=1)
    se = np.sqrt(s2 * (1 / J + ratio)); t = st.t.ppf(1 - alpha / 2, J - 1)
    p = 2 * st.t.sf(abs(m / se), J - 1) if se > 0 else np.nan
    return m, m - t * se, m + t * se, p

def save(df, name): df.to_csv(os.path.join(OUT, name), index=False); print('  saved', name)

# ---------------- sections ----------------
def sec_repro():
    def sha(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
        return h.hexdigest()
    info = {'data_file': os.path.basename(args.data), 'sha256': sha(args.data), 'rows_raw': int(len(raw)),
            'rows_unique': int(len(dedup)), 'rows_type3_raw': int(len(T3raw)), 'rows_type3_unique': int(len(T3)),
            'sub_volumes_total': int(dedup.group.nunique()), 'sub_volumes_type3': int(T3.group.nunique()),
            'duplicate_rule': 'exact match on casename, porosity, eff_porosity, rock_type, AR, DOA, k',
            'same_rows_removed_without_casename': bool(len(raw.drop_duplicates(subset=[c for c in KEY if c != 'casename'])) == len(dedup)),
            'group_key': 'rock_type + "_" + casename', 'missing_values_found': n_missing,
            'target': 'log10(k)', 'porosity_feature': 'log10(porosity)', 'eff_porosity_feature': 'log10(eff_porosity)',
            'seed': SEED, 'outer_splits': N_SPLITS, 'paired_repeats': N_PAIRED, 'test_fraction': 0.2, 'inner_cv_folds': 3,
            'inner_scoring': 'r2', 'boosting_library': BOOST,
            'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                         'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__ if HAVE_XGB else None}}
    json.dump(info, open(os.path.join(OUT, 'run_info.json'), 'w'), indent=1); print('  saved run_info.json'); print('  sha256:', info['sha256'])

def sec_ceiling():
    rows = []
    for name, df in [('all_types', dedup), ('type3', T3)]:
        tot = ((df.y - df.y.mean()) ** 2).sum()
        within = ((df.y - df.groupby('group').y.transform('mean')) ** 2).sum()
        multi = df[df.groupby('group').y.transform('size') >= 2]
        tot2 = ((multi.y - multi.y.mean()) ** 2).sum()
        w2 = ((multi.y - multi.groupby('group').y.transform('mean')) ** 2).sum()
        sizes = df.groupby('group').size().value_counts()
        conflict = (df.groupby(['porosity', 'eff_porosity', 'AR', 'DOA']).k.transform('nunique') > 1).mean()
        rows.append({'subset': name, 'unique_rows': len(df), 'sub_volumes': df.group.nunique(),
                     'subvols_with_1_entry': int(sizes.get(1, 0)), 'subvols_with_2_entries': int(sizes.get(2, 0)),
                     'subvols_with_3_entries': int(sizes.get(3, 0)),
                     'R2_ceiling_all_rows': 1 - within / tot,
                     'R2_ceiling_multi_entry_only': 1 - w2 / tot2,
                     'share_rows_in_multi_entry_subvols': len(multi) / len(df),
                     'share_rows_sharing_features_with_different_k': conflict,
                     'SD_log10k_total': df.y.std(),
                     'SD_log10k_within_subvolume_multi_entry': float(np.sqrt(w2 / (len(multi) - multi.group.nunique())))})
    save(pd.DataFrame(rows), 'ceiling_and_conflicts.csv')
    print('  NOTE: the all-rows ceiling counts 1-entry sub-volumes as perfectly predictable, so it is an upper bound;'
          ' the multi-entry-only value is the more cautious one. Report both.')

def sec_distributions():
    rows = []
    for name, rawd, dd in [('all_types', raw, dedup), ('type3', T3raw, T3)]:
        edges = np.linspace(rawd.k.min(), rawd.k.max() + 1, 11)
        br = pd.cut(rawd.k, edges, right=False).value_counts().sort_index()
        bu = pd.cut(dd.k, edges, right=False).value_counts().sort_index()
        for (iv, a), (_, b) in zip(br.items(), bu.items()):
            rows.append({'subset': name, 'k_bin_mD': str(iv), 'raw_rows': int(a), 'unique_rows': int(b),
                         'pct_redundant_copies': round(100 * (a - b) / a, 1) if a else np.nan})
    save(pd.DataFrame(rows), 'k_bin_table.csv')
    rt = []
    for r, d in raw.groupby('rock_type'):
        u = dedup[dedup.rock_type == r]
        rt.append({'rock_type': r, 'raw_rows': len(d), 'unique_rows': len(u), 'pct_duplicates': round(100 * (1 - len(u) / len(d)), 1),
                   'sub_volumes': u.group.nunique(), 'k_min_mD': u.k.min(), 'k_mean_mD': round(u.k.mean(), 1),
                   'k_SD_mD': round(u.k.std(), 1), 'k_max_mD': u.k.max(), 'SD_log10k': round(u.y.std(), 3),
                   'porosity_mean': round(u.porosity.mean(), 3)})
    save(pd.DataFrame(rt), 'rock_type_summary.csv')

def sec_baselines():
    rows = []
    for name, df in [('all_types', dedup), ('type3', T3)]:
        for i, (a, b) in enumerate(grouped_splits(df, N_SPLITS)):
            tr, te = df.iloc[a], df.iloc[b]
            specs = {**baseline_specs(), **ml_specs('regularized', ['lpor'])}
            for n, v in score_specs(specs, tr, te).items():
                rows.append({'subset': name, 'model': n, 'split': i, 'R2': v[0], 'RMSE': v[1], 'MAE': v[2]})
    d = pd.DataFrame(rows); save(d, 'baselines_per_split.csv'); save(summarize(d, ['subset', 'model']), 'baselines_table.csv')
    # scatter + fitted curves + residuals (fit on all unique rows, for illustration only)
    for name, df in [('type3', T3), ('all_types', dedup)]:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        if name == 'type3': ax[0].scatter(df.lpor, df.y, s=4, alpha=.25)
        else:
            for r, g in df.groupby('rock_type'): ax[0].scatter(g.lpor, g.y, s=4, alpha=.3, label=f'type {r}')
            ax[0].legend(fontsize=6, markerscale=3)
        xs = np.linspace(df.lpor.min(), df.lpor.max(), 200); phi = 10 ** xs
        lin = LinearRegression().fit(df[['lpor']], df.y)
        quad = make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()).fit(df[['lpor']], df.y)
        kc = KozenyCarmanForm().fit(df[['porosity']], df.y)
        ax[0].plot(xs, lin.predict(pd.DataFrame({'lpor': xs})), 'k-', label='power law')
        ax[0].plot(xs, quad.predict(pd.DataFrame({'lpor': xs})), 'r--', label='quadratic (log-log)')
        ax[0].plot(xs, kc.predict(pd.DataFrame({'porosity': phi})), 'g:', label='Kozeny-Carman form')
        ax[0].set_xlabel('log10(porosity)'); ax[0].set_ylabel('log10(k)'); ax[0].legend(fontsize=7)
        fit = lin.predict(df[['lpor']]); ax[1].scatter(fit, df.y - fit, s=4, alpha=.25); ax[1].axhline(0, color='k', lw=1)
        ax[1].set_xlabel('fitted log10(k) (power law)'); ax[1].set_ylabel('residual')
        fig.suptitle(f'{name}: porosity vs permeability (fits on all unique rows, illustration only)', fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f'porosity_vs_k_{name}.png'), dpi=200); plt.close(fig)

def sec_paired():
    splits = grouped_splits(T3, N_PAIRED)
    featsets = {'type3_porosity': ['lpor'], 'type3_por_effpor': ['lpor', 'leff'],
                'type3_por_AR_DOA (exploratory, target-derived)': ['lpor', 'AR', 'DOA']}
    rows = []
    for cfg in ['regularized', 'flexible']:
        for fs, feats in featsets.items():
            for i, (a, b) in enumerate(splits):
                tr, te = T3.iloc[a], T3.iloc[b]
                specs = ml_specs(cfg, feats)
                if fs == 'type3_porosity': specs.update({k: v for k, v in baseline_specs().items() if k != 'Power law (linear in log-log)'})
                for n, v in score_specs(specs, tr, te).items():
                    rows.append({'config': cfg, 'feature_set': fs, 'model': n, 'split': i, 'n_train': len(tr), 'n_test': len(te),
                                 'R2': v[0], 'RMSE': v[1], 'MAE': v[2]})
    d = pd.DataFrame(rows); save(d, 'paired_per_split.csv'); save(summarize(d, ['config', 'feature_set', 'model']), 'paired_summary.csv')
    out = []
    for (cfg, fs), g in d.groupby(['config', 'feature_set']):
        for metric in ['R2', 'RMSE']:
            pv = g.pivot(index='split', columns='model', values=metric)
            ratio = (g.n_test / g.n_train).mean()
            for m in pv.columns:
                if m == 'Linear Regression': continue
                mean, lo, hi, p = nb_ci(pv[m] - pv['Linear Regression'], ratio)
                out.append({'config': cfg, 'feature_set': fs, 'metric': metric, 'comparison': f'{m} minus Linear Regression',
                            'mean_diff': mean, 'CI95_low': lo, 'CI95_high': hi, 'p_corrected': p})
    for cfg, g in d.groupby('config'):       # effect of adding features, same splits
        base = g[g.feature_set == 'type3_porosity']
        for fs in featsets:
            if fs == 'type3_porosity': continue
            other = g[g.feature_set == fs]
            for m in other.model.unique():
                if m not in set(base.model): continue
                for metric in ['R2', 'RMSE']:
                    a = base[base.model == m].sort_values('split')[metric].values; b = other[other.model == m].sort_values('split')[metric].values
                    ratio = (other.n_test / other.n_train).mean()
                    mean, lo, hi, p = nb_ci(b - a, ratio)
                    out.append({'config': cfg, 'feature_set': fs, 'metric': metric, 'comparison': f'{m}: {fs} minus porosity only',
                                'mean_diff': mean, 'CI95_low': lo, 'CI95_high': hi, 'p_corrected': p})
    save(pd.DataFrame(out), 'paired_differences_CI.csv')
    print('  CI = Nadeau & Bengio (2003) corrected resampled t interval; verify the citation before using it in the paper.')

def sec_leak():
    """Fixed test set T (random 20% of UNIQUE type-3 rows). Only the training set changes, so the test variance is constant.
       A clean      : unique rows whose sub-volume is not in T                       (no siblings, no copies)
       B dup_only   : raw rows whose sub-volume is not in T                          (duplicates restored, still no exposure)
       C siblings   : unique rows not in T                                           (siblings of test rows in training)
       D naive_like : raw rows minus one copy of each test row                       (siblings AND exact copies in training)
       delta C-A = sibling exposure; B-A = duplicate weighting alone (training distribution becomes uniform in k);
       D-B = siblings + exact copies exposed with the duplicate weighting HELD FIXED  <- the cleanest leakage contrast;
       D-A = everything a naive split changes.  *_copy_weighted metrics score the same test rows weighted by their
       raw-file multiplicity, i.e. on the naive split's test distribution."""
    rows = []
    for label, feats in [('type3_porosity', ['lpor']), ('type3_por_AR_DOA (exploratory)', ['lpor', 'AR', 'DOA'])]:
        for rep in range(N_SPLITS):
            rng = np.random.RandomState(SEED + rep)
            T = T3.iloc[rng.choice(len(T3), size=int(.2 * len(T3)), replace=False)]
            ids, S = set(T.row_id), set(T.group)
            inT = T3raw[T3raw.row_id.isin(ids)]
            conds = {'A_clean': T3[~T3.group.isin(S)], 'B_duplicates_only': T3raw[~T3raw.group.isin(S)],
                     'C_siblings_exposed': T3[~T3.row_id.isin(ids)],
                     'D_siblings_and_copies_exposed': T3raw.drop(inT.drop_duplicates('row_id').index)}
            for cfg in ['regularized', 'flexible']:
                for cname, tr in conds.items():
                    for n, est in fixed_models(cfg).items():
                        p = clone(est).fit(tr[feats], tr.y).predict(T[feats])
                        r2, rm, ma = mets(T.y, p); r2w, rmw, _ = mets(T.y, p, T.mult.values)
                        rows.append({'feature_set': label, 'config': cfg, 'condition': cname, 'model': n, 'rep': rep,
                                     'n_train': len(tr), 'n_test': len(T), 'R2': r2, 'RMSE': rm, 'MAE': ma,
                                     'R2_copy_weighted': r2w, 'RMSE_copy_weighted': rmw})
        print(f'  leak: {label} rep {rep + 1}/{N_SPLITS} done', flush=True)
    d = pd.DataFrame(rows); save(d, 'leakage_controlled_per_rep.csv')
    save(summarize(d, ['feature_set', 'config', 'condition', 'model'], cols=('R2', 'RMSE', 'MAE', 'R2_copy_weighted', 'RMSE_copy_weighted')),
         'leakage_controlled_summary.csv')
    dl = []
    for (fs, cfg, m), g in d.groupby(['feature_set', 'config', 'model']):
        pv = g.pivot(index='rep', columns='condition', values='RMSE')
        pr = g.pivot(index='rep', columns='condition', values='R2')
        pw = g.pivot(index='rep', columns='condition', values='R2_copy_weighted')
        for name, hi, lo in [('sibling exposure (C minus A)', 'C_siblings_exposed', 'A_clean'),
                             ('exact-copy exposure (D minus C)', 'D_siblings_and_copies_exposed', 'C_siblings_exposed'),
                             ('duplicate weighting only (B minus A)', 'B_duplicates_only', 'A_clean'),
                             ('siblings + exact copies exposed, duplicate weighting held fixed (D minus B)', 'D_siblings_and_copies_exposed', 'B_duplicates_only'),
                             ('total naive-like change (D minus A)', 'D_siblings_and_copies_exposed', 'A_clean')]:
            dl.append({'feature_set': fs, 'config': cfg, 'model': m, 'effect': name,
                       'delta_RMSE_mean': (pv[hi] - pv[lo]).mean(), 'delta_R2_mean': (pr[hi] - pr[lo]).mean(),
                       'delta_R2_SD_across_reps': (pr[hi] - pr[lo]).std(ddof=0),
                       'delta_R2_copy_weighted_mean': (pw[hi] - pw[lo]).mean()})
    save(pd.DataFrame(dl), 'leakage_controlled_deltas.csv')

def sec_rocktypes():
    rows = []
    for r, d in dedup.groupby('rock_type'):
        d = d.reset_index(drop=True)
        if d.group.nunique() < 30: print(f'  skipping rock type {r}: too few sub-volumes'); continue
        for i, (a, b) in enumerate(grouped_splits(d, N_SPLITS)):
            tr, te = d.iloc[a], d.iloc[b]
            for n, v in score_specs(ml_specs('regularized', ['lpor']), tr, te).items():
                rows.append({'rock_type': r, 'unique_rows': len(d), 'sub_volumes': d.group.nunique(), 'SD_log10k': d.y.std(),
                             'model': n, 'split': i, 'R2': v[0], 'RMSE': v[1], 'MAE': v[2]})
    d = pd.DataFrame(rows); save(d, 'per_rock_type_per_split.csv')
    s = summarize(d, ['rock_type', 'model']); s = s.merge(d.groupby('rock_type')[['unique_rows', 'sub_volumes', 'SD_log10k']].first().reset_index(), on='rock_type')
    save(s, 'per_rock_type_results.csv')
    # rock type as a categorical input (all types, grouped splits)
    dd = pd.concat([dedup, pd.get_dummies(dedup.rock_type, prefix='rt').astype(int)], axis=1)
    dums = [c for c in dd.columns if c.startswith('rt_')]
    rows = []
    for i, (a, b) in enumerate(grouped_splits(dd, N_SPLITS)):
        tr, te = dd.iloc[a], dd.iloc[b]
        for fs, f in [('porosity only', ['lpor']), ('porosity + rock type (one-hot)', ['lpor'] + dums)]:
            for n, v in score_specs(ml_specs('regularized', f), tr, te).items():
                rows.append({'feature_set': fs, 'model': n, 'split': i, 'R2': v[0], 'RMSE': v[1], 'MAE': v[2]})
    d = pd.DataFrame(rows); save(summarize(d, ['feature_set', 'model']), 'rock_type_as_input.csv')
    # leave one rock type out (porosity only)
    rows = []
    for r in sorted(dedup.rock_type.unique()):
        tr, te = dedup[dedup.rock_type != r], dedup[dedup.rock_type == r]
        specs = {**ml_specs('regularized', ['lpor']), 'Mean predictor': (DummyRegressor(), ['lpor'])}
        for n, v in score_specs(specs, tr, te).items():
            rows.append({'held_out_rock_type': r, 'n_test_rows': len(te), 'SD_log10k_held_out': te.y.std(), 'model': n,
                         'R2': v[0], 'RMSE': v[1], 'MAE': v[2]})
    save(pd.DataFrame(rows), 'leave_one_rock_type_out.csv')
    print('  NOTE: R2 for a held-out type is measured against that type\'s own spread; compare RMSE too.')

def sec_spatial():
    sv = dedup.groupby('group').agg(rock_type=('rock_type', 'first'), cn=('casename', 'first'), porosity=('porosity', 'first')).reset_index()
    sv['cn'] = pd.to_numeric(sv.cn, errors='coerce')
    if sv.cn.isna().any(): print('  casename is not numeric: skipping spatial section'); return
    lags = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500]; rows = []
    for rt, g in sv.groupby('rock_type'):
        s = g.set_index('cn').porosity.sort_index()
        for L in lags:
            b = s.copy(); b.index = b.index - L
            j = pd.concat([s.rename('x'), b.rename('y')], axis=1, join='inner')
            if len(j) >= 30: rows.append({'rock_type': rt, 'lag': L, 'n_pairs': len(j), 'corr': j.x.corr(j.y)})
        sh = pd.Series(np.random.RandomState(SEED).permutation(s.values), index=s.index)
        rows.append({'rock_type': rt, 'lag': 'shuffled_control', 'n_pairs': len(s), 'corr': s.corr(sh)})
    lag = pd.DataFrame(rows); save(lag, 'casename_lag_autocorr.csv')
    fig, ax = plt.subplots(figsize=(6, 4))
    for rt, g in lag[lag.lag != 'shuffled_control'].groupby('rock_type'): ax.plot(g.lag.astype(float), g['corr'], marker='o', label=f'type {rt}')
    ax.set_xscale('log'); ax.set_xlabel('casename lag'); ax.set_ylabel('porosity correlation'); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'casename_lag_autocorr.png'), dpi=200); plt.close(fig)
    print('  Reading the lag table: correlation well above the shuffled control at small lags means casename is a spatial (raster-like) index.')
    print('  A secondary bump at lag ~20-25 would be the next grid row; buffers below therefore go up to 600 (about one cross-section).')
    t = sv[sv.rock_type == 3].sort_values('cn').reset_index(drop=True); cn = t.cn.values; res = []
    for fs, feats in [('type3_porosity', ['lpor']), ('type3_por_AR_DOA (exploratory)', ['lpor', 'AR', 'DOA'])]:
        for i, (a, b) in enumerate(grouped_splits(T3, N_SPLITS)):    # reference: ordinary grouped split
            tr, te = T3.iloc[a], T3.iloc[b]
            for n, v in score_specs(ml_specs('regularized', feats), tr, te).items():
                res.append({'feature_set': fs, 'split_type': 'ordinary grouped', 'buffer': 0, 'model': n, 'rep': i, 'n_train': len(tr), 'n_test': len(te), 'R2': v[0], 'RMSE': v[1], 'MAE': v[2]})
        for B, buf in [(100, 0), (100, 25), (600, 0), (600, 25), (600, 600)]:   # (block size, buffer), both in casename units
            nb = int(np.ceil(len(t) / B))
            if True:
                for rep in range(N_SPLITS):
                    rng = np.random.RandomState(SEED + rep)
                    tb = rng.choice(nb, size=max(1, int(round(.2 * nb))), replace=False)
                    is_t = np.isin(np.arange(len(t)) // B, tb); tcn = np.sort(cn[is_t])
                    idx = np.searchsorted(tcn, cn)
                    dist = np.minimum(np.abs(cn - tcn[np.clip(idx - 1, 0, len(tcn) - 1)]), np.abs(cn - tcn[np.clip(idx, 0, len(tcn) - 1)]))
                    tr = T3[T3.group.isin(set(t.group[(~is_t) & (dist > buf)]))]; te = T3[T3.group.isin(set(t.group[is_t]))]
                    if len(tr) < 200 or len(te) < 50: print(f'  skipping B={B}, buffer={buf}, rep={rep}: n_train={len(tr)}, n_test={len(te)}'); continue
                    for n, v in score_specs(ml_specs('regularized', feats), tr, te).items():
                        res.append({'feature_set': fs, 'split_type': f'blocked ({B} consecutive casenames) + buffer', 'buffer': buf, 'model': n, 'rep': rep,
                                    'n_train': len(tr), 'n_test': len(te), 'R2': v[0], 'RMSE': v[1], 'MAE': v[2]})
    d = pd.DataFrame(res); save(d, 'blocked_validation_per_rep.csv'); save(summarize(d, ['feature_set', 'split_type', 'buffer', 'model']), 'blocked_validation.csv')
    print('  buffer is in casename units, not physical distance; exploratory, and only informative if the lag diagnostic shows structure.')

def sec_directions():
    rows3 = dedup[dedup.groupby('group').y.transform('size') == 3].copy()
    rows3['rank'] = rows3.groupby('group').y.rank(method='first')
    sv = rows3.pivot(index='group', columns='rank', values='y'); sv.columns = ['y_min', 'y_mid', 'y_max']
    f = rows3.groupby('group')[['lpor', 'leff', 'AR', 'DOA', 'rock_type']].first()
    sv = sv.join(f); sv['y_scalar'] = sv[['y_min', 'y_mid', 'y_max']].mean(axis=1)   # log10 of geometric-mean permeability
    print(f'  sub-volumes with exactly 3 entries: {len(sv)} (selection effect from the balancing step: see report)')
    res = []; multi = []
    for subset, d in [('all_types', sv), ('type3', sv[sv.rock_type == 3])]:
        d = d.reset_index()
        for fs, feats in [('porosity', ['lpor']), ('porosity + eff. porosity', ['lpor', 'leff']), ('por + AR + DOA (exploratory, target-derived)', ['lpor', 'AR', 'DOA'])]:
            for i, (a, b) in enumerate(random_splits(d, N_SPLITS)):    # one row per sub-volume, so row split = sub-volume split
                tr, te = d.iloc[a], d.iloc[b]
                for n, est in fixed_models('regularized').items():
                    p = clone(est).fit(tr[feats], tr.y_scalar).predict(te[feats]); r2, rm, ma = mets(te.y_scalar, p)
                    res.append({'subset': subset, 'target': 'log10 geometric-mean k', 'feature_set': fs, 'model': n, 'split': i, 'R2': r2, 'RMSE': rm, 'MAE': ma})
                    ycols = ['y_min', 'y_mid', 'y_max']
                    mo = est if n in ('Linear Regression', 'Decision Tree', 'Random Forest') else MultiOutputRegressor(est)
                    pm = clone(mo).fit(tr[feats], tr[ycols]).predict(te[feats])
                    per = r2_score(te[ycols], pm, multioutput='raw_values')
                    multi.append({'subset': subset, 'feature_set': fs, 'model': n, 'split': i, 'R2_kmin': per[0], 'R2_kmid': per[1], 'R2_kmax': per[2],
                                  'R2_avg': per.mean(), 'RMSE_avg': float(np.mean(mean_squared_error(te[ycols], pm, multioutput='raw_values') ** .5))})
    for subset, ids in [('all_types', rows3.group.unique()), ('type3', rows3[rows3.rock_type == 3].group.unique())]:
        e = rows3[rows3.group.isin(ids)].reset_index(drop=True)      # entry-level rows of the SAME 3-entry sub-volumes
        for fs, feats in [('porosity', ['lpor']), ('porosity + eff. porosity', ['lpor', 'leff']), ('por + AR + DOA (exploratory, target-derived)', ['lpor', 'AR', 'DOA'])]:
            for i, (a, b) in enumerate(grouped_splits(e, N_SPLITS)):
                tr, te = e.iloc[a], e.iloc[b]
                for n, v in score_specs(ml_specs('regularized', feats), tr, te).items():
                    res.append({'subset': subset, 'target': 'entry log10 k (same 3-entry sub-volumes, reference)', 'feature_set': fs, 'model': n, 'split': i, 'R2': v[0], 'RMSE': v[1], 'MAE': v[2]})
    save(summarize(pd.DataFrame(res), ['subset', 'target', 'feature_set', 'model']), 'scalar_target.csv')
    m = pd.DataFrame(multi)
    s = m.groupby(['subset', 'feature_set', 'model'])[['R2_kmin', 'R2_kmid', 'R2_kmax', 'R2_avg', 'RMSE_avg']].mean().round(3).reset_index()
    save(s, 'multioutput_sorted.csv')
    print('  x/y/z labels are not in the file, so the multi-output targets are the SORTED directional permeabilities (min, mid, max).')

# ---------------- main (tuned) ----------------
PERSPLIT, TESTSTATS, SPLITS, PRED, IMP, RESULTS = [], [], {}, [], [], {}

def run_main(df, feats, mode, label):
    grouped = mode == 'grouped'
    splitter = grouped_splits(df, N_SPLITS) if grouped else random_splits(df, N_SPLITS)
    mods = tuned_models(); res = {m: [] for m in mods}; best = {m: [] for m in mods}; key = f'{label}|{mode}'; SPLITS[key] = []
    for i, (a, b) in enumerate(splitter):
        tr, te = df.iloc[a], df.iloc[b]
        SPLITS[key].append({'n_train': int(len(a)), 'test_row_positions': [int(x) for x in b]})
        TESTSTATS.append({'feature_set': label, 'validation': mode, 'split': i, 'n_train': len(tr), 'n_test': len(te),
                          'n_test_subvolumes': int(te.group.nunique()), 'test_log10k_mean': te.y.mean(), 'test_log10k_SD': te.y.std(),
                          'test_k_p05': te.k.quantile(.05), 'test_k_median': te.k.median(), 'test_k_p95': te.k.quantile(.95)})
        for name, (est, grid) in mods.items():
            if grid:
                cv = GroupKFold(3) if grouped else KFold(3, shuffle=True, random_state=SEED)
                gs = GridSearchCV(est, grid, cv=cv, scoring='r2', n_jobs=1)
                gs.fit(tr[feats], tr.y, **({'groups': tr.group} if grouped else {}))
                model = gs.best_estimator_; best[name].append(gs.best_params_)
            else: model = est.fit(tr[feats], tr.y)
            p = model.predict(te[feats]); r = mets(te.y, p); res[name].append(r)
            PERSPLIT.append({'feature_set': label, 'validation': mode, 'model': name, 'split': i, 'n_train': len(tr), 'n_test': len(te), 'R2': r[0], 'RMSE': r[1], 'MAE': r[2]})
            if grouped:
                PRED.append(pd.DataFrame({'feature_set': label, 'split': i, 'model': name, 'y': te.y.values, 'pred': p, 'k': te.k.values, 'rock_type': te.rock_type.values}))
            imp = getattr(model, 'feature_importances_', None)
            pi = permutation_importance(model, te[feats], te.y, n_repeats=2 if QUICK else 5, random_state=SEED, scoring='r2').importances_mean if (grouped and len(feats) > 1) else None
            for j, f in enumerate(feats):
                IMP.append({'feature_set': label, 'validation': mode, 'split': i, 'model': name, 'feature': f,
                            'impurity_or_gain_importance': float(imp[j]) if imp is not None else np.nan,
                            'permutation_importance_R2_drop': float(pi[j]) if pi is not None else np.nan})
        print(f'  {label} / {mode}: split {i + 1}/{N_SPLITS} done', flush=True)
    summ = {}
    for m, v in res.items():
        v = np.array(v); summ[m] = {'R2': (v[:, 0].mean(), v[:, 0].std()), 'RMSE': (v[:, 1].mean(), v[:, 1].std()),
                                    'MAE': (v[:, 2].mean(), v[:, 2].std()), 'best_params_each_split': best[m]}
    RESULTS[key] = summ

def sec_main():
    exps = [('all_types_porosity', 'naive', raw, ['lpor']), ('all_types_porosity', 'dedup_random', dedup, ['lpor']),
            ('all_types_porosity', 'grouped', dedup, ['lpor']),
            ('type3_porosity', 'naive', T3raw, ['lpor']), ('type3_porosity', 'dedup_random', T3, ['lpor']), ('type3_porosity', 'grouped', T3, ['lpor']),
            ('type3_por_effpor', 'grouped', T3, ['lpor', 'leff']),
            ('type3_por_AR_DOA', 'naive', T3raw, ['lpor', 'AR', 'DOA']), ('type3_por_AR_DOA', 'dedup_random', T3, ['lpor', 'AR', 'DOA']),
            ('type3_por_AR_DOA', 'grouped', T3, ['lpor', 'AR', 'DOA']),
            ('type3_por_effpor_AR_DOA', 'grouped', T3, ['lpor', 'leff', 'AR', 'DOA'])]
    for label, mode, df, feats in exps:
        run_main(df, feats, mode, label)
        rows = [{'feature_set': k.split('|')[0], 'validation': k.split('|')[1], 'model': m, 'R2': f"{v['R2'][0]:.3f} +/- {v['R2'][1]:.3f}",
                 'RMSE': f"{v['RMSE'][0]:.3f} +/- {v['RMSE'][1]:.3f}", 'MAE': f"{v['MAE'][0]:.3f} +/- {v['MAE'][1]:.3f}"}
                for k, s in RESULTS.items() for m, v in s.items()]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'main_results_table.csv'), index=False)   # partial results stay usable
        json.dump(RESULTS, open(os.path.join(OUT, 'main_results.json'), 'w'), indent=1, default=float)
    save(pd.DataFrame(PERSPLIT), 'main_per_split_metrics.csv'); save(pd.DataFrame(TESTSTATS), 'main_test_set_stats.csv')
    json.dump(SPLITS, open(os.path.join(OUT, 'main_split_indices.json'), 'w')); print('  saved main_split_indices.json (positions into the deduplicated/raw frame used)')
    imp = pd.DataFrame(IMP); save(imp, 'importance_all_splits.csv')
    summ = imp.groupby(['feature_set', 'validation', 'model', 'feature']).agg(
        impurity_mean=('impurity_or_gain_importance', 'mean'), impurity_SD=('impurity_or_gain_importance', 'std'),
        permutation_mean=('permutation_importance_R2_drop', 'mean'), permutation_SD=('permutation_importance_R2_drop', 'std')).reset_index()
    save(summ, 'importance_summary.csv')
    for fs in ['type3_por_AR_DOA', 'type3_por_effpor_AR_DOA']:
        g = imp[(imp.feature_set == fs) & (imp.validation == 'grouped')]
        if g.empty: continue
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for k, col in enumerate(['impurity_or_gain_importance', 'permutation_importance_R2_drop']):
            piv = g.groupby(['model', 'feature'])[col].agg(['mean', 'std']).reset_index(); models_ = piv.model.unique(); feats_ = list(g.feature.unique())
            w = .8 / len(models_)
            for mi, mname in enumerate(models_):
                q = piv[piv.model == mname].set_index('feature').reindex(feats_)
                ax[k].bar(np.arange(len(feats_)) + mi * w, q['mean'], w, yerr=q['std'], label=mname, capsize=2)
            ax[k].set_xticks(np.arange(len(feats_)) + .4 - w / 2); ax[k].set_xticklabels(feats_); ax[k].set_title(col.replace('_', ' '), fontsize=8)
        ax[0].legend(fontsize=6); fig.suptitle(f'{fs}, grouped: mean +/- SD across {N_SPLITS} splits', fontsize=9); fig.tight_layout()
        fig.savefig(os.path.join(OUT, f'importance_across_splits_{fs}.png'), dpi=200); plt.close(fig)
    pr = pd.concat(PRED, ignore_index=True); pr.to_csv(os.path.join(OUT, 'main_grouped_predictions.csv'), index=False)
    pr['resid'] = pr.pred - pr.y; rows = []
    for (fs, m), g in pr.groupby(['feature_set', 'model']):
        g = g.copy(); g['k_range'] = pd.qcut(g.y, 3, labels=['low k', 'mid k', 'high k'])
        for kr, h in g.groupby('k_range', observed=True):
            rows.append({'feature_set': fs, 'model': m, 'k_range': kr, 'n': len(h), 'bias_mean_resid_log10k': h.resid.mean(),
                         'RMSE': float(np.sqrt((h.resid ** 2).mean())), 'MAE': h.resid.abs().mean(), 'pred_SD_over_obs_SD': h.pred.std() / h.y.std()})
    save(pd.DataFrame(rows), 'bias_by_k_range.csv')
    for fs in ['type3_porosity', 'type3_por_AR_DOA']:
        g = pr[pr.feature_set == fs]
        if g.empty: continue
        ms = list(g.model.unique()); fig, ax = plt.subplots(1, len(ms), figsize=(4 * len(ms), 3.5), sharey=True)
        ax = np.atleast_1d(ax)
        for a, m in zip(ax, ms):
            h = g[g.model == m]; a.scatter(h.y, h.resid, s=3, alpha=.15)
            b = pd.cut(h.y, 12); mm = h.groupby(b, observed=True).agg(x=('y', 'mean'), r=('resid', 'mean')); a.plot(mm.x, mm.r, 'r-o', ms=3)
            a.axhline(0, color='k', lw=1); a.set_title(m, fontsize=8); a.set_xlabel('observed log10(k)')
        ax[0].set_ylabel('residual (pred - obs)'); fig.suptitle(f'{fs}, grouped (all splits pooled)', fontsize=9); fig.tight_layout()
        fig.savefig(os.path.join(OUT, f'residuals_{fs}.png'), dpi=200); plt.close(fig)

FUNCS = {'repro': sec_repro, 'ceiling': sec_ceiling, 'distributions': sec_distributions, 'baselines': sec_baselines, 'paired': sec_paired,
         'leak': sec_leak, 'rocktypes': sec_rocktypes, 'spatial': sec_spatial, 'directions': sec_directions, 'main': sec_main}
for s in ALL_SECTIONS:
    if s in WANT:
        print(f'\n=== {s} ==='); FUNCS[s]()
print(f'\nDone. Everything is in ./{OUT}/')
if not HAVE_XGB: print('NOTE: xgboost was not installed; boosting rows used sklearn HistGradientBoosting (rename before reporting).')
