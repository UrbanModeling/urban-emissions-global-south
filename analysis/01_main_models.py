"""Main two-way fixed-effects models and their robustness to fixed effects and standard errors.

Fixed effects (all with pixel FE): S0 year, S1 region x year, S2 country x year (main), S3 city x year.
Standard errors: pixel cluster, city cluster (main), two-way city and year cluster, Driscoll-Kraay,
Conley spatial HAC (uniform kernel 50 / 100 / 250 km within year, plus within-pixel serial correlation).
Pooled sample and the 12 sub-regions, for 2001-2018, 2001-2009 and 2010-2018.
Outputs: output/fe_se_robustness_pooled.csv, output/fe_se_robustness_region.csv, output/01_main_models.txt
"""
import sys, warnings
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.neighbors import BallTree
from linearmodels.panel import PanelOLS

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from paths import PANEL, PIXELS, OUT as OUT_DIR
OUT  = OUT_DIR / '01_main_models.txt'
CSVP = OUT_DIR / 'fe_se_robustness_pooled.csv'
CSVR = OUT_DIR / 'fe_se_robustness_region.csv'

LOG = open(OUT, 'w', encoding='utf-8')
def log(*a): print(*a); print(*a, file=LOG)

panel  = pd.read_pickle(PANEL)
pixels = pd.read_pickle(PIXELS)
pix_idx = pixels[['row', 'col']].drop_duplicates().reset_index(drop=True)
pix_idx['pixel_id'] = np.arange(len(pix_idx))
panel = panel.merge(pix_idx, on=['row', 'col'], how='left')
panel['lco2']      = np.log1p(panel['co2_kt'])
panel['ln_urban']  = np.log1p(panel['urban_frac'])
panel['ln_height'] = np.log1p(panel['height_m'])
panel = panel.dropna(subset=['lco2', 'ln_urban', 'ln_height']).reset_index(drop=True)
panel['city'] = panel['city_id'].astype(int)
panel['region_year']  = panel['region'].astype(str) + '_' + panel['year'].astype(str)
panel['country_year'] = panel['country'].astype(str) + '_' + panel['year'].astype(str)
panel['city_year']    = panel['city'].astype(str) + '_' + panel['year'].astype(str)

PERIODS = [('Full', 2001, 2018), ('Early', 2001, 2009), ('Late', 2010, 2018)]
X = ['ln_urban', 'ln_height']
FE_SPECS = [('S0 year', 'year'), ('S1 region×year', 'region_year'),
            ('S2 country×year', 'country_year'), ('S3 city×year', 'city_year')]
CONLEY_KM = [50, 100, 250]
R_EARTH = 6371.0

# spatial weight matrices on the pixel grid (pixel_id → lat/lon), built once
coords = panel.groupby('pixel_id')[['pixel_lat', 'pixel_lon']].first()
tree = BallTree(np.radians(coords.values), metric='haversine')
pid_pos = pd.Series(np.arange(len(coords)), index=coords.index)
W = {}
for km in CONLEY_KM:
    ind = tree.query_radius(np.radians(coords.values), r=km / R_EARTH)
    r = np.repeat(np.arange(len(ind)), [len(i) for i in ind])
    c = np.concatenate(ind)
    W[km] = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(coords), len(coords)))


def absorb(df, cols, groups, tol=1e-9, max_iter=500):
    """Residualize cols on several sets of fixed effects by alternating projections."""
    d = df[cols].astype(float).copy()
    for _ in range(max_iter):
        old = d.values.copy()
        for g in groups:
            d = d - d.groupby(df[g].values).transform('mean')
        if np.max(np.abs(d.values - old)) < tol:
            break
    return d


def conley_se(df, Xd, e, bread, km):
    """Spatial HAC (uniform kernel, within year) + within-pixel serial correlation (all lags)."""
    S = Xd * e[:, None]                                   # n × k scores
    k = S.shape[1]
    pos = pid_pos.loc[df['pixel_id'].values].values
    meat = np.zeros((k, k))
    for yr, idx in df.groupby('year').indices.items():
        St = np.zeros((len(coords), k))
        St[pos[idx]] = S[idx]
        meat += St.T @ (W[km] @ St)                       # includes i = j terms
    # within-pixel, across years (i = j, t ≠ s)
    Sp = pd.DataFrame(S).groupby(df['pixel_id'].values).sum().values
    meat += Sp.T @ Sp - S.T @ S
    V = bread @ meat @ bread
    return np.sqrt(np.diag(V))


def fit_all(df, fe_col):
    """β plus a set of SEs for one sample and one FE specification."""
    fe = df.set_index(['pixel_id', 'year'])
    other = fe[[fe_col]] if fe_col != 'year' else None
    kw = dict(entity_effects=True, time_effects=(fe_col == 'year'), drop_absorbed=True)
    if other is not None:
        kw['other_effects'] = other
    mod = PanelOLS(fe['lco2'], fe[X], **kw)
    out = {}
    r = mod.fit(cov_type='clustered', cluster_entity=True)
    beta = r.params.values
    out['pixel cluster'] = r.std_errors.values
    out['city cluster'] = mod.fit(cov_type='clustered', clusters=fe[['city']]).std_errors.values
    cy = fe[['city']].copy(); cy['yr'] = fe.index.get_level_values('year')
    out['city+year cluster'] = mod.fit(cov_type='clustered', clusters=cy).std_errors.values
    out['Driscoll–Kraay'] = mod.fit(cov_type='kernel').std_errors.values

    # Conley: residualize on the same FE, check β, then spatial HAC
    groups = ['pixel_id', fe_col]
    d = absorb(df, ['lco2'] + X, groups)
    Xd = d[X].values; yd = d['lco2'].values
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    b2 = XtX_inv @ Xd.T @ yd
    assert np.allclose(b2, beta, rtol=1e-4, atol=1e-6), (b2, beta)
    e = yd - Xd @ b2
    for km in CONLEY_KM:
        out[f'Conley {km} km'] = conley_se(df, Xd, e, XtX_inv, km)
    return beta, out, r.nobs


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '†' if p < 0.1 else ''


def pval(b, se, dof):
    return 2 * stats.t.sf(abs(b / se), dof)


log('=' * 110)
log('Fixed-effect and standard-error robustness')
log('  Pooled sample; β with SE and significance under each SE type. p from t with dof = n_clusters − 1')
log('  where clustered, otherwise normal approx. (Conley: within-year spatial kernel + within-pixel serial)')
log('=' * 110)

n_city = panel['city'].nunique()
rows = []
for spec, fe_col in FE_SPECS:
    log(f'\n[{spec}]')
    for pname, y0, y1 in PERIODS:
        sub = panel[(panel.year >= y0) & (panel.year <= y1)].reset_index(drop=True)
        beta, ses, nobs = fit_all(sub, fe_col)
        n_years = sub.year.nunique()
        line_u, line_h = [], []
        for se_name, se in ses.items():
            dof = {'city cluster': n_city - 1, 'city+year cluster': min(n_city, n_years) - 1,
                   'Driscoll–Kraay': n_years - 1}.get(se_name, 1e6)
            pu, ph = pval(beta[0], se[0], dof), pval(beta[1], se[1], dof)
            rows.append(dict(fe=spec, period=pname, se_type=se_name, nobs=nobs,
                             b_urban=beta[0], se_urban=se[0], p_urban=pu,
                             b_height=beta[1], se_height=se[1], p_height=ph))
            line_u.append(f'{se[0]:.3f}{stars(pu):<3}')
            line_h.append(f'{se[1]:.3f}{stars(ph):<3}')
        log(f'  {pname:<5} N={nobs:>7,}  β_urban={beta[0]:>7.3f}  SE: ' + '  '.join(line_u))
        log(f'  {"":<5} {"":>9}  β_height={beta[1]:>6.3f}  SE: ' + '  '.join(line_h))
    log('  SE order: ' + ' | '.join(ses.keys()))

pooled = pd.DataFrame(rows)
pooled.to_csv(CSVP, index=False)

# ── regions: country×year FE and conservative SEs ────────────────────────────
log('\n' + '=' * 110)
log('Regions × periods (36 cells): significant (p<0.05) counts')
log('=' * 110)
rrows = []
for reg in sorted(panel.region.dropna().unique()):
    for pname, y0, y1 in PERIODS:
        sub = panel[(panel.region == reg) & (panel.year >= y0) & (panel.year <= y1)].reset_index(drop=True)
        if sub.pixel_id.nunique() < 20:
            continue
        for spec, fe_col in [FE_SPECS[0], FE_SPECS[2]]:
            if spec.startswith('S2') and sub.country.nunique() < 2:
                fe_col_use = 'year'                        # single-country region: same as S0
            else:
                fe_col_use = fe_col
            beta, ses, nobs = fit_all(sub, fe_col_use)
            nc = sub.city.nunique()
            for se_name, se in ses.items():
                dof = {'city cluster': nc - 1, 'city+year cluster': min(nc, sub.year.nunique()) - 1,
                       'Driscoll–Kraay': sub.year.nunique() - 1}.get(se_name, 1e6)
                rrows.append(dict(region=reg, period=pname, fe=spec, se_type=se_name, n_city=nc,
                                  b_urban=beta[0], se_urban=se[0], p_urban=pval(beta[0], se[0], dof),
                                  b_height=beta[1], se_height=se[1], p_height=pval(beta[1], se[1], dof)))
region = pd.DataFrame(rrows)
region.to_csv(CSVR, index=False)

log(f"  {'FE':<16} {'SE':<20} {'urban +':>7} {'urban −':>7} {'height +':>8} {'height −':>8}")
for (spec, se_name), o in region.groupby(['fe', 'se_type'], sort=False):
    log(f"  {spec:<16} {se_name:<20} "
        f"{((o.p_urban < .05) & (o.b_urban > 0)).sum():>7} {((o.p_urban < .05) & (o.b_urban < 0)).sum():>7} "
        f"{((o.p_height < .05) & (o.b_height > 0)).sum():>8} {((o.p_height < .05) & (o.b_height < 0)).sum():>8}")
log(f'\nSaved: {CSVP}\n       {CSVR}')
