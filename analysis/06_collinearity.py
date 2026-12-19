"""Collinearity between ln(1 + built-up fraction) and ln(1 + height), pooled and by sub-region:
raw and two-way demeaned correlations, within-pixel correlations, within-variation shares, and joint
versus single-regressor models.
Outputs: output/collinearity_summary.csv, output/06_collinearity.txt
"""
import sys, warnings
import numpy as np, pandas as pd
from linearmodels.panel import PanelOLS

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from paths import PANEL, PIXELS, OUT as OUT_DIR
OUT = OUT_DIR / '06_collinearity.txt'
CSV = OUT_DIR / 'collinearity_summary.csv'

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
panel = panel.dropna(subset=['lco2', 'ln_urban', 'ln_height'])   # same sample as main models

PERIODS = [('Full', 2001, 2018), ('Early', 2001, 2009), ('Late', 2010, 2018)]
X = ['ln_urban', 'ln_height']


def twoway_demean(df, cols, tol=1e-10, max_iter=200):
    """Alternating projections: remove pixel and year means (works for unbalanced panels)."""
    d = df[cols].astype(float).copy()
    for _ in range(max_iter):
        old = d.values.copy()
        d = d - d.groupby(df['pixel_id']).transform('mean')
        d = d - d.groupby(df['year']).transform('mean')
        if np.max(np.abs(d.values - old)) < tol:
            break
    return d


def fit(df, xs):
    fe = df.set_index(['pixel_id', 'year'])
    r = PanelOLS(fe['lco2'], fe[xs], entity_effects=True, time_effects=True,
                 drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
    return r


def sig(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '†' if p < 0.1 else ''


def fmt(r, v):
    if r is None or v not in r.params:
        return f'{"n/a":>16}'
    return f'{r.params[v]:>8.3f}{sig(r.pvalues[v]):<3}({r.std_errors[v]:.3f})'


def analyse(df, label):
    rows = []
    for pname, y0, y1 in PERIODS:
        sub = df[(df.year >= y0) & (df.year <= y1)]
        if sub['pixel_id'].nunique() < 20:
            continue
        r_raw = sub[X].corr().iloc[0, 1]
        dm = twoway_demean(sub, X)
        r_w = dm.corr().iloc[0, 1]
        vif = 1 / (1 - r_w ** 2)
        share_u = dm['ln_urban'].std() / sub['ln_urban'].std()
        share_h = dm['ln_height'].std() / sub['ln_height'].std()

        # within-pixel time-series correlation (pixels with variation in both)
        g = sub.groupby('pixel_id')
        sd = g[X].std()
        ok = sd.index[(sd['ln_urban'] > 1e-9) & (sd['ln_height'] > 1e-9)]
        pc = sub[sub.pixel_id.isin(ok)].groupby('pixel_id')[X].apply(
            lambda t: t['ln_urban'].corr(t['ln_height']))
        no_u = 1 - (sd['ln_urban'] > 1e-9).mean()

        try:
            rj = fit(sub, X); ru = fit(sub, ['ln_urban']); rh = fit(sub, ['ln_height'])
        except Exception:
            rj = ru = rh = None
        rows.append(dict(
            group=label, period=pname, n_pix=sub.pixel_id.nunique(), nobs=len(sub),
            r_raw=r_raw, r_within=r_w, vif_within=vif,
            within_share_urban=share_u, within_share_height=share_h,
            pix_no_urban_change=no_u,
            pixcorr_median=pc.median() if len(pc) else np.nan,
            pixcorr_share_gt08=(pc.abs() > 0.8).mean() if len(pc) else np.nan,
            b_urban_joint=rj.params['ln_urban'] if rj is not None else np.nan,
            p_urban_joint=rj.pvalues['ln_urban'] if rj is not None else np.nan,
            b_urban_only=ru.params['ln_urban'] if ru is not None else np.nan,
            p_urban_only=ru.pvalues['ln_urban'] if ru is not None else np.nan,
            b_height_joint=rj.params['ln_height'] if rj is not None else np.nan,
            p_height_joint=rj.pvalues['ln_height'] if rj is not None else np.nan,
            b_height_only=rh.params['ln_height'] if rh is not None else np.nan,
            p_height_only=rh.pvalues['ln_height'] if rh is not None else np.nan,
        ))
        log(f'  {label[:24]:<24} {pname:<5} n_pix={sub.pixel_id.nunique():>5}  '
            f'r_raw={r_raw:>6.3f}  r_within={r_w:>6.3f}  VIF={vif:>5.2f}  '
            f'within-share u={share_u:.2f} h={share_h:.2f}  '
            f'pix-corr med={rows[-1]["pixcorr_median"]:>5.2f} |r|>.8={rows[-1]["pixcorr_share_gt08"]:.0%}  '
            f'no-urban-change={no_u:.0%}')
        log(f'  {"":<24} {"":<5} β_urban joint {fmt(rj, "ln_urban")}  only {fmt(ru, "ln_urban")}   '
            f'β_height joint {fmt(rj, "ln_height")}  only {fmt(rh, "ln_height")}')
    return rows


log('=' * 100)
log('Collinearity check: ln(1+urban_frac) vs ln(1+height_m)')
log('  r_within / VIF use regressors after removing pixel and year means (the variation the FE model uses)')
log('  "only" = single-regressor model with the same pixel + year FE and pixel-clustered SE')
log('=' * 100)

all_rows = []
log('\n[Pooled]')
all_rows += analyse(panel, 'Pooled')
log('\n[By region]')
for reg in sorted(panel['region'].dropna().unique()):
    all_rows += analyse(panel[panel.region == reg], reg)

out = pd.DataFrame(all_rows)
out.to_csv(CSV, index=False)

# summary
log('\n' + '=' * 100)
log('Summary')
log(f'  max VIF (within) across all cells: {out.vif_within.max():.2f} '
    f'({out.loc[out.vif_within.idxmax(), "group"]}, {out.loc[out.vif_within.idxmax(), "period"]})')
log(f'  cells with VIF > 2.5: {(out.vif_within > 2.5).sum()} of {len(out)};  > 5: {(out.vif_within > 5).sum()}')
flip = out[(out.p_height_joint < 0.05) & (out.p_height_only < 0.05)]
same = (np.sign(flip.b_height_joint) == np.sign(flip.b_height_only)).mean() if len(flip) else np.nan
log(f'  height sign unchanged when urban is dropped (cells significant in both models): {same:.0%} of {len(flip)}')
sigj = out[out.p_height_joint < 0.05]
lost = ((sigj.p_height_only >= 0.05) | (np.sign(sigj.b_height_only) != np.sign(sigj.b_height_joint))).sum()
log(f'  significant joint-model height estimates that lose significance or flip sign alone: {lost} of {len(sigj)}')
log(f'\nSaved: {CSV}')
