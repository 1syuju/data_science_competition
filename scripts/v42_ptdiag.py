# 落點同場特徵的變化版：在 test 可見前綴（P_AUG，有標籤）上檢查是否還是負的
import json, os, numpy as np, pandas as pd
from sklearn.metrics import f1_score
os.environ['TTMATCH_OOF_DIR'] = 'exp_output/oof_v41'
cells = json.load(open('data-science.ipynb', encoding='utf-8'))['cells']
code = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
find = lambda h: next(t for t in code if t.startswith(h))
G = {'__name__': '__x__'}
exec(next(t for t in code if 'WORK_DIR =' in t), G)
exec(find('# 設定、特徵工程'), G)
exec(find('# 樹模型'), G)
exec(find('# 落點特徵'), G)
D, N_PNT = G['D'], G['N_PNT']
PB0 = G['P_BASE'].drop(columns=[c for c in G['P_BASE'].columns if c.startswith('mp_')])
PA0 = G['P_AUG'].drop(columns=[c for c in G['P_AUG'].columns if c.startswith('mp_')])
base = G['FEATURES'] + G['_new_cols']
tl, tef = G['_tl'], D['tef']
m = PB0['match'].to_numpy(); um = np.unique(m); rng = np.random.default_rng(0)
is_va = np.isin(m, rng.choice(um, size=len(um)//5, replace=False))
tr_idx, va_idx = np.where(~is_va)[0], np.where(is_va)[0]
fit_idx, stop_idx = G['inner_split'](tr_idx, m)
yb = PB0['next_point'].astype(int).to_numpy(); ya = PA0['next_point'].astype(int).to_numpy()
# 只看和 test 前綴長度相近的列（<=4 拍），對齊正式評估
short = PB0['strikeNumber'].to_numpy()[va_idx] <= 4
f = lambda yt, p: f1_score(yt, p.argmax(1), average='macro')
def run(tag, PB, PA, cols):
    p_va, p_aug = G['_fit_predict']('xgb', N_PNT, PB[cols].iloc[fit_idx], yb[fit_idx], G['_sample_weights'](yb[fit_idx], N_PNT),
                                    PB[cols].iloc[stop_idx], yb[stop_idx], [PB[cols].iloc[va_idx], PA[cols]])
    print(f'{tag:22s} CV {f(yb[va_idx], p_va):.4f} | CV(<=4拍) {f(yb[va_idx][short], p_va[short]):.4f} | test-prefix {f(ya, p_aug):.4f}', flush=True)
run('base', PB0, PA0, base)
def variant(tag, strokes_fn, alpha, keep):
    a = G['_match_player_dist'](PB0, strokes_fn(tl), alpha); b = G['_match_player_dist'](PA0, strokes_fn(tef), alpha)
    cols = [c for c in a.columns if keep(c)]
    run(tag, pd.concat([PB0, a[cols]], axis=1), pd.concat([PA0, b[cols]], axis=1), base + cols)
ident = lambda s: s
noserve = lambda s: s[s['strikeNumber'] > 1]
variant('mp full a10', ident, 10, lambda c: True)
variant('mp noserve a10', noserve, 10, lambda c: True)
variant('mp full a50', ident, 50, lambda c: True)
variant('mp row/col only a10', ident, 10, lambda c: 'row' in c or 'col' in c)
variant('mp noserve row/col a30', noserve, 30, lambda c: 'row' in c or 'col' in c)
