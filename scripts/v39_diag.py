# 診斷：同場特徵在 CV（train 模擬）與 test 可見前綴（P_AUG，有標籤）上的增益是否一致
import json, os, numpy as np, pandas as pd
from sklearn.metrics import f1_score
os.environ['TTMATCH_OOF_DIR'] = 'exp_output/oof_v39'
cells = json.load(open('data-science.ipynb', encoding='utf-8'))['cells']
code = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
find = lambda h: next(t for t in code if t.startswith(h))
G = {'__name__': '__x__'}
exec(next(t for t in code if 'WORK_DIR =' in t), G)
exec(find('# 設定、特徵工程'), G)
exec(find('# 樹模型'), G)
exec(find('# 落點特徵'), G)
PB, PA, NA = G['P_BASE'], G['P_AUG'], G['N_ACT']
base = G['FEATURES'] + G['_new_cols']; full = base + G['MP_COLS'] + G['MA_COLS']
print('P_AUG rows', len(PA), '| ma_n train', PB['ma_n'].mean().round(1), 'aug', PA['ma_n'].mean().round(1))
# 只看 test 前綴長度範圍內的 train 列，讓兩邊可比
m = PB['match'].to_numpy(); um = np.unique(m); rng = np.random.default_rng(0)
va_m = rng.choice(um, size=len(um)//5, replace=False)
is_va = np.isin(m, va_m)
tr_idx = np.where(~is_va)[0]; va_idx = np.where(is_va)[0]
fit_idx, stop_idx = G['inner_split'](tr_idx, m)
y = PB['next_action'].astype(int).to_numpy(); ya = PA['next_action'].astype(int).to_numpy()
for tgt, yb, yaa, C in (('action', y, ya, NA), ('point', PB['next_point'].astype(int).to_numpy(), PA['next_point'].astype(int).to_numpy(), G['N_PNT'])):
    for name, cols in (('base', base), ('+match', full)):
        Xf = PB[cols].iloc[fit_idx]
        p_va, p_aug = G['_fit_predict']('xgb', C, Xf, yb[fit_idx], G['_sample_weights'](yb[fit_idx], C),
                                        PB[cols].iloc[stop_idx], yb[stop_idx], [PB[cols].iloc[va_idx], PA[cols]])
        f = lambda yt, p: f1_score(yt, p.argmax(1), average='macro')
        print(f'{tgt:6s} {name:7s} CV-holdout F1 {f(yb[va_idx], p_va):.4f} | test-prefix F1 {f(yaa, p_aug):.4f}', flush=True)
