# 原型：同場動作分布依「下一拍拍數」分組（2=接發球、3、>=4）；長度對齊 CV 與 test 前綴都要看
import json, os, numpy as np, pandas as pd
from sklearn.metrics import f1_score
os.environ['TTMATCH_OOF_DIR'] = 'exp_output/oof_v42'
cells = json.load(open('data-science.ipynb', encoding='utf-8'))['cells']
code = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
find = lambda h: next(t for t in code if t.startswith(h))
G = {'__name__': '__x__'}
exec(next(t for t in code if 'WORK_DIR =' in t), G)
exec(find('# 設定、特徵工程'), G)
exec(find('# 樹模型'), G)
exec(find('# 落點特徵'), G)
D, NA = G['D'], G['N_ACT']
PB, PA, tl, tef = G['P_BASE'], G['P_AUG'], G['_tl'], D['tef']
bucket = lambda sn: np.minimum(np.asarray(sn, int), 4)     # 這一拍的拍數（2、3、4+）

def bucket_dist(rows, strokes, alpha=10.0):
    s = strokes.loc[strokes['actionId'].astype(int) < NA, ['match', 'rally_uid', 'gamePlayerId', 'actionId', 'strikeNumber']].copy()
    s['b'] = bucket(s['strikeNumber']); s['actionId'] = s['actionId'].astype(int)
    prior = np.bincount(s['actionId'], minlength=NA) / len(s)
    cm = pd.crosstab([s['match'], s['gamePlayerId'], s['b']], s['actionId']).reindex(columns=range(NA), fill_value=0)
    cr = pd.crosstab([s['rally_uid'], s['gamePlayerId'], s['b']], s['actionId']).reindex(columns=range(NA), fill_value=0)
    rb = bucket(rows['strikeNumber'].to_numpy() + 1)
    im = cm.index.get_indexer(pd.MultiIndex.from_arrays([rows['match'].to_numpy(), rows['next_player'].to_numpy(), rb]))
    ir = cr.index.get_indexer(pd.MultiIndex.from_arrays([rows['rally_uid'].to_numpy(), rows['next_player'].to_numpy(), rb]))
    c = np.where(im[:, None] >= 0, cm.to_numpy()[np.maximum(im, 0)], 0).astype(float)
    c -= np.where(ir[:, None] >= 0, cr.to_numpy()[np.maximum(ir, 0)], 0)
    n = c.sum(1, keepdims=True)
    out = pd.DataFrame((c + alpha * prior) / (n + alpha), columns=[f'mb_a{j}' for j in range(NA)], index=rows.index)
    out['mb_n'] = n[:, 0]
    return out

PB = pd.concat([PB, bucket_dist(PB, tl)], axis=1); PA = pd.concat([PA, bucket_dist(PA, tef)], axis=1)
MB = [c for c in PB.columns if c.startswith('mb_')]
print('mb_n train', PB['mb_n'].mean().round(1), '| aug', PA['mb_n'].mean().round(1))
cur = G['FEATURES'] + G['_new_cols'] + G['MP_COLS'] + G['MA_COLS']
m = PB['match'].to_numpy(); um = np.unique(m)
y = PB['next_action'].astype(int).to_numpy(); ya = PA['next_action'].astype(int).to_numpy()
f = lambda yt, p: f1_score(yt, p.argmax(1), average='macro')
for rep in range(2):
    rng = np.random.default_rng(rep)
    is_va = np.isin(m, rng.choice(um, size=len(um)//5, replace=False))
    tr_idx, va_idx = np.where(~is_va)[0], np.where(is_va)[0]
    fit_idx, stop_idx = G['inner_split'](tr_idx, m)
    short = PB['strikeNumber'].to_numpy()[va_idx] <= 4
    for tag, cols in (('v42 cols', cur), ('+bucket', cur + MB)):
        p_va, p_aug = G['_fit_predict']('xgb', NA, PB[cols].iloc[fit_idx], y[fit_idx], G['_sample_weights'](y[fit_idx], NA),
                                        PB[cols].iloc[stop_idx], y[stop_idx], [PB[cols].iloc[va_idx], PA[cols]])
        print(f'split{rep} {tag:9s} CV(<=4拍) {f(y[va_idx][short], p_va[short]):.4f} | test-prefix {f(ya, p_aug):.4f}', flush=True)
