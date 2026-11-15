# 原型：勝方後驗中「看不到的回合」改用選手實力（其他局的得分比例）取代 0.5
import json, os, sys, numpy as np, pandas as pd
from pathlib import Path
os.environ['TTMATCH_OOF_DIR'] = 'exp_output/oof_v49'
SP = Path(sys.argv[1])
cells = json.load(open('data-science.ipynb', encoding='utf-8'))['cells']
code = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
find = lambda h: next(t for t in code if t.startswith(h))
G = {'__name__': '__x__'}
exec(next(t for t in code if 'WORK_DIR =' in t), G)
exec(find('# 設定、特徵工程'), G)
G['OUT_DIR'] = SP; G['VERSION'] = 'proto'
for h in ('# 樹模型', '# 序列模型', '# 訓練各方法', '# 落點特徵', '# 落點模型', '# 多 seed 的序列模型', '# 遮蔽選手 ID 的模型', '# 評估、決策規則與集成'):
    exec(find(h), G)
c39 = find('# v12')
exec(c39[:c39.index('all_sel = np.concatenate')], G)
ev, base, tp, train, test = G['ev'], G['base'], G['tp'], G['train'], G['test']
w_oof = G['BLENDS']['w'][0]
k_tr, n_tr, info_tr = G['k_tr'], G['n_tr'], G['info_tr']

def strength(df, rows):
    """每列：目前回合發球者在「同場其他局」的得分比例（用各局最後可見回合的比分）。"""
    rt = G['_rally_table'](df)
    last = rt.sort_values('rally_id').groupby(['match', 'numberGame']).tail(1)
    # 各局：發球者與接發球者的得分
    pts = {}
    for m, g, srv, pair, a, b in zip(last['match'], last['numberGame'], last['server'], last['pair'], last['srv_score'], last['rcv_score']):
        other = [p for p in pair if p != srv]
        if not other: continue
        pts[(m, g, srv)] = a; pts[(m, g, other[0])] = b
    tab = pd.Series(pts); tab.index.names = ['match', 'game', 'player']
    tot = tab.groupby(['match', 'player']).sum()
    totg = tab.groupby(['match', 'game', 'player']).sum()
    first = df.sort_values(['rally_uid', 'strikeNumber']).groupby('rally_uid').first()
    r = first.loc[rows['rally_uid'].to_numpy()]
    out = np.full(len(r), np.nan)
    for i, (m, g, s, o) in enumerate(zip(r['match'], r['numberGame'], r['gamePlayerId'], r['gamePlayerOtherId'])):
        a = tot.get((m, s), 0) - totg.get((m, g, s), 0); b = tot.get((m, o), 0) - totg.get((m, g, o), 0)
        out[i] = (a + 5) / (a + b + 10)          # 向 0.5 收縮
    return out

p_tr = strength(train, base)
print('strength train mean/std', np.nanmean(p_tr).round(3), np.nanstd(p_tr).round(3))
def post(p_w, k, n, info, p):
    L1 = np.where(info, k * (1 - p), 1.0); L0 = np.where(info, (n - k) * p, 1.0)
    return p_w * L1 / (p_w * L1 + (1 - p_w) * L0)
print('AUC 0.5 假設 :', round(ev.auc(G['win_posterior'](w_oof, k_tr, n_tr, info_tr)), 4))
for shrink in (1.0, 0.5):
    p = 0.5 + shrink * (p_tr - 0.5)
    print(f'AUC 實力 shrink={shrink}:', round(ev.auc(post(w_oof, k_tr, n_tr, info_tr, p)), 4))
# 也試：把實力當作先驗的一部分（p_w 與實力混合）
for lam in (0.3, 0.6):
    pw = 1 / (1 + np.exp(-(np.log(w_oof / (1 - w_oof)) + lam * np.log(p_tr / (1 - p_tr)))))
    print(f'AUC 先驗加實力 lam={lam}:', round(ev.auc(post(pw, k_tr, n_tr, info_tr, p_tr)), 4))
