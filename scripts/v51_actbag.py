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
# 原型：action 決策規則也用 bagging（和 v18 的 point 相同做法）
TASKS, macro_f1, apply_decision = G['TASKS'], G['macro_f1'], G['apply_decision']
a_oof = G['BLENDS']['a'][0]
def f1_bagged(probs, task, B):
    classes, y, scores = TASKS[task][1], ev.y[task], []
    for h in (0, 1):
        tune_idx = np.concatenate([s[ev.half[s] != h] for s in ev.sel])
        dec = G['tune_decision_bagged'](probs, y, classes, tune_idx, B=B, seed=G['SEED'] + h)
        scores += [macro_f1(y[s[ev.half[s] == h]], apply_decision(probs[s[ev.half[s] == h]], classes, dec)) for s in ev.sel]
    return float(np.mean(scores))
print('action 單次決策規則  :', round(ev.f1(a_oof, 'a'), 4))
for B in (5, 10, 20):
    print(f'action bagging x{B}:', round(f1_bagged(a_oof, 'a', B), 4), flush=True)
