# 決策規則依前綴長度分組調參（對半切分：一半調、一半評）
import json, os, numpy as np
os.environ['TTMATCH_OOF_DIR'] = 'exp_output/oof_v33'
cells = json.load(open('data-science.ipynb', encoding='utf-8'))['cells']
txt = lambda c: ''.join(c['source'])
find = lambda h: next(txt(c) for c in cells if c['cell_type'] == 'code' and txt(c).startswith(h))
G = {'__name__': '__x__'}
exec(next(txt(c) for c in cells if c['cell_type'] == 'code' and 'WORK_DIR =' in txt(c)), G)
exec(find('# 設定、特徵工程'), G)
c37 = find('# 評估、決策規則與集成')
exec(c37[:c37.index('ev = Evaluator(D)')], G)
ev = G['Evaluator'](G['D'])
z = np.load('exp_output/oof_v33/blends.npz')
plen = ev.base['prefix_len'].to_numpy()
tune, apply, mf1 = G['tune_decision'], G['apply_decision'], G['macro_f1']
for task, cuts in (('p', (1, 2)), ('a', (1, 2))):
    P = z['oof_' + task]; classes = np.asarray(G['TASKS'][task][1]); y = ev.y[task]
    grp = np.digitize(plen, [c + 0.5 for c in cuts])          # 0: len1, 1: len2, 2: len>=3
    base, per = [], []
    for h in (0, 1):
        tr = np.concatenate([s[ev.half[s] != h] for s in ev.sel])
        dec, _ = tune(P[tr], y[tr], classes)
        decs = {g: tune(P[tr[grp[tr] == g]], y[tr[grp[tr] == g]], classes)[0] for g in np.unique(grp)}
        for s in ev.sel:
            v = s[ev.half[s] == h]
            base.append(mf1(y[v], apply(P[v], classes, dec)))
            pred = np.empty(len(v), dtype=int)
            for g, d in decs.items():
                m = grp[v] == g
                pred[m] = apply(P[v][m], classes, d)
            per.append(mf1(y[v], pred))
    print(task, 'global rule', round(np.mean(base), 4), '| per-length rule', round(np.mean(per), 4),
          '| diff', round(np.mean(per) - np.mean(base), 4), '± (sd of diffs)', round(np.std(np.array(per) - np.array(base)), 4), flush=True)
