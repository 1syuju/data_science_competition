# point 拆成 P(end) 與 P(zone | 非結束) 各自貪婪混合，再組合
import json, os, time, numpy as np
from pathlib import Path
os.environ['TTMATCH_OOF_DIR'] = 'exp_output/oof_v26'
cells = json.load(open('data-science.ipynb', encoding='utf-8'))['cells']
txt = lambda c: ''.join(c['source'])
find = lambda h: next(txt(c) for c in cells if c['cell_type'] == 'code' and txt(c).startswith(h))
G = {'__name__': '__x__'}
exec(next(txt(c) for c in cells if c['cell_type'] == 'code' and 'WORK_DIR =' in txt(c)), G)
exec(find('# 設定、特徵工程'), G)
c37 = find('# 評估、決策規則與集成')
exec(c37[:c37.index('ev = Evaluator(D)')], G)
ev = G['Evaluator'](G['D'])
BG = G['BLEND_GRID']; MG = G['MIN_GAIN']
loaded = {f.stem: dict(np.load(f)) for f in sorted(Path('exp_output/oof_v26').glob('*.npz')) if f.stem != 'blends'}
for name in [n[:-3] for n in list(loaded) if n.endswith('_s2')]:
    if name in loaded:
        a, b = loaded.pop(name), loaded.pop(f'{name}_s2')
        loaded[name] = {k: (a[k] + b[k]) / 2 for k in a}
names = [n for n, z in loaded.items() if 'oof_p' in z]
assert G['POINT_CLASSES'][0] == 0
def split(p):
    pe = p[:, 0]; q = p[:, 1:] / np.clip(p[:, 1:].sum(1, keepdims=True), 1e-9, None)
    return pe, q
E = {n: split(loaded[n]['oof_p']) for n in names}
comb = lambda pe, q: np.concatenate([pe[:, None], (1 - pe)[:, None] * q], 1)
base = np.load('exp_output/oof_v26/blends.npz')['oof_p']
pe0, q0 = split(base)
f = lambda p: ev.f1(p, 'p', quick=True)
print('base blend quick', round(f(base), 4), 'full', round(ev.f1(base, 'p'), 4), flush=True)

def greedy(get, other, which):
    cur = None; sc = -1; rec = []
    single = {n: f(comb(get(n), other) if which == 'e' else comb(other, get(n))) for n in names}
    best = max(single, key=single.get); cur = get(best).copy(); sc = single[best]; rec = [(best, 1.0)]
    rem = [n for n in names if n != best]
    while rem:
        s, n, w = max(((f(comb((1-w)*cur + w*get(n), other) if which == 'e' else comb(other, (1-w)*cur + w*get(n))), n, w)
                       for n in rem for w in BG), key=lambda t: t[0])
        if s < sc + MG: break
        cur = (1-w)*cur + w*get(n); rec = [(m, c*(1-w)) for m, c in rec] + [(n, w)]; sc = s; rem.remove(n)
    print(which, round(sc, 4), [(m, round(c, 3)) for m, c in rec], flush=True)
    return cur
t0 = time.time()
pe1 = greedy(lambda n: E[n][0], q0, 'e')
q1 = greedy(lambda n: E[n][1], pe1, 'q')
pe2 = greedy(lambda n: E[n][0], q1, 'e')
for lab, p in (('pe1+q0', comb(pe1, q0)), ('pe1+q1', comb(pe1, q1)), ('pe2+q1', comb(pe2, q1))):
    print(lab, 'full', round(ev.f1(p, 'p'), 4), flush=True)
print(f'{time.time()-t0:.0f}s')
