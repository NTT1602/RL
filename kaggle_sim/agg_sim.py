import json, glob, os, re, numpy as np
H = ['aggr@0.1','teacher','commander','crescent','lanchester','hedgehog','zoneeco']
rows = {}
for f in sorted(glob.glob('*/eval.json')):
    run = os.path.normpath(f).split(os.sep)[0]; d = json.load(open(f))
    if 'hard|lanchester' not in d: continue
    log = open(run + '.log').read() if os.path.exists(run + '.log') else ''
    g = re.findall(r'MAT-Dec hard .*final entropy ([\d.]+) / gate at iteration (\w+)', log)
    rows[run] = (d, g[0] if g else ('?', '?'))
print(f"{'run':20s} {'gate':>4s} {'ent':>4s} " + ' '.join(f'{h[:7]:>7s}' for h in H) + '    H7  win7 baseT baseD')
groups = {}
for run, (d, g) in rows.items():
    t = [d['hard|' + h]['term'] for h in H]; w = [d['hard|' + h]['win'] for h in H]
    b = d['hard|base']
    print(f"{run:20s} {g[1]:>4s} {g[0]:>4s} " + ' '.join(f'{x:7.3f}' for x in t) + f"  {np.mean(t):.3f} {np.mean(w):.3f} {b['term']:.3f} {b['death']:.3f}")
    groups.setdefault(run.rsplit('_o', 1)[0], []).append((np.mean(t), np.mean(w), b['term'], [d['hard|'+h]['term'] for h in H]))
print('\nper variant (mean over seeds; individual H7)')
for v, L in groups.items():
    a = np.array([x[0] for x in L])
    print(f"{v:14s} n={len(L)} H7 {a.mean():.3f} ({' '.join(f'{x:.3f}' for x in a)})  win7 {np.mean([x[1] for x in L]):.3f}  base {np.mean([x[2] for x in L]):.3f}  per-opp " + ' '.join(f'{x:.2f}' for x in np.mean([x[3] for x in L],0)))
for run, (d, g) in rows.items():
    if 'easy|base' in d: print(run, {k: (round(v['term'],3), round(v['death'],3)) for k, v in d.items() if 'base' in k or 'easy' in k})
