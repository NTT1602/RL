"""Builds ladder.ipynb from the cell sources below."""
import json
import sys

OUT = sys.argv[1]

cells = []


def md(src):
    cells.append(dict(cell_type="markdown", metadata={}, source=src.strip("\n").splitlines(True)))


def code(src):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                      source=src.strip("\n").splitlines(True)))


md(r"""
# Team ladder - which policy do we nominate for Subtask B?

Drop any exported policy (`.pt`, TorchScript `(N,13,13,7) -> (N,21)`) into the candidate folders and run
the notebook top to bottom. Each **new** file (identified by its SHA-256) is played on the **hard** setting,
as red, against a fixed panel, and gets the Subtask-B score

$$S_B = \frac{1}{|\mathcal B|}\sum_{b\in\mathcal B}\Big[0.8\,(W_b + 0.5\,D_b) + 0.2\,\frac{k_b - d_b + 100}{200}\Big]$$

computed over that panel (`S_B_fixed`), with a 95% bootstrap interval. It then plays the current
**champion** head to head, once on each side: the engine is not side-symmetric (in mirror matches
base-vs-base favours red, heuristic-vs-heuristic favours blue), so a one-sided duel would be biased.
Panel games keep the candidate on red, exactly as in Subtask B.

The heuristics are not easy opponents: `heur_aggressive` and `heur_zone` beat the staff base 20/20
(focus fire on the weakest adjacent enemy). The `staff_base` reference row shows where the base itself lands.

* **Seeds:** validation seeds `VAL_SEED + k`. The official `EVAL_SEED` episodes are never used to choose a policy.
* **Promotion:** a candidate becomes champion when its `S_B_fixed` beats the champion's by `PROMOTE_MARGIN`
  **and** its head-to-head term against the champion is at least `H2H_MIN` (0.5 = even).
  Higher `S_B_fixed` but a lost head-to-head is recorded as *contested*.
* **Nominee** = the champion at the end of the notebook.
* **Persistence:** results and a frozen copy of every ranked policy live in `LADDER_DIR`. On Kaggle, save the
  notebook version, attach its output as an input next time and point `LADDER_IN` to it.

Shared code (opponents, parallel evaluation, S_B): `bz_league.py`.
""")

md("## 1. Environment setup (same as the starter kit)")
code(r"""
import os, sys, shutil, subprocess
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'magent2==0.3.4'], check=True)
BZ_GIT = os.environ.get('BZ_GIT', '')
BZ_SRC = os.environ.get('BZ_SRC', '')
candidates = ([Path(BZ_SRC) / 'setup.py'] if BZ_SRC else [])
if Path('/kaggle/input/datasets/kimanh2002/battle-zones').exists():
    candidates += list(Path('/kaggle/input/datasets/kimanh2002/battle-zones').rglob('setup.py'))
candidates += [Path('../battle_zones/setup.py'), Path('./battle_zones/setup.py'), Path('./setup.py')]
valid = [p for p in candidates if p.is_file() and (p.parent / 'battle_zones' / '__init__.py').exists()]
try:
    import battle_zones  # already installed (local machine, re-run)
    target = None
except ImportError:
    if valid:
        tmp = Path('/tmp/battle_zones_source')
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(valid[0].parent, tmp)
        target = str(tmp)
    elif BZ_GIT:
        target = BZ_GIT
    else:
        raise FileNotFoundError('Attach the course battle_zones dataset (with setup.py), or set BZ_SRC/BZ_GIT')
if target:
    print('Installing from:', target)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', target], check=True)
""")

md("## 2. Imports and the shared module")
code(r"""
import glob, hashlib, json, datetime, time
import numpy as np
import pandas as pd
import torch
import battle_zones as bz


def find_module(name='bz_league.py'):
    paths = [os.environ.get('BZ_LEAGUE_PATH', ''), f'./{name}', f'../{name}']
    for pattern in (f'/kaggle/input/*/{name}', f'/kaggle/input/*/*/{name}', f'/kaggle/input/*/*/*/{name}',
                    f'/kaggle/usr/lib/*/{name}'):
        paths += sorted(glob.glob(pattern))
    for p in paths:
        if p and Path(p).is_file():
            return Path(p).resolve()
    raise FileNotFoundError(f'{name} not found: attach it as a dataset / utility script or set BZ_LEAGUE_PATH')


module_path = find_module()
sys.path.insert(0, str(module_path.parent))
import bz_league as L

print('bz_league from', module_path)
print('battle_zones', bz.__version__, '| torch', torch.__version__, '| CPUs', os.cpu_count())
""")

md("## 3. Configuration")
code(r"""
OUT_DIR = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('./outputs')
LADDER_DIR = OUT_DIR / 'ladder'
LADDER_IN = os.environ.get('LADDER_IN', '')    # folder holding a previous ladder.json (+ policies/)

SETTING = 'hard'          # Subtask B is played on hard only
N_EPISODES = 50           # per opponent, as in Subtask B (use 20 for a quick look)
VAL_SEED = 31_415_000     # validation seeds VAL_SEED + k, disjoint from the official EVAL_SEED
MAX_CYCLES = 500
N_WORKERS = os.cpu_count() or 2

PROMOTE_MARGIN = 0.0      # candidate S_B_fixed must exceed the champion's by this much ...
H2H_MIN = 0.5             # ... and its head-to-head term against the champion must reach this
REEVALUATE = False        # True: re-run every ranked policy when the protocol (seeds, panel, ...) changed

# Staff base policy (same search as the kit, plus a local copy)
BASE_POLICY_PATH = os.environ.get('BASE_POLICY_PATH', '')
for pattern in ('/kaggle/input/models/kimanh2002/base-policy/**/base_policy_hard.pt',
                '/kaggle/input/**/base_policy_hard.pt', './base_policy_hard.pt'):
    if BASE_POLICY_PATH:
        break
    found = sorted(glob.glob(pattern, recursive=True))
    BASE_POLICY_PATH = found[0] if found else ''
assert BASE_POLICY_PATH and Path(BASE_POLICY_PATH).is_file(), 'the panel needs base_policy_hard.pt'
print('Base policy:', BASE_POLICY_PATH)

# Candidates: every .pt matched by these globs is ranked once (name = file stem, algo = prefix before '_').
CANDIDATE_GLOBS = ['/kaggle/input/team-policies/**/*.pt', './candidates/*.pt']
# Optional explicit entries, to give a name, an owner or notes:
CANDIDATES = [
    # dict(path='/kaggle/input/team-policies/mappo_league_v2_hard.pt', name='mappo_league_v2',
    #      algo='mappo', owner='...', notes='PFSP league, 30 min'),
]
INCLUDE_BASE_AS_ENTRY = True   # rank the staff base itself as a reference row (not nominable)

# Fixed panel: S_B_fixed is the mean of the per-opponent terms. Changing it changes the protocol.
PANEL = {
    'base':            dict(kind='torchscript', path=BASE_POLICY_PATH),
    'base_vflip':      dict(kind='torchscript', path=BASE_POLICY_PATH, vflip=True),
    'heur_aggressive': dict(kind='heuristic', mode='aggressive'),
    'heur_hold':       dict(kind='heuristic', mode='hold'),
    'heur_zone':       dict(kind='heuristic', mode='zone'),
}

SEEDS = L.validation_seeds(N_EPISODES, base=VAL_SEED)
print(f'{len(PANEL)} panel opponents x {N_EPISODES} episodes, seeds {SEEDS[0]}..{SEEDS[-1]}, {N_WORKERS} workers')
""")

md("## 4. Ladder storage and evaluation")
code(r"""
LADDER_DIR.mkdir(parents=True, exist_ok=True)
(LADDER_DIR / 'policies').mkdir(exist_ok=True)
LADDER_FILE = LADDER_DIR / 'ladder.json'
if LADDER_IN and not LADDER_FILE.exists():
    shutil.copytree(LADDER_IN, LADDER_DIR, dirs_exist_ok=True)
    print('Loaded previous ladder from', LADDER_IN)


def now():
    return datetime.datetime.now().isoformat(timespec='seconds')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def protocol_of(panel):
    # files are identified by content, so the same panel mounted at another path is the same protocol
    return dict(setting=SETTING, n_episodes=N_EPISODES, val_seed=VAL_SEED, max_cycles=MAX_CYCLES,
                panel={name: {k: (sha256(v)[:16] if k == 'path' else v) for k, v in spec.items()}
                       for name, spec in panel.items()})


def load_ladder():
    if LADDER_FILE.exists():
        return json.loads(LADDER_FILE.read_text(encoding='utf-8'))
    return dict(version=1, protocol=None, champion=None, entries=[], history=[])


def save_ladder(ladder):
    tmp = LADDER_FILE.with_suffix('.tmp')
    tmp.write_text(json.dumps(ladder, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(LADDER_FILE)


def check_interface(path):
    m = torch.jit.load(str(path), map_location='cpu').eval()
    with torch.no_grad():
        out = m(torch.zeros(81, 13, 13, 7))
    if isinstance(out, (tuple, list)):
        out = out[0]
    if tuple(out.shape) != (81, 21) or not torch.isfinite(out).all():
        raise ValueError(f'bad interface: output {tuple(out.shape)}')


def entry_by_name(ladder, name):
    return next((e for e in ladder['entries'] if e['name'] == name), None)


def evaluate_entry(entry, champion):
    cand = dict(kind='torchscript', path=str(LADDER_DIR / entry['file']))
    jobs = {opp: (cand, spec) for opp, spec in PANEL.items()}
    if champion is not None:
        champ = dict(kind='torchscript', path=str(LADDER_DIR / champion['file']))
        jobs['h2h_as_red'] = (cand, champ)     # the engine is not side-symmetric (mirror matches
        jobs['h2h_as_blue'] = (champ, cand)    # are not 50/50), so the duel is played both ways
    print(f"\n== {entry['name']} ({entry['algo']}): {len(jobs)} opponents x {N_EPISODES} episodes"
          + (f", head-to-head vs champion {champion['name']}" if champion else ''))
    res = L.run_matchups(jobs, SETTING, SEEDS, n_workers=N_WORKERS, max_cycles=MAX_CYCLES)
    per, groups = {}, []
    for opp in PANEL:
        terms = L.episode_terms(res[opp])
        groups.append(terms)
        per[opp] = L.summarize(res[opp])
        per[opp]['ci'] = L.bootstrap_ci([terms])
    entry.update(per_opponent=per,
                 sb_fixed=float(np.mean([per[o]['sb_term'] for o in PANEL])),
                 sb_fixed_ci=L.bootstrap_ci(groups),
                 sb_base=per['base']['sb_term'] if 'base' in per else None,
                 evaluated=now())
    entry['h2h'] = None
    if champion is not None:
        t_red = L.episode_terms(res['h2h_as_red'])
        t_blue = 1.0 - L.episode_terms(res['h2h_as_blue'])   # the term is zero-sum: blue's = 1 - red's
        as_red = L.summarize(res['h2h_as_red'])
        as_red['ci'] = L.bootstrap_ci([t_red])
        entry['h2h'] = dict(champion=champion['name'], sb_term=float((t_red.mean() + t_blue.mean()) / 2),
                            ci=L.bootstrap_ci([t_red, t_blue]), as_red=as_red,
                            as_blue_term=float(t_blue.mean()))
    return entry


def decide(entry, champion):
    if not entry.get('eligible', True):
        return False, 'reference row, not nominable'
    if champion is None:
        return True, 'first eligible entry'
    e, c = entry['sb_fixed'], champion['sb_fixed']
    h2h = entry['h2h']['sb_term']
    better = e > c + PROMOTE_MARGIN
    if better and h2h >= H2H_MIN:
        return True, f'S_B_fixed {e:.3f} > {c:.3f} and head-to-head {h2h:.3f} >= {H2H_MIN}'
    if better:
        return False, f'contested: S_B_fixed {e:.3f} > {c:.3f} but head-to-head {h2h:.3f} < {H2H_MIN}'
    return False, f'S_B_fixed {e:.3f} <= champion {c:.3f} + {PROMOTE_MARGIN}'


def rank(ladder, entry):
    champion = entry_by_name(ladder, ladder['champion']) if ladder['champion'] else None
    if champion is not None and champion['name'] == entry['name']:
        champion = None
    evaluate_entry(entry, champion)
    promote, why = decide(entry, champion)
    entry['decision'] = ('PROMOTED: ' if promote else '') + why
    if promote:
        ladder['history'].append(dict(time=now(), event='promoted', name=entry['name'],
                                      previous=ladder['champion'], sb_fixed=entry['sb_fixed']))
        ladder['champion'] = entry['name']
    print(f"-> S_B_fixed {entry['sb_fixed']:.3f} {np.round(entry['sb_fixed_ci'], 3).tolist()} | {entry['decision']}")
    save_ladder(ladder)
""")

md("## 5. Find new candidates")
code(r"""
ladder = load_ladder()
proto = protocol_of(PANEL)
queue = []
if ladder['protocol'] is None:
    ladder['protocol'] = proto
elif ladder['protocol'] != proto:
    if not REEVALUATE:
        raise RuntimeError('The protocol (setting, seeds, episodes or panel) differs from the saved ladder, '
                           'so old and new scores are not comparable. Set REEVALUATE = True to re-run '
                           'every ranked policy under the new protocol, or restore the old settings.')
    print('Protocol changed: every ranked policy is re-evaluated in its original order.')
    ladder.update(protocol=proto, champion=None)
    ladder['history'].append(dict(time=now(), event='protocol_changed'))
    queue = list(ladder['entries'])

known = {e['sha256']: e['name'] for e in ladder['entries']}
wanted = [dict(c) for c in CANDIDATES]
for pattern in CANDIDATE_GLOBS:
    for p in sorted(glob.glob(pattern, recursive=True)):
        if Path(p).name == 'base_policy_hard.pt' or any(Path(c['path']).resolve() == Path(p).resolve() for c in wanted):
            continue
        wanted.append(dict(path=p, name=Path(p).stem, algo=Path(p).stem.split('_')[0], notes='auto-discovered'))
if INCLUDE_BASE_AS_ENTRY:
    wanted.insert(0, dict(path=BASE_POLICY_PATH, name='staff_base', algo='base', owner='staff',
                          notes='reference: the staff base policy itself', eligible=False))

names = {e['name'] for e in ladder['entries']}
for c in wanted:
    digest = sha256(c['path'])
    if digest in known:
        print(f"skip {c['path']}: already ranked as {known[digest]}")
        continue
    try:
        check_interface(c['path'])
    except Exception as err:
        print(f"REJECTED {c['path']}: {err}")
        continue
    name = c.get('name') or Path(c['path']).stem
    if name in names:
        name = f'{name}_{digest[:6]}'
    entry = dict(name=name, algo=c.get('algo', ''), owner=c.get('owner', ''), notes=c.get('notes', ''),
                 eligible=c.get('eligible', True), source=str(c['path']), sha256=digest,
                 file=f'policies/{name}.pt', added=now())
    shutil.copy2(c['path'], LADDER_DIR / entry['file'])
    ladder['entries'].append(entry)
    known[digest] = name
    names.add(name)
    queue.append(entry)
save_ladder(ladder)
print(f'{len(queue)} polic{"y" if len(queue) == 1 else "ies"} to evaluate:', [e['name'] for e in queue])
""")

md("## 6. Evaluate and update the ladder")
code(r"""
t0 = time.monotonic()
for entry in queue:
    rank(ladder, entry)
print(f'\nDone in {(time.monotonic() - t0) / 60:.1f} min. Champion: {ladder["champion"]}')
""")

md("## 7. Ladder")
code(r"""
rows = []
for e in ladder['entries']:
    if 'sb_fixed' not in e:
        continue
    r = dict(name=e['name'], algo=e['algo'], owner=e.get('owner', ''),
             champion='*' if e['name'] == ladder['champion'] else '',
             S_B_fixed=e['sb_fixed'], ci_low=e['sb_fixed_ci'][0], ci_high=e['sb_fixed_ci'][1])
    for opp in PANEL:
        r[opp] = e['per_opponent'][opp]['sb_term']
    r['win_vs_base'] = e['per_opponent']['base']['win'] if 'base' in PANEL else np.nan
    r['h2h'] = e['h2h']['sb_term'] if e.get('h2h') else np.nan
    r['h2h_vs'] = e['h2h']['champion'] if e.get('h2h') else ''
    r['decision'] = e.get('decision', '')
    rows.append(r)
board = pd.DataFrame(rows)
if len(board):
    board = board.sort_values('S_B_fixed', ascending=False).reset_index(drop=True)
    board.index += 1
    board.to_csv(LADDER_DIR / 'ladder.csv')
pd.set_option('display.max_colwidth', 80)
board.round(3)
""")

md("""
Per-opponent detail of the latest evaluated policy (win/draw/loss rates, kill/death %, S_B term with 95% CI):
""")
code(r"""
latest = max((e for e in ladder['entries'] if 'sb_fixed' in e), key=lambda e: e['evaluated'], default=None)
if latest:
    rows = dict(latest['per_opponent'])
    h = latest.get('h2h')
    if h:
        rows[f"champion {h['champion']} (as red)"] = h['as_red']
    detail = pd.DataFrame([{k: v for k, v in m.items() if k != 'ci'} | dict(ci_low=m['ci'][0], ci_high=m['ci'][1])
                           for m in rows.values()], index=list(rows))
    print(latest['name'], '(plays red)')
    display(detail.round(3))
    if h:
        print(f"Head-to-head vs {h['champion']}, both sides: term {h['sb_term']:.3f} "
              f"CI {np.round(h['ci'], 3).tolist()} (as red {h['as_red']['sb_term']:.3f}, as blue {h['as_blue_term']:.3f})")
""")

md("## 8. Nomination")
code(r"""
champ = entry_by_name(ladder, ladder['champion']) if ladder['champion'] else None
if champ is None:
    print('No eligible policy ranked yet.')
else:
    lo, hi = champ['sb_fixed_ci']
    print(f"Nominee for Subtask B: {champ['name']} ({champ['algo']}), file {champ['source']}")
    print(f"  S_B_fixed {champ['sb_fixed']:.3f}, 95% CI [{lo:.3f}, {hi:.3f}]; term vs base {champ['sb_base']:.3f}")
    others = sorted((e for e in ladder['entries'] if 'sb_fixed' in e and e.get('eligible', True)
                     and e['name'] != champ['name']), key=lambda e: e['sb_fixed'], reverse=True)
    if others:
        r = others[0]
        r_lo, r_hi = r['sb_fixed_ci']
        overlap = not (r_hi < lo or r_lo > hi)
        note = ('the intervals overlap: the gap is within noise, raise N_EPISODES before relying on it'
                if overlap else 'the gap is larger than the noise')
        print(f"  best other eligible {r['name']}: S_B_fixed {r['sb_fixed']:.3f}, "
              f"CI {np.round(r['sb_fixed_ci'], 3).tolist()} -> {note}")
    contested = [e['name'] for e in ladder['entries'] if e.get('decision', '').startswith('contested')]
    if contested:
        print('  contested (better panel score, lost head-to-head):', contested)
ref = entry_by_name(ladder, 'staff_base')
if ref:
    print(f"Reference: staff base scores S_B_fixed {ref['sb_fixed']:.3f} (term vs itself {ref['sb_base']:.3f})")
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python")),
          nbformat=4, nbformat_minor=5)
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", OUT, len(cells), "cells")
