"""Builds the PR-SQL Kaggle notebook: value-based kit cells verbatim + shared module + PR-SQL cells."""
import json
import re
import sys

KIT, MODULE, CORE, OUT = sys.argv[1:5]

kit = json.load(open(KIT, encoding="utf-8"))["cells"]
module_src = open(MODULE, encoding="utf-8").read()
core_src = open(CORE, encoding="utf-8").read()
sections = dict(re.findall(r"# %% \[(\w+)\]\n(.*?)(?=\n# %% \[|\Z)", core_src, flags=re.S))

cells = []


def md(src):
    cells.append(dict(cell_type="markdown", metadata={}, source=src.strip("\n").splitlines(True)))


def code(src):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                      source=src.strip("\n").splitlines(True)))


def kit_cell(i):
    c = json.loads(json.dumps(kit[i]))
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
    c.pop("id", None)
    cells.append(c)


md(r"""
# Subtask A - Value-Based MARL: PR-SQL

**PR-SQL = Prior-Regularised Soft Q-Learning with a PFSP league.** Value-based, one local Q-network shared by
the 81 red agents, no mixing network (this is neither VDN nor QMIX). It is built for Subtask B (hard map, our
policy plays red against strong unknown opponents).

1. **Behaviour prior by imitation (DAgger).** A scripted teacher (attack whenever an enemy is adjacent - the
   one with the highest HP - otherwise close in on the nearest visible enemy, otherwise march forward with the
   whole team) labels every visited state and a policy network
   `pi_0` imitates it (Ross et al. 2011). The teacher is a few lines of code in this notebook (no learned
   weights). `pi_0` is then **frozen**: it is the reference distribution of the regulariser, not the
   thing being trained.
2. **KL-regularised (soft) Q-learning, a.k.a. G-learning** (Fox, Pakman & Tishby 2016; Haarnoja et al. 2017).
   The objective is the return minus `tau * KL(pi || pi_0)`. Its Bellman operator is
   `Q(o,a) = r + gamma * V(o')` with the soft value
   `V(o') = tau * log sum_a' pi_0(a'|o') exp(Q(o',a') / tau)`, and the greedy policy is
   `pi(a|o) ~ pi_0(a|o) exp(Q(o,a) / tau)`. With `Q = 0` the policy is exactly `pi_0`, so learning starts
   from the imitation policy and only moves away from it where the learned Q-values say it pays.
   `tau` is annealed from 1.0 to 0.15 (more freedom as Q becomes reliable).
3. **Q-learning machinery:** 5-step returns that include the KL cost of the intermediate actions, a Polyak
   target network, a Huber loss, a dueling head whose advantage branch starts at zero, and a replay buffer that
   stores each observation once (n-step targets are assembled when a batch is drawn). The Q trunk starts from
   the prior's convolutional features. Exploration is the sampling from `pi`, with no epsilon-greedy.
4. **PFSP league** (AlphaStar). Opponents play blue and are drawn with prioritised fictitious self-play:
   the scripted heuristics (plus copies where 10% / 20% of the agents act at random), frozen snapshots of the
   learner and the frozen imitation policy. The learner always plays red, like in Subtask B: the engine is not side-symmetric.
5. **Action mask and up/down symmetry inside both networks.** Moves into occupied cells and attacks on empty
   cells are removed using the agent's own observation. The outputs are averaged with those of the vertically
   flipped observation (actions mapped back), so no exploit that only works from one side of the map can be
   learned. The exported TorchScript holds `log pi_0 + Q / tau` and keeps the `(N,13,13,7) -> (N,21)`
   interface.
6. **Rewards for learning:** kill +1, death -1, hit +0.04 (environment rewards rescaled), a team term
   (+0.1 per enemy killed, -0.1 per team mate lost, for every agent) and +-1 for alive agents at a win/loss.
7. **Curriculum and selection.** Hard is trained first. Easy starts from the hard prior and Q-network. The
   checkpoint is chosen on 32 validation maps, never on `EVAL_SEED`, and a new checkpoint must beat the kept
   one by a margin. At export, three variants of the kept Q are compared on the same maps: `(tau, T=1)`,
   `(tau/2, T=1)` (greedier with respect to Q, a policy-improvement step) and `(tau, T=0.5)`. The first one is
   kept unless another beats it by 0.01. The validation opponents are the two focus-fire heuristics
   with 10% random agents. That is the level where the score separates policies: at full strength every
   imitation policy scores about 0.08, and at 20% noise about 0.9.

Wall-clock budget: hard + easy <= 55 minutes of training, everything included (imitation, RL, validation,
export). **The staff base policy is not used anywhere in training**: not as an opponent, teacher, validation
opponent or initial weights. All weights are trained from scratch in this notebook. The base policy is only
loaded by the official evaluation cells (Section 10).
""")

md("## 1. Environment Setup")
kit_cell(2)
md("## 2. Imports and Utilities")
kit_cell(4)
kit_cell(5)
md("## 3. Official Evaluation - DO NOT MODIFY")
kit_cell(7)

md(r"""
## 4. Shared team module (`bz_league.py`)

Action mask, scripted heuristics, PFSP league, parallel environments (one process each) and evaluation helpers.
Written to disk so that the worker processes can import it.
""")
code("%%writefile bz_league.py\n" + module_src)
code(r"""
import copy, importlib
sys.path.insert(0, os.getcwd())
import bz_league as L
importlib.reload(L)
L.self_test(n_envs=2, steps=10)
""")

md("## 5. Experiment Configuration")
code(r"""
# === STUDENT-EDITABLE CONFIGURATION ===
SMOKE_TEST = False            # True: a 3-minute end-to-end check
HARD_MINUTES = 44.0           # Subtask B is played on hard: most of the budget goes there
EASY_MINUTES = 10.0
assert EASY_MINUTES + HARD_MINUTES <= 55.0, 'Leave a buffer under the 60-minute training limit'
TRAINING_LIMIT_SECONDS = 60 * 60

TRAIN_SEEDS = {'easy': 123, 'hard': 456}
TRAIN_OPPONENT_MODE = 'league'   # PFSP league: scripted heuristics + snapshots + frozen imitation policy
# Course rule: the staff base policy may NOT be used for training (opponent, teacher, validation) nor as
# initial weights. It is loaded below ONLY for the official evaluation in Section 10; the training code
# never receives it (bz_league.make_league refuses a base path).
BASE_POLICY_PATH = os.environ.get('BASE_POLICY_PATH','')

if not BASE_POLICY_PATH and Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').exists():
    found = list(Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').rglob('base_policy_hard.pt'))
    if found:
        BASE_POLICY_PATH = str(found[0])

base_policy = load_policy(BASE_POLICY_PATH) if BASE_POLICY_PATH and Path(BASE_POLICY_PATH).is_file() else None
print('Staff base policy:', BASE_POLICY_PATH if base_policy is not None else 'not attached (pending evaluations)')

# WALL-CLOCK BUDGET: only the train functions count, NOT the evaluation cells.
train_seconds_used = 0.0

def allowed_training_seconds(requested_minutes):
    left = TRAINING_LIMIT_SECONDS - train_seconds_used
    if left <= 0: raise RuntimeError('60-minute combined training budget exhausted')
    return min(requested_minutes*60, left)
""")

md("## 6. Value-Based Network Architecture")
code(sections["network"])

md(r"""
## 7. PR-SQL Algorithm

All hyper-parameters are in `PRSQL_CFG` and are printed with the training logs.
""")
code(sections["algorithm"])

md("## 8. Train Hard, then Easy")
code(r"""
CFG = copy.deepcopy(PRSQL_CFG)
HARD_BUDGET, EASY_BUDGET = HARD_MINUTES, EASY_MINUTES
HARD_RESERVE, EASY_RESERVE = 270.0, 120.0   # seconds kept for the last validation + export choice
if SMOKE_TEST:
    HARD_BUDGET, EASY_BUDGET, HARD_RESERVE, EASY_RESERVE = 2.0, 1.0, 40.0, 20.0
    CFG.update(bc_minutes=0.3, val_every_min=0.5, val_episodes=2, snapshot_every_min=0.3, print_every=2,
               prior_act_iters=4, replay_steps=128, learn_after_steps=8, export_candidates=((1.0, 1.0),))
print('PRSQL_CFG =', json.dumps(CFG, default=str))
WORK_DIR = os.path.join(OUT_DIR, 'prsql_work')
os.makedirs(WORK_DIR, exist_ok=True)

def save_state(trainer, setting, temperature):
    torch.save(dict(prior=trainer.prior.state_dict(), q=trainer.q.state_dict(), tau=trainer.tau,
                    export_tau=trainer.tau * trainer.export_tau_scale, temperature=temperature),
               os.path.join(OUT_DIR, f'{ALG_NAME}_{setting}_state.pt'))

# ---- HARD: imitation prior, then soft Q-learning in the league --------------------------------
train_hard_start = time.monotonic()
hard_seconds = allowed_training_seconds(HARD_BUDGET)
hard = PRSQL(CFG, 'hard', TRAIN_SEEDS['hard'], work_dir=WORK_DIR)
assert all(m.kind != 'base' for m in hard.league.members.values()), 'base policy found in the training league'
hard.imitation(min(CFG['bc_minutes'] * 60, 0.2 * hard_seconds))
hard.freeze_prior()                   # pi_0 fixed from here on; Q starts from its features
hard.add_reference()                  # the imitation policy: league member
hard.validate()                       # Q = 0 -> this scores pi_0 itself (the fallback checkpoint)
hard.rl(hard_seconds - (time.monotonic() - train_hard_start) - HARD_RESERVE)
HARD_T = hard.finalize(hard_seconds - (time.monotonic() - train_hard_start))
hard.close()
save_policy(hard.actor, os.path.join(OUT_DIR, f'{ALG_NAME}_hard.pt'), HARD_T)
save_state(hard, 'hard', HARD_T)
hard_seconds_used = time.monotonic() - train_hard_start
train_seconds_used += hard_seconds_used

# ---- EASY: same prior, Q-network from hard (curriculum), soft Q-learning on the fixed map -------
train_easy_start = time.monotonic()
easy_seconds = allowed_training_seconds(EASY_BUDGET)
easy = PRSQL(CFG, 'easy', TRAIN_SEEDS['easy'], work_dir=WORK_DIR,
             prior=copy.deepcopy(hard.prior), q=copy.deepcopy(hard.q))
easy.freeze_prior()
easy.set_tau(hard.tau)               # the training tau of the kept hard checkpoint
easy.add_reference()                  # the hard policy, frozen
easy.validate()
easy.rl(easy_seconds - (time.monotonic() - train_easy_start) - EASY_RESERVE,
        tau_start=hard.tau, tau_end=min(hard.tau, CFG['tau_end']), prior_act_iters=0)
EASY_T = easy.finalize(easy_seconds - (time.monotonic() - train_easy_start))
easy.close()
save_policy(easy.actor, os.path.join(OUT_DIR, f'{ALG_NAME}_easy.pt'), EASY_T)
save_state(easy, 'easy', EASY_T)
easy_seconds_used = time.monotonic() - train_easy_start
train_seconds_used += easy_seconds_used

print(f'Training time: hard {hard_seconds_used/60:.1f} min, easy {easy_seconds_used/60:.1f} min, '
      f'total {train_seconds_used/60:.1f} min')
assert train_seconds_used <= TRAINING_LIMIT_SECONDS + 2, 'Training exceeded total budget'
""")

md("## 9. Policy Export and Validation")
kit_cell(17)
md("## 10. Performance Evaluation")
kit_cell(19)

md("## 11. Training Diagnostics and Visualization")
code(r"""
# TRAINING metrics (league opponents, validation seeds), not official evaluation metrics.
fig, axes = plt.subplots(1, 4, figsize=(20, 4))
for setting, tr in [('hard', hard), ('easy', easy)]:
    rl = [h for h in tr.history if h['phase'] == 'rl' and 'loss' in h]
    bc = [h for h in tr.history if h['phase'] == 'imitation']
    if bc:
        axes[0].plot([h['minutes'] for h in bc], [h['bc_agree'] for h in bc], label=f'{setting} prior vs teacher')
    if rl:
        mins = [h['minutes'] for h in rl]
        axes[1].plot(mins, [h['term'] for h in rl], label=f'{setting} league (last 30 eps)')
        axes[3].plot(mins, [h['kl'] for h in rl], label=f'{setting} KL(pi || pi_0)')
        axes[3].plot(mins, [h['tau'] for h in rl], '--', label=f'{setting} tau')
        axes[3].plot(mins, [h['q_spread'] for h in rl], ':', label=f'{setting} Q spread')
    if tr.val_log:
        axes[2].plot([v['minutes'] for v in tr.val_log], [v['score'] for v in tr.val_log], 'o-', label=f'{setting} validation')
titles = ['Prior: agreement with the teacher', 'S_B term vs league opponents', 'S_B term vs heuristics (validation)',
          'KL to the prior, tau, max-min Q']
for ax, title in zip(axes, titles):
    ax.set_xlabel('Training minutes'); ax.set_title(title); ax.legend(); ax.grid(alpha=.2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f'{ALG_NAME}_training_curves.png'), dpi=130)
plt.show()
print('League at the end of hard training:')
for row in hard.league.summary():
    print('  ', row)
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python")),
          nbformat=4, nbformat_minor=5)
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", OUT, len(cells), "cells; sections:", list(sections))
