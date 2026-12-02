"""Builds the KS-UPGO Kaggle notebook: kit cells verbatim + shared module + KS-UPGO cells."""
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
# Subtask A - Policy-Based MARL: KS-UPGO

**KS-UPGO = Kickstarted UPGO actor-critic with a PFSP league.** Policy-based, CTDE, one network shared by
the 81 red agents. It is built for Subtask B (hard map, our policy plays red against strong unknown opponents):

1. **Kickstarting by imitation (DAgger).** A scripted teacher, written in this notebook (attack whenever an
   enemy is adjacent - the one with the highest HP - otherwise close in on the nearest visible enemy, otherwise
   march forward with the whole team), labels every state; the actor
   first imitates it, then keeps a cross-entropy term towards it whose weight decays during RL
   (Schmitt et al. 2018, *Kickstarting*; Ross et al. 2011, *DAgger*). The teacher is a few lines of code in
   this notebook (no learned weights), so RL starts from a strong policy instead of from random play.
2. **Actor-critic with UPGO.** Policy gradient weighted by truncated importance ratios (IMPALA, Espeholt et al.
   2018), advantage = GAE(lambda) + UPGO (upgoing policy update, AlphaStar, Vinyals et al. 2019), entropy bonus,
   and the epoch loop stops when KL(behaviour || current) exceeds a target. No PPO clipped surrogate.
   The critic V(o_i, s) also sees the global state, pooled to 15x15 (training only).
3. **PFSP league** (AlphaStar). Opponents play blue and are drawn with prioritised fictitious self-play:
   the scripted heuristics (aggressive, zone, hold, plus 30%-noise copies that red can beat), frozen
   snapshots of the learner, and the frozen imitation policy. The learner always plays red, like in
   Subtask B: the engine is not side-symmetric (red moves are resolved first).
4. **Action mask and up/down symmetry inside the network.** Moves into occupied cells and attacks on empty
   cells are removed using the agent's own observation, and the logits are averaged with those of the
   vertically flipped observation (actions mapped back), so the policy cannot learn an exploit that only
   works from one side of the map. The exported TorchScript keeps the `(N,13,13,7) -> (N,21)` interface.
5. **Rewards for learning:** kill +1, death -1, hit +0.04 (environment rewards rescaled), a team term
   (+0.1 per enemy killed, -0.1 per team mate lost, for every agent) and +-1 for alive agents at a win/loss.
6. **Curriculum and selection.** Hard is trained first (imitation + league RL). Easy starts from the hard policy.
   The kept checkpoint and the export temperature are chosen on 16 validation maps (a new checkpoint must
   beat the kept one by a margin: with few maps one mostly selects luck), never on `EVAL_SEED`.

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

md("## 6. Policy-Based Network Architecture")
code(sections["network"])

md(r"""
## 7. KS-UPGO Algorithm

All hyper-parameters are in `KS_CFG` and are printed with the training logs.
""")
code(sections["algorithm"])

md("## 8. Train Hard, then Easy")
code(r"""
CFG = copy.deepcopy(KS_CFG)
HARD_BUDGET, EASY_BUDGET = HARD_MINUTES, EASY_MINUTES
FINAL_RESERVE = 150.0                 # seconds kept for the last validation + export temperature choice
if SMOKE_TEST:
    HARD_BUDGET, EASY_BUDGET, FINAL_RESERVE = 2.0, 1.0, 40.0
    CFG.update(bc_minutes=0.3, val_every_min=0.5, val_episodes=2, snapshot_every_min=0.3, print_every=1,
               export_temperatures=(1.0,))
print('KS_CFG =', json.dumps(CFG, default=str))
WORK_DIR = os.path.join(OUT_DIR, 'ksupgo_work')
os.makedirs(WORK_DIR, exist_ok=True)

# ---- HARD: imitation warm start + league RL -------------------------------------------------
train_hard_start = time.monotonic()
hard_seconds = allowed_training_seconds(HARD_BUDGET)
hard = KSUPGO(CFG, 'hard', TRAIN_SEEDS['hard'], work_dir=WORK_DIR)
assert all(m.kind != 'base' for m in hard.league.members.values()), 'base policy found in the training league'
hard.imitation(min(CFG['bc_minutes'] * 60, 0.2 * hard_seconds))
hard.add_reference()                  # frozen imitation policy: league member + validation opponent
hard.validate()
hard.rl(hard_seconds - (time.monotonic() - train_hard_start) - FINAL_RESERVE)
HARD_T = hard.finalize(hard_seconds - (time.monotonic() - train_hard_start))
hard.close()
save_policy(hard.actor, os.path.join(OUT_DIR, f'{ALG_NAME}_hard.pt'), HARD_T)
torch.save(dict(actor=hard.actor.state_dict(), critic=hard.critic.state_dict(), temperature=HARD_T),
           os.path.join(OUT_DIR, f'{ALG_NAME}_hard_state.pt'))
hard_seconds_used = time.monotonic() - train_hard_start
train_seconds_used += hard_seconds_used

# ---- EASY: start from the hard policy (curriculum), league RL on the fixed map ---------------
train_easy_start = time.monotonic()
easy_seconds = allowed_training_seconds(EASY_BUDGET)
easy = KSUPGO(CFG, 'easy', TRAIN_SEEDS['easy'], work_dir=WORK_DIR,
              actor=copy.deepcopy(hard.actor), critic=copy.deepcopy(hard.critic))
easy.add_reference()                  # the hard policy, frozen
easy.validate()
easy.rl(easy_seconds - (time.monotonic() - train_easy_start) - FINAL_RESERVE, ks_start=0.1, ks_end=CFG['ks_end'])
EASY_T = easy.finalize(easy_seconds - (time.monotonic() - train_easy_start))
easy.close()
save_policy(easy.actor, os.path.join(OUT_DIR, f'{ALG_NAME}_easy.pt'), EASY_T)
torch.save(dict(actor=easy.actor.state_dict(), critic=easy.critic.state_dict(), temperature=EASY_T),
           os.path.join(OUT_DIR, f'{ALG_NAME}_easy_state.pt'))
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
    rl = [h for h in tr.history if h['phase'] == 'rl']
    bc = [h for h in tr.history if h['phase'] == 'imitation']
    if bc:
        axes[0].plot([h['minutes'] for h in bc], [h['bc_agree'] for h in bc], label=f'{setting} imitation')
    if rl:
        axes[1].plot([h['minutes'] for h in rl], [h['term'] for h in rl], label=f'{setting} league (last 30 eps)')
        axes[3].plot([h['minutes'] for h in rl], [h['entropy'] for h in rl], label=f'{setting} entropy')
        axes[3].plot([h['minutes'] for h in rl], [h['ks_w'] for h in rl], '--', label=f'{setting} kickstart weight')
    if tr.val_log:
        axes[2].plot([v['minutes'] for v in tr.val_log], [v['score'] for v in tr.val_log], 'o-', label=f'{setting} validation')
titles = ['Agreement with the teacher', 'S_B term vs league opponents', 'S_B term vs heuristics (validation)',
          'Entropy and kickstart weight']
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
