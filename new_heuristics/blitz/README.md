# `blitz` Heuristic — High-Speed 2-Cell Pincer-Rush Opponent

## Motivation
In Subtask B head-to-head testing, defensive formation-trained policies (`H7 ~ 0.94+`) can still be exploited by fast self-play RL opponents that sprint across the map at full `2-cell/tick` speed (`t = 0..20`), reach the opponent's spawn before formation setup completes, and wrap around behind the enemy flank (`x < enemy_x`).

## Design (Strictly Local Observations Only)
Implemented as `HeuristicPolicy(mode="blitz")` in `bz_league.py` (and self-contained inside `A_value_based_qmix_pure_v2.ipynb`):
- **Exact no-overkill focus fire** (`_focus_attack`) whenever an enemy is adjacent.
- **Full-speed 2-cell dash preference**: penalizes `< 2`-cell moves (`extra += 1.5` when `|dx| + |dy| < 2`) so units cross the map at maximum velocity.
- **Outer-wing rear wrap-around**: healthy wing units (`HP >= 0.4`, `above > below + 2` or `below > above + 2`) aim behind the spotted enemy (`tx = ex + 3.0`, `ty = ey ± 2.5`) to create encirclement pressure while mildly avoiding red zones (`1.5 * red_d`).
- **H7 Compatibility**: `HeuristicPolicy.STRONG_MODES` (`commander`, `crescent`, `lanchester`, `hedgehog`, `zoneeco`) is kept strictly unchanged so all existing H7 benchmarks remain apples-to-apples comparable.

## Usage
```python
import bz_league as L
opp = L.HeuristicPolicy(mode="blitz", seed=0, noise=0.0)
```
