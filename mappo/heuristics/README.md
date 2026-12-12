# MAPPO Training Heuristics

All training heuristics are strictly decentralized and read only the local `(N, 13, 13, 7)` observation.

- `mappo_legacy_heuristics.py` (v1–v11): `HeuristicPolicy` supporting `aggressive`, `zone`, `slow_advance`, `formation`, `flank`, `retreat`, `hold`, and `green_kiting`.
- `mappo_tactical_heuristics.py` (v12–v26): `CommanderPolicy`, `BlitzPolicy`, `CrescentPolicy`, `LanchesterPolicy`, `BastionPolicy`, `CautiousCommanderPolicy`, `make_heuristic()`, `action_mask_np()`, `VFLIP_ACTION`, and `HFLIP_ACTION`.
