"""Tune lanchester / zoneeco against the aggressive teacher only (never base). Seeds 63_000_000 + k."""
import sys, json; sys.path.insert(0, '/t/work')
import bz_league as L
T = dict(kind="heuristic", mode="aggressive", target="highest")
V = {
 "zone E red8 hold": dict(mode="zoneeco"),
 "zone F red8 nohold": dict(mode="zoneeco", zone_hold=False),
 "zone G red2 hold": dict(mode="zoneeco", red_zone_cost=2.0),
 "zone H red8 hold sup1.0": dict(mode="zoneeco", superiority=1.0),
 "crescent": dict(mode="crescent"),
 "crescent focus": dict(mode="crescent", focus=True),
 "lanchester (default now)": dict(mode="lanchester"),
}
def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    seeds = L.validation_seeds(n, base=63_000_000)
    jobs = {}
    for k, v in V.items():
        spec = dict(kind="heuristic", **v)
        jobs[f"{k} | as red"] = (spec, T)
        jobs[f"{k} | as blue"] = (T, spec)
    res = L.run_matchups(jobs, "hard", seeds, n_workers=16, chunk=3, verbose=False)
    out = {}
    for k in V:
        r = L.summarize(res[f"{k} | as red"]); b = L.summarize(res[f"{k} | as blue"])
        out[k] = dict(red_win=r["win"], red_term=r["sb_term"], blue_win=1 - b["win"] - b["draw"], blue_term=1 - b["sb_term"])
        print(f"{k:<34} as red: win {r['win']:.2f} term {r['sb_term']:.3f} | as blue: win {1-b['win']-b['draw']:.2f} term {1-b['sb_term']:.3f}", flush=True)
    json.dump(out, open('tune.json', 'w'), indent=1)
if __name__ == '__main__':
    main()
