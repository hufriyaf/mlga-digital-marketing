"""
Reproducible experiments for the MLGA / NSGA-II digital-marketing paper (Table V).

This mirrors the ACTUAL fitness function and genetic operators from the notebook:

    def fitness(chromosome):
        ctr = chromosome["engagement"]["CTR"]
        conversions = chromosome["engagement"]["conversions"]
        budget = chromosome["ad_strategy"]["budget"]
        return [conversions, budget, ctr]   # maximize, minimize, maximize

    crossover: child's budget = average(parent1.budget, parent2.budget)
               child's CTR    = average(parent1.CTR, parent2.CTR)
    mutation:  with prob. 0.1, budget += U(-500, 500)
               with prob. 0.1, CTR    += U(-0.01, 0.01)

Usage:
    python experiments.py path/to/digital_marketing_campaign_dataset.csv

Outputs (use these to fill Table V and the sensitivity table):
    results_hv.csv          per-run hypervolume (and GD) for every method
    results_summary.csv     mean/std + Wilcoxon p-value vs. NSGA-II  -> Table V
    results_sensitivity.csv mutation/crossover/population sweep      -> sensitivity table

Methodology notes (see Section 5.3 of the paper):
  - Objectives are normalised to [0,1] by min-max scaling over the pooled solutions
    of ALL methods being compared (not per-method), so hypervolume values are comparable.
  - HV reference point = 1.1 x the pooled nadir point on normalised, minimisation-oriented
    objectives, i.e. (1.1, 1.1, 1.1) -- standard practice (Ishibuchi et al., GECCO 2017).
  - GD reference front = non-dominated subset of the union of all methods' solutions across
    all runs (the true front is unknown for this dataset) -- (Chen, Li & Yao, IEEE TSE 2022).
  - 30 independent seeded runs per method; Wilcoxon rank-sum test for NSGA-II vs. random sampling.

This is an independent re-implementation for evaluation purposes, written to match the
notebook's logic above. If your notebook's crossover/mutation differs in any detail, edit
the nsga2() function below to match before trusting the numbers.
"""
import sys, itertools
import numpy as np, pandas as pd
from scipy.stats import ranksums

CONVERSIONS_COL = "ConversionRate"   # maximize  (-> chromosome["engagement"]["conversions"])
BUDGET_COL      = "AdSpend"          # minimize  (-> chromosome["ad_strategy"]["budget"])
CTR_COL         = "ClickThroughRate" # maximize  (-> chromosome["engagement"]["CTR"])
OBJ = [CONVERSIONS_COL, BUDGET_COL, CTR_COL]


def load(path):
    df = pd.read_csv(path).drop_duplicates().dropna(subset=OBJ)
    return df[OBJ].astype(float).reset_index(drop=True)


def to_min(raw, lo, hi):
    """Normalise raw [conversions, budget, ctr] to [0,1] minimisation-oriented objectives."""
    norm = (raw - lo) / (hi - lo + 1e-12)
    out = norm.copy()
    out[:, 0] = 1 - norm[:, 0]   # conversions: maximize -> minimize(1-x)
    out[:, 2] = 1 - norm[:, 2]   # CTR: maximize -> minimize(1-x)
    return out                   # budget (col 1) already minimize


def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def nd_sort(G):
    n = len(G); S = [[] for _ in range(n)]; cnt = np.zeros(n, int); fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(G[p], G[q]):
                S[p].append(q)
            elif dominates(G[q], G[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding(G, idx):
    d = {i: 0.0 for i in idx}
    for m in range(G.shape[1]):
        o = sorted(idx, key=lambda i: G[i, m])
        d[o[0]] = d[o[-1]] = np.inf
        r = G[o[-1], m] - G[o[0], m]
        if r == 0:
            continue
        for k in range(1, len(o) - 1):
            d[o[k]] += (G[o[k + 1], m] - G[o[k - 1], m]) / r
    return d


def hypervolume(G, ref=(1.1, 1.1, 1.1), n=20000, seed=0):
    """Monte-Carlo hypervolume for minimisation, fixed reference point."""
    rng = np.random.default_rng(seed)
    ref = np.array(ref)
    pts = rng.uniform(0, ref, size=(n, 3))
    dom = np.zeros(n, bool)
    for g in G:
        dom |= np.all(pts >= g, axis=1)
    return dom.mean() * np.prod(ref)


def pareto_filter(G):
    f = nd_sort(G)[0]
    return G[f]


def nsga2(raw_pool, lo, hi, pop=100, gens=50, pc=0.8, pm=0.1, seed=0):
    """NSGA-II mirroring the notebook's crossover (average budget/CTR) and
    mutation (perturb budget by +-500, CTR by +-0.01, each w.p. pm)."""
    rng = np.random.default_rng(seed)
    P = raw_pool[rng.integers(0, len(raw_pool), pop)].copy()   # raw units: [conv, budget, ctr]
    evals = pop
    for _ in range(gens):
        G = to_min(P, lo, hi)
        fronts = nd_sort(G)
        rank = np.zeros(pop, int); cd = np.zeros(pop)
        for r, f in enumerate(fronts):
            rank[f] = r
            for i, v in crowding(G, f).items():
                cd[i] = v

        def tour():
            a, b = rng.integers(0, pop, 2)
            return a if (rank[a], -cd[a]) < (rank[b], -cd[b]) else b

        kids = []
        while len(kids) < pop:
            p1, p2 = P[tour()], P[tour()]
            c = p1.copy()
            if rng.random() < pc:
                c[1] = (p1[1] + p2[1]) / 2   # budget: average of parents
                c[2] = (p1[2] + p2[2]) / 2   # CTR: average of parents
            if rng.random() < pm:
                c[1] = c[1] + rng.uniform(-500, 500)
            if rng.random() < pm:
                c[2] = np.clip(c[2] + rng.uniform(-0.01, 0.01), 0, None)
            kids.append(c)
        R = np.vstack([P, np.array(kids)])
        evals += pop
        G = to_min(R, lo, hi)
        fronts = nd_sort(G)
        nxt = []
        for f in fronts:
            if len(nxt) + len(f) <= pop:
                nxt += f
            else:
                d = crowding(G, f)
                nxt += sorted(f, key=lambda i: -d[i])[:pop - len(nxt)]
                break
        P = R[nxt]
    return P, evals


def random_search(raw_pool, evals, seed=0):
    rng = np.random.default_rng(seed)
    return raw_pool[rng.integers(0, len(raw_pool), evals)]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python experiments.py path/to/digital_marketing_campaign_dataset.csv")
        sys.exit(1)

    raw_df = load(sys.argv[1])
    raw_pool = raw_df.values
    RUNS = 30

    # First pass with a provisional normalisation just to run the search;
    # we then re-normalise everything against the pooled min/max for fair comparison.
    lo0, hi0 = raw_pool.min(0), raw_pool.max(0)
    nsga_raw, rand_raw = [], []
    for s in range(RUNS):
        Pn, ev = nsga2(raw_pool, lo0, hi0, seed=s)
        nsga_raw.append(Pn)
        rand_raw.append(random_search(raw_pool, ev, s))

    pooled = np.vstack([raw_pool] + nsga_raw + rand_raw)
    lo, hi = pooled.min(0), pooled.max(0)

    rows = []
    nsga_norm, rand_norm = [], []
    for s in range(RUNS):
        Gn = pareto_filter(to_min(nsga_raw[s], lo, hi)); nsga_norm.append(Gn)
        Gr = pareto_filter(to_min(rand_raw[s], lo, hi)); rand_norm.append(Gr)
        rows.append(dict(seed=s, method="NSGA-II", hv=hypervolume(Gn)))
        rows.append(dict(seed=s, method="Random sampling", hv=hypervolume(Gr)))
    raw_nd = pareto_filter(to_min(raw_pool, lo, hi))
    rows.append(dict(seed=-1, method="Raw-data non-dominated", hv=hypervolume(raw_nd)))

    # GD reference front: non-dominated union of everything produced by every method
    union = np.vstack(nsga_norm + rand_norm + [raw_nd])
    ref_front = pareto_filter(union)

    def gd(front, ref):
        d = np.sqrt(((front[:, None, :] - ref[None, :, :]) ** 2).sum(-1)).min(1)
        return np.sqrt((d ** 2).mean())

    for s in range(RUNS):
        rows.append(dict(seed=s, method="NSGA-II (GD)", gd=gd(nsga_norm[s], ref_front)))

    R = pd.DataFrame(rows)
    R.to_csv("results_hv.csv", index=False)

    a = R[R.method == "NSGA-II"].hv.dropna()
    b = R[R.method == "Random sampling"].hv.dropna()
    summ = R[R.seed >= 0].dropna(subset=["hv"]).groupby("method").hv.agg(["mean", "std"])
    summ["p_vs_NSGA2"] = [np.nan if m != "Random sampling" else ranksums(a, b).pvalue for m in summ.index]
    print(summ)
    summ.to_csv("results_summary.csv")
    print("Reference front size:", len(ref_front), " mean GD (NSGA-II):",
          R[R.method == "NSGA-II (GD)"].gd.mean())

    sens = []
    for pm, pc, pop in itertools.product([0.05, 0.1, 0.2], [0.6, 0.8], [50, 100]):
        vs = []
        for s in range(10):
            P, _ = nsga2(raw_pool, lo, hi, pop=pop, gens=30, pc=pc, pm=pm, seed=s)
            vs.append(hypervolume(pareto_filter(to_min(P, lo, hi))))
        sens.append(dict(mutation=pm, crossover=pc, pop=pop, hv_mean=np.mean(vs), hv_std=np.std(vs)))
    SENS = pd.DataFrame(sens)
    SENS.to_csv("results_sensitivity.csv", index=False)
    print(SENS)
