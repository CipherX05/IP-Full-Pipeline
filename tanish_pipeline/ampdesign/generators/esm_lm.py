"""Version 2: seed-guided design with ESM2 log-odds. The outputs are COMPUTATIONAL CANDIDATES: nothing here has been synthesised or tested.

ESM2 is FROZEN: it is loaded, put in eval mode, every parameter has requires_grad = False, and it is only ever called under torch.no_grad().
Nothing in this module trains or fine-tunes any model.

Scoring (masked marginal, one forward pass with a batch of L copies of the seed, copy i masked at position i):
    log-odds(i, a) = log p(a | seed with i masked) - log p(wt_i | seed with i masked)

Site rule (placeholders, all in config.yaml under esm2:):
    * position 0 is never edited                              (protect_position_0)
    * never substitute to Met                                 (exclude_met)
    * never substitute to Cys                                 (exclude_cys)
    * never edit a position where the wild type is Cys        (protect_wt_cys; so Cys is neither added nor removed)
    * per seed: the n_sites (3) positions with the largest best-gain (best log-odds over the allowed substitutions), and at each of them the
      k_per_site (3) allowed substitutions with the largest log-odds  ->  up to 9 single mutants per seed
    * length unchanged, canonical 20 amino acids only. Positions are 0-based everywhere (position 0 = the first residue).
    * a candidate with the same amino-acid composition as its seed is dropped (drop_same_composition; added 28 Oct 2026). Only a swap can do that
      (a double mutant whose two residues exchange places): the composition-based regressor cannot tell it from the seed.
    * no gain threshold: a position is chosen by its best log-odds even if that is negative (the model prefers the wild type everywhere)

generate() builds the single mutants of every seed first (seed order). Duplicates, anything in `known` (TRAIN and everything seen earlier in
the run) and repeats are dropped. If fewer than n_target remain, DOUBLE mutants are added: two of the seed's chosen singles at different sites,
best first by the SUM of the two single log-odds (each computed in the wild-type seed context, not re-scored), until the target is reached or
none are left. n_target=None means singles only.

Lineage columns of the returned table: sequence, seed, positions, wt, mut, esm_logodds, n_mut.
    positions / wt / mut: "7" / "A" / "L" for a single mutant, "7;12" / "A;K" / "L;R" for a double (positions ascending).
    esm_logodds: the log-odds of the substitution; for a double the sum of the two single log-odds.

RandomEditGenerator (bottom of this file) is the BASELINE for V2: the same seeds and, per seed, the same number of single and double mutants as a V2
table, but sites and new residues are drawn uniformly at random under the same rules. It scores its edits with the same frozen ESM2 only to fill the
esm_logodds column, so the two sets can be compared; the log-odds never influence what is drawn.
"""
from __future__ import annotations

import itertools
import time
import zlib
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .. import AA

LINEAGE_COLUMNS = ["sequence", "seed", "positions", "wt", "mut", "esm_logodds", "n_mut"]


class ESM2Scorer:
    """Masked-marginal log-probabilities from a FROZEN ESM2 masked LM. Returns an (L, 20) array of log P over AA (columns in `AA` order)."""

    def __init__(self, model_name_or_path: str = "facebook/esm2_t33_650M_UR50D", device: str | None = None):
        import torch
        from transformers import AutoTokenizer, EsmForMaskedLM

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = EsmForMaskedLM.from_pretrained(model_name_or_path).eval()
        for p in self.model.parameters():            # frozen: no gradients, no optimiser anywhere in this project touches it
            p.requires_grad_(False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.aa_ids = [self.tok.convert_tokens_to_ids(a) for a in AA]

    def logprobs(self, seq: str) -> np.ndarray:
        torch = self.torch
        enc = self.tok(seq, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)           # [1, L+2] with <cls> ... <eos>
        L = len(seq)
        batch = ids.repeat(L, 1)
        for i in range(L):
            batch[i, i + 1] = self.tok.mask_token_id
        with torch.no_grad():
            logits = self.model(input_ids=batch).logits  # [L, L+2, V]
        lp = torch.log_softmax(logits[torch.arange(L), torch.arange(L) + 1], dim=-1)  # [L, V]
        return lp[:, self.aa_ids].cpu().numpy()


def log_odds(seq: str, logprobs: np.ndarray) -> np.ndarray:
    """(L, 20): log P(a) - log P(original). The original residue's own column is 0."""
    orig = np.array([AA.index(c) for c in seq])
    return logprobs - logprobs[np.arange(len(seq)), orig][:, None]


def is_canonical(seq: str) -> bool:
    return len(seq) > 0 and set(seq) <= set(AA)


def same_composition(a: str, b: str) -> bool:
    """True when the two sequences have exactly the same amino-acid counts (e.g. a swap of two residues)."""
    return len(a) == len(b) and sorted(a) == sorted(b)


@dataclass(frozen=True)
class SiteRules:
    """Placeholders (config.yaml, esm2:). Not decided by Tanish."""
    n_sites: int = 3
    k_per_site: int = 3
    protect_position_0: bool = True
    exclude_met: bool = True
    exclude_cys: bool = True
    protect_wt_cys: bool = True
    drop_same_composition: bool = True

    @property
    def banned(self) -> set:
        return ({"M"} if self.exclude_met else set()) | ({"C"} if self.exclude_cys else set())

    @classmethod
    def from_config(cls, e: dict) -> "SiteRules":
        """From the config's esm2: block (missing keys fall back to the defaults above)."""
        return cls(n_sites=e.get("n_sites", 3), k_per_site=e.get("k_per_site", 3), protect_position_0=e.get("protect_position_0", True),
                   exclude_met=e.get("exclude_met", True), exclude_cys=e.get("exclude_cys", True), protect_wt_cys=e.get("protect_wt_cys", True),
                   drop_same_composition=e.get("drop_same_composition", True))


def propose_singles(seq: str, lo: np.ndarray, rules: SiteRules = SiteRules()) -> list[dict]:
    """The n_sites positions with the largest best-gain and, at each, the k_per_site allowed substitutions with the largest log-odds.
    Returned in order of decreasing best-gain of the site, then decreasing log-odds. Ties break on the lower position / lower AA index."""
    lo = np.asarray(lo, float)
    L = len(seq)
    valid = np.ones((L, len(AA)), bool)
    for i, c in enumerate(seq):
        valid[i, AA.index(c)] = False                        # a substitution must change the residue
    for a in rules.banned:
        valid[:, AA.index(a)] = False
    if rules.protect_position_0 and L:
        valid[0, :] = False
    if rules.protect_wt_cys:                                 # a Cys in the seed is never edited (neither removed nor moved)
        for i, c in enumerate(seq):
            if c == "C":
                valid[i, :] = False
    best = np.where(valid, lo, -np.inf).max(axis=1) if L else np.array([])
    sites = [i for i in sorted(range(L), key=lambda i: (-best[i], i)) if np.isfinite(best[i])][:rules.n_sites]
    out = []
    for i in sites:
        for j in sorted(np.flatnonzero(valid[i]).tolist(), key=lambda j: (-lo[i, j], j))[:rules.k_per_site]:
            out.append({"pos": int(i), "wt": seq[i], "mut": AA[j], "logodds": float(lo[i, j])})
    return out


def propose_doubles(singles: list[dict]) -> list[tuple]:
    """All pairs of the seed's chosen singles at DIFFERENT sites: [(first, second, summed log-odds)], first.pos < second.pos."""
    out = []
    for a, b in itertools.combinations(singles, 2):
        if a["pos"] != b["pos"]:
            x, y = (a, b) if a["pos"] < b["pos"] else (b, a)
            out.append((x, y, x["logodds"] + y["logodds"]))
    return out


def apply_edits(seed: str, edits: list[dict]) -> str:
    s = list(seed)
    for e in edits:
        s[e["pos"]] = e["mut"]
    return "".join(s)


def _row(seed: str, edits: list[dict], logodds: float) -> dict:
    edits = sorted(edits, key=lambda e: e["pos"])
    return {"sequence": apply_edits(seed, edits), "seed": seed, "positions": ";".join(str(e["pos"]) for e in edits),
            "wt": ";".join(e["wt"] for e in edits), "mut": ";".join(e["mut"] for e in edits),
            "esm_logodds": float(logodds), "n_mut": len(edits)}


class SeedGuidedGenerator:
    """Seeds -> computational candidates (single mutants, then double mutants), with the lineage of every candidate. See the module docstring."""

    def __init__(self, scorer, rules: SiteRules | None = None, n_sites: int | None = None, k: int | None = None):
        self.scorer = scorer
        r = rules or SiteRules()
        if n_sites is not None or k is not None:
            r = replace(r, n_sites=n_sites if n_sites is not None else r.n_sites, k_per_site=k if k is not None else r.k_per_site)
        self.rules = r
        self.last_stats: dict = {}

    def generate(self, seeds: list[str], known=(), n_target: int | None = None) -> pd.DataFrame:
        seeds = list(dict.fromkeys(seeds))
        known = set(known) | set(seeds)                     # a candidate is never a seed either
        stats = {"n_seeds": len(seeds), "seeds_skipped_noncanonical": 0, "singles_proposed": 0, "singles_dropped_known": 0, "singles_dropped_duplicate": 0,
                 "singles_kept": 0, "singles_cut_by_target": 0, "doubles_available": 0, "doubles_dropped_known_or_duplicate": 0, "doubles_added": 0,
                 "dropped_same_composition": 0, "seconds_per_seed": []}
        per_seed = []                                       # (seed, singles) in seed order
        for seed in seeds:
            if not is_canonical(seed):
                stats["seeds_skipped_noncanonical"] += 1
                continue
            t = time.time()
            lo = log_odds(seed, self.scorer.logprobs(seed))
            stats["seconds_per_seed"].append(time.time() - t)
            per_seed.append((seed, propose_singles(seed, lo, self.rules)))

        rows, have = [], set()

        def add(seed, edits, logodds) -> str:
            row = _row(seed, edits, logodds)
            if self.rules.drop_same_composition and same_composition(seed, row["sequence"]):
                stats["dropped_same_composition"] += 1
                return "same_composition"
            if row["sequence"] in known:
                return "known"
            if row["sequence"] in have:
                return "duplicate"
            have.add(row["sequence"])
            rows.append(row)
            return "ok"

        for seed, singles in per_seed:                      # 1. single mutants, seed order
            for s in singles:
                stats["singles_proposed"] += 1
                if n_target and len(rows) >= n_target:
                    stats["singles_cut_by_target"] += 1
                    continue
                res = add(seed, [s], s["logodds"])
                stats["singles_dropped_known"] += res == "known"
                stats["singles_dropped_duplicate"] += res == "duplicate"
        stats["singles_kept"] = len(rows)

        if n_target and len(rows) < n_target:               # 2. doubles, best summed log-odds first
            pool = []
            for si, (seed, singles) in enumerate(per_seed):
                for x, y, tot in propose_doubles(singles):
                    pool.append((-tot, si, x["pos"], y["pos"], x["mut"], y["mut"], seed, x, y, tot))
            pool.sort(key=lambda t: t[:6])
            stats["doubles_available"] = len(pool)
            for *_, seed, x, y, tot in pool:
                if len(rows) >= n_target:
                    break
                res = add(seed, [x, y], tot)
                if res == "ok":
                    stats["doubles_added"] += 1
                elif res != "same_composition":
                    stats["doubles_dropped_known_or_duplicate"] += 1

        secs = stats.pop("seconds_per_seed")
        stats.update(n_candidates=len(rows), n_target=n_target, target_reached=(len(rows) >= n_target) if n_target else None,
                     seconds_scoring=float(sum(secs)), seconds_per_seed_mean=float(np.mean(secs)) if secs else 0.0,
                     seconds_per_seed_max=float(np.max(secs)) if secs else 0.0)
        self.last_stats = stats
        return pd.DataFrame(rows, columns=LINEAGE_COLUMNS)


def rule_violations(df: pd.DataFrame, rules: SiteRules = SiteRules(), known=()) -> list[str]:
    """Independent check of a candidates table against the rules (rebuilds every sequence from seed + positions + mut). [] = all rules hold."""
    known = set(known)
    bad = []
    if df["sequence"].duplicated().any():
        bad.append(f"{int(df['sequence'].duplicated().sum())} duplicate sequences")
    for r in df.itertuples():
        pos = [int(x) for x in str(r.positions).split(";")]
        wt, mut = str(r.wt).split(";"), str(r.mut).split(";")
        tag = f"{r.sequence} (seed {r.seed}, positions {r.positions})"
        if len(r.sequence) != len(r.seed):
            bad.append(f"length changed: {tag}")
            continue
        if not is_canonical(r.sequence):
            bad.append(f"non-canonical residue: {tag}")
        if len(set(pos)) != len(pos) or not (len(pos) == len(wt) == len(mut) == r.n_mut):
            bad.append(f"lineage columns inconsistent: {tag}")
            continue
        s = list(r.seed)
        for p, w, m in zip(pos, wt, mut):
            if rules.protect_position_0 and p == 0:
                bad.append(f"edits position 0: {tag}")
            if rules.exclude_met and m == "M":
                bad.append(f"substitutes to Met: {tag}")
            if rules.exclude_cys and m == "C":
                bad.append(f"substitutes to Cys: {tag}")
            if rules.protect_wt_cys and w == "C":
                bad.append(f"edits a position where the wild type is Cys: {tag}")
            if r.seed[p] != w:
                bad.append(f"wt column does not match the seed at {p}: {tag}")
            if m == w:
                bad.append(f"no-op substitution at {p}: {tag}")
            s[p] = m
        if "".join(s) != r.sequence:
            bad.append(f"sequence does not equal seed + edits: {tag}")
        if sum(a != b for a, b in zip(r.seed, r.sequence)) != r.n_mut:
            bad.append(f"number of changed residues != n_mut: {tag}")
        if rules.drop_same_composition and sorted(r.seed) == sorted(r.sequence):
            bad.append(f"same amino-acid composition as its seed: {tag}")
        if r.sequence in known:
            bad.append(f"already known (TRAIN / seen): {tag}")
    return bad


# ---------------------------------------------------------------------------------------------------------------- baseline: random edits
def plan_from_candidates(df: pd.DataFrame) -> dict:
    """{seed: (number of single mutants, number of double mutants)} of a V2 candidates table, seeds in order of first appearance."""
    out: dict = {}
    for seed, n in zip(df["seed"], df["n_mut"]):
        if n not in (1, 2):
            raise ValueError(f"n_mut must be 1 or 2, got {n!r}")
        a, b = out.get(seed, (0, 0))
        out[seed] = (a + (n == 1), b + (n == 2))
    return out


class RandomEditGenerator:
    """BASELINE for V2. Same interface as SeedGuidedGenerator.generate, and the same SEEDS, the same candidate BUDGET and the same MIX of single and
    double mutants: `plan` is a V2 candidates table (or {seed: (n_single, n_double)}), and for every seed this generator makes exactly as many single
    and as many double mutants as V2 made for it. What differs is the choice of edits:
        * site: uniform over the allowed positions (not position 0, not a position where the wild type is Cys; same rules as V2)
        * new residue: uniform over the allowed alphabet (the 20 amino acids minus Met and Cys) without the residue already there
        * a double: two different sites, drawn without replacement, each with its own residue
    Same rules as V2: length unchanged, canonical amino acids only, no duplicates, nothing in `known` (TRAIN and everything seen), never a seed, and
    never the same amino-acid composition as the seed (a swap is redrawn).
    The edits are drawn with a seeded RNG (random_state, mixed with the seed sequence, so a seed's draws do not depend on the other seeds).
    ESM2 (frozen) is used ONLY to fill the esm_logodds column, with the same masked-marginal log-odds as V2 (a double = sum of its two single
    log-odds in the wild-type context); it never influences what is drawn. The result is a set of computational candidates."""

    def __init__(self, scorer, plan, rules: SiteRules | None = None, random_state: int = 42):
        self.scorer = scorer
        self.plan = plan_from_candidates(plan) if isinstance(plan, pd.DataFrame) else {s: (int(a), int(b)) for s, (a, b) in plan.items()}
        self.rules = rules or SiteRules()
        self.random_state = int(random_state)
        self.last_stats: dict = {}

    def allowed(self, seed: str):
        """(allowed sites, allowed alphabet) for a seed."""
        r = self.rules
        sites = [i for i, c in enumerate(seed) if not (r.protect_position_0 and i == 0) and not (r.protect_wt_cys and c == "C")]
        return sites, [a for a in AA if a not in r.banned]

    def generate(self, seeds: list[str], known=(), n_target: int | None = None) -> pd.DataFrame:
        """n_target is accepted for the loop's interface and ignored: the budget is the plan's."""
        seeds = list(dict.fromkeys(seeds))
        lacking = [s for s in self.plan if s not in set(seeds)]
        if lacking:
            raise ValueError(f"{len(lacking)} seed(s) of the V2 plan are not among the seeds given (e.g. {lacking[0]!r}): the baseline must use the SAME seeds as V2")
        known = set(known) | set(seeds)
        stats = {"n_seeds": len(seeds), "seeds_skipped_noncanonical": 0, "seeds_not_in_plan": 0, "singles_planned": 0, "doubles_planned": 0,
                 "singles_kept": 0, "doubles_added": 0, "singles_dropped_known": 0, "singles_dropped_duplicate": 0, "doubles_dropped_known_or_duplicate": 0,
                 "dropped_same_composition": 0, "shortfall_singles": 0, "shortfall_doubles": 0, "seconds_per_seed": []}
        work = []                                                    # (seed, n_single, n_double, sites, alphabet, log-odds, rng)
        for seed in seeds:
            if not is_canonical(seed):
                stats["seeds_skipped_noncanonical"] += 1
                continue
            n1, n2 = self.plan.get(seed, (0, 0))
            if seed not in self.plan:
                stats["seeds_not_in_plan"] += 1
            if n1 + n2 == 0:
                continue
            t = time.time()
            lo = log_odds(seed, self.scorer.logprobs(seed))
            stats["seconds_per_seed"].append(time.time() - t)
            sites, alphabet = self.allowed(seed)
            work.append((seed, n1, n2, sites, alphabet, lo, np.random.default_rng([self.random_state, zlib.crc32(seed.encode())])))
            stats["singles_planned"] += n1
            stats["doubles_planned"] += n2

        rows, have = [], set()

        def draw(seed, k, sites, alphabet, lo, rng):
            picked = [int(sites[j]) for j in sorted(rng.choice(len(sites), size=k, replace=False).tolist())]
            edits = []
            for i in picked:
                options = [a for a in alphabet if a != seed[i]]
                a = options[int(rng.integers(len(options)))]
                edits.append({"pos": i, "wt": seed[i], "mut": a, "logodds": float(lo[i, AA.index(a)])})
            return edits

        def fill(k, count_of):
            for seed, n1, n2, sites, alphabet, lo, rng in work:
                need = count_of(n1, n2)
                if need == 0:
                    continue
                got, tries = 0, 0
                while got < need and tries < 200 * need + 1000 and len(sites) >= k:
                    tries += 1
                    edits = draw(seed, k, sites, alphabet, lo, rng)
                    row = _row(seed, edits, sum(e["logodds"] for e in edits))
                    if self.rules.drop_same_composition and same_composition(seed, row["sequence"]):
                        stats["dropped_same_composition"] += 1                  # redrawn, like a duplicate
                        continue
                    if row["sequence"] in known or row["sequence"] in have:
                        if k == 1:
                            stats["singles_dropped_known" if row["sequence"] in known else "singles_dropped_duplicate"] += 1
                        else:
                            stats["doubles_dropped_known_or_duplicate"] += 1
                        continue
                    have.add(row["sequence"])
                    rows.append(row)
                    got += 1
                stats["singles_kept" if k == 1 else "doubles_added"] += got
                stats["shortfall_singles" if k == 1 else "shortfall_doubles"] += need - got

        fill(1, lambda n1, n2: n1)                                   # singles of every seed (seed order), then doubles, as V2 does
        fill(2, lambda n1, n2: n2)

        secs = stats.pop("seconds_per_seed")
        stats.update(n_candidates=len(rows), n_target=stats["singles_planned"] + stats["doubles_planned"], random_state=self.random_state,
                     target_reached=(stats["shortfall_singles"] + stats["shortfall_doubles"] == 0),
                     seconds_scoring=float(sum(secs)), seconds_per_seed_mean=float(np.mean(secs)) if secs else 0.0,
                     seconds_per_seed_max=float(np.max(secs)) if secs else 0.0)
        self.last_stats = stats
        return pd.DataFrame(rows, columns=LINEAGE_COLUMNS)
