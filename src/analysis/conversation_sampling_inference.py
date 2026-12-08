import math
from scipy.stats import norm
from scipy.optimize import brentq
import pandas as pd

# ----------------------------------------------------------------------
# 1. Closed-form: conversation-level n for a proportion
# ----------------------------------------------------------------------
def n_conversations(N=228412, p=0.5, E=0.05, confidence=0.95):
    """
    Solve for required number of CONVERSATIONS.
    N : corpus size
    p : expected proportion (0.5 = conservative)
    E : target margin of error (half-width)
    confidence : e.g. 0.95
    """
    Z = norm.ppf(1 - (1 - confidence) / 2)
    n0 = (Z**2 * p * (1 - p)) / (E**2)
    n  = n0 / (1 + (n0 - 1) / N)     # finite-population correction
    return math.ceil(n)


# ----------------------------------------------------------------------
# 2. Inverse solver: given n, what MOE do I get? (and vice-versa)
# ----------------------------------------------------------------------
def moe_given_n(n, N=228412, p=0.5, confidence=0.95):
    """Solve for margin of error E given a chosen sample size n."""
    Z = norm.ppf(1 - (1 - confidence) / 2)
    # invert finite-pop correction
    n0 = n * (N - 1) / (N - n) if n < N else float("inf")
    return Z * math.sqrt(p * (1 - p) / n0)


def solve_n_for_target_moe(E_target, N=228412, p=0.5, confidence=0.95):
    """
    Root-find n so that moe_given_n(n) == E_target.
    Equivalent to closed form but demonstrates the solver pattern
    you can reuse for power / two-proportion cases.
    """
    f = lambda n: moe_given_n(n, N, p, confidence) - E_target
    # bracket: n=1 gives huge MOE, n=N gives ~0
    return math.ceil(brentq(f, 1, N - 1))


# ----------------------------------------------------------------------
# 3. Percentile sweep at conversation level
#    Two useful readings of "percentile":
#      (a) confidence level percentiles (90/95/99)
#      (b) margin-of-error percentiles (1/2/3/5/10)
#    We produce both, plus a grid.
# ----------------------------------------------------------------------
def conversation_sample_grid(N=228412, p=0.5):
    confs   = [0.90, 0.95, 0.99]
    margins = [0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10]
    rows = []
    for c in confs:
        for e in margins:
            rows.append({
                "confidence": c,
                "moe": e,
                "n_conversations": n_conversations(N, p, e, c),
            })
    return pd.DataFrame(rows)


def conversation_sample_by_confidence(N=228412, p=0.5, E=0.05):
    """Sweep confidence levels (90/95/99 ... up to 99.9)."""
    rows = []
    for c in [0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999]:
        rows.append({
            "confidence": c,
            "n_conversations": n_conversations(N, p, E, c),
            "moe_achieved": moe_given_n(
                n_conversations(N, p, E, c), N, p, c
            ),
        })
    return pd.DataFrame(rows)


def conversation_sample_by_moe(N=228412, p=0.5, confidence=0.95):
    """Sweep MOE values and solve for n."""
    rows = []
    for E in [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10]:
        n = n_conversations(N, p, E, confidence)
        rows.append({
            "target_moe": E,
            "n_conversations": n,
            "moe_check": round(moe_given_n(n, N, p, confidence), 5),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 4. Conversation-length percentiles — allocate n
# ----------------------------------------------------------------------
def n_by_length_stratum(
    N=228412,
    p=0.5,
    E=0.05,
    confidence=0.95,
    lengths=range(6, 21),
    weights=None,
):
    """
    Returns conversations to sample per length stratum.
    weights : dict {length: share_of_corpus}. If None, uniform.
    Uses proportional allocation from the overall n.
    """
    lengths = list(lengths)
    if weights is None:
        weights = {L: 1 / len(lengths) for L in lengths}
    total = sum(weights.values())
    weights = {L: w / total for L, w in weights.items()}

    n_total = n_conversations(N, p, E, confidence)
    rows = []
    for L in lengths:
        N_L = int(round(N * weights[L]))
        n_L = math.ceil(n_total * weights[L])
        rows.append({
            "length_phrases": L,
            "corpus_share": round(weights[L], 4),
            "N_stratum": N_L,
            "n_conversations": n_L,
        })
    df = pd.DataFrame(rows)
    df.attrs["n_total"] = n_total
    return df
