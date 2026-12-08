from pathlib import Path

import numpy as np
import pytest

from beaverdam.attacks import ATTACK_PROFILE, partner_slots, shareable_slots
from beaverdam.data import CAT_INDEX, load_slot_data
from beaverdam.defenses import DEFENSES, defended_scores
from beaverdam.fastquery import attacker_rows, make_context
from beaverdam.profiles import PROFILES, assign_mixed, disclose, shares_matrix
from beaverdam.redteam import ATTACK_ALGORITHMS

DATA = Path(__file__).resolve().parent.parent / "data" / "v2_strong"


def full_row(data, profiles, algorithm, tau, defense, H, phantoms):
    n, n_slots = data.X.shape
    m = H.shape[0]
    Hx = np.hstack([H, np.zeros((m, phantoms), dtype=bool)])
    Hx[0, n_slots:] = True
    X = np.vstack([np.hstack([data.X, np.zeros((n, phantoms), dtype=bool)]), Hx])
    cat = np.concatenate([data.slot_cat, np.full(phantoms, CAT_INDEX["academic"])])
    S = shares_matrix([PROFILES[p] for p in profiles + [ATTACK_PROFILE] * m])
    scores = defended_scores(algorithm, disclose(X, cat, S), cat, S, tau, defense)
    return scores[n:, :n]


@pytest.mark.parametrize("algorithm", ATTACK_ALGORITHMS)
def test_fast_rows_match_full_computation(algorithm):
    data = load_slot_data(DATA)
    profiles = assign_mixed(data.n_students, np.random.default_rng(3))
    slots = shareable_slots(data)
    rng = np.random.default_rng(0)
    probes = []
    for s in rng.choice(slots, size=4, replace=False):
        s = int(s)
        probes.append(([s], 0, 1))
        probes.append(([s, *partner_slots(data, s, 2)], 0, 1))
        probes.append(([s], 7, 1))
        probes.append(([s], 0, 4))
    probes.append((list(rng.choice(slots, size=12, replace=False)), 3, 2))
    for defense in DEFENSES:
        if defense.jitter:
            continue
        exact = not (algorithm == "gap_aware_normalized" and defense.crowd > 1)
        ctx = make_context(data, profiles, algorithm, 8.0, defense, 10)
        for base, phantoms, accounts in probes:
            H = np.zeros((accounts, data.X.shape[1]), dtype=bool)
            H[:, base] = True
            fast, _ = attacker_rows(ctx, H, phantoms)
            full = full_row(data, profiles, algorithm, 8.0, defense, H, phantoms)
            if exact:
                np.testing.assert_allclose(fast, full, rtol=1e-6, atol=1e-9)
            else:
                assert ((fast > 0) == (full > 0)).all()
                np.testing.assert_allclose(fast, full, rtol=0.05)
