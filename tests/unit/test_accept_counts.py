"""Per-iteration accepted-move counts: shape, agreement with the sampler's own
log of accepted moves, and no effect on the draws."""
import numpy as np
import pytest

from bart_playground.bart import DefaultBART, MultiBART, ParallelTemperingBART
from bart_playground.samplers import ACCEPT_COUNT_MOVES, _accept_count_column


def _data():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 3))
    y = X[:, 0] + rng.normal(size=40)
    return X, y


def _models():
    common = dict(ndpost=15, nskip=4, n_trees=6, random_state=11, tol=1)
    pt = dict(temperatures=[1.0, 1.5, 2.5], swap_interval=3)
    return {
        "default": lambda: DefaultBART(**common),
        "mtmh": lambda: MultiBART(multi_tries=3, **common),
        "default_pt": lambda: ParallelTemperingBART(n_jobs=1, **pt, **common),
        "mtmh_pt": lambda: ParallelTemperingBART(n_jobs=1, sampler_kind="multi", multi_tries=3, **pt, **common),
        "mtmh_pt_parallel": lambda: ParallelTemperingBART(n_jobs=2, sampler_kind="multi", multi_tries=3, **pt, **common),
    }


def _expected_from_log(sampler):
    rows = []
    for accepted in sampler.accepted_moves_logmh:
        row = [0] * len(ACCEPT_COUNT_MOVES)
        for move_key, _ in accepted:
            row[_accept_count_column(move_key)] += 1
        rows.append(row)
    return np.asarray(rows, dtype=np.int64).reshape(len(rows), len(ACCEPT_COUNT_MOVES))


@pytest.mark.parametrize("name", list(_models()))
def test_counts_match_log_and_leave_draws_unchanged(name):
    X, y = _data()
    make = _models()[name]
    off = make().fit(X, y, quietly=True)
    on = make().set_record_accept_counts(True).fit(X, y, quietly=True)

    counts = on.accept_counts()
    assert counts.shape == (on.ndpost + on.nskip, len(ACCEPT_COUNT_MOVES))
    assert counts.sum() > 0
    assert (counts.sum(axis=1) <= 6).all()
    np.testing.assert_array_equal(counts, _expected_from_log(on.sampler))
    np.testing.assert_array_equal(
        counts.sum(axis=0),
        [sum(v for k, v in on.sampler.move_accepted_counts.items() if _accept_count_column(k) == c)
         for c in range(len(ACCEPT_COUNT_MOVES))],
    )

    assert off.accept_counts().shape == (0, len(ACCEPT_COUNT_MOVES))
    assert len(off.trace) == len(on.trace)
    for sa, sb in zip(off.trace, on.trace):
        np.testing.assert_array_equal(sa.global_params["eps_sigma2"], sb.global_params["eps_sigma2"])
        for ta, tb in zip(sa.trees, sb.trees):
            for attribute in ("vars", "thresholds", "leaf_vals"):
                np.testing.assert_array_equal(getattr(ta, attribute), getattr(tb, attribute))

