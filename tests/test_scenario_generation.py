from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from data_provider.dow10_cond import COLUMNS, CLOSE_INDICES, Scaler, load_features
from scenario_generation import (
    SPLITS, background_pool, condition_hits, error_interval, generate_split,
    integer_interval, known_floors, make_forecasts, select_candidates,
)


DATA = Path(__file__).resolve().parents[1] / "datasets/dow10/prices_2004.csv"


def test_error_denominator_sign_floor_and_legal_support():
    assert error_interval(.1, .2, .02) == pytest.approx((.08, .125))
    assert error_interval(-.1, .2, .02) == pytest.approx((-.125, -.08))
    assert error_interval(0, .2, .01) == pytest.approx((-.01, .01))
    assert error_interval(.01, .2, .03)[0] < 0
    assert error_interval(.1, .2, .4, lower=0)[0] == 0
    assert error_interval(-.9, .2, 1, lower=np.nextafter(-1.,0.))[0] > -1
    assert integer_interval(21) == (16, 26)
    assert integer_interval(190) == (159, 237)
    assert integer_interval(1) == (1, 6)


def test_floor_is_absolute_of_simple_return_mean_and_is_causal():
    dates = pd.bdate_range("2016-01-01", periods=80)
    f = pd.DataFrame(np.zeros((80,30)), columns=COLUMNS, index=dates)
    daily = np.resize([.04, -.03, .01], 80)
    f.loc[:, [COLUMNS[i] for i in CLOSE_INDICES]] = np.log1p(daily)[:,None]
    release = dates[60]
    mr, mv = known_floors(f, release)
    assert mr == pytest.approx(abs(daily[40:61].mean()), abs=1e-14)
    assert mr != pytest.approx(np.abs(daily[40:61]).mean())
    expected_vols = [np.std(np.log1p(daily)[j-20:j+1], ddof=1)*np.sqrt(252) for j in range(40,61)]
    assert mv == pytest.approx(np.mean(expected_vols), abs=1e-14)
    f.loc[f.index > release] = np.nan
    assert known_floors(f, release) == pytest.approx((mr,mv))


def test_forecasts_do_not_shift_targets_and_e0_bypasses_all_errors():
    _, features = load_features(DATA)
    result = make_forecasts(features, 0)
    pd.testing.assert_frame_equal(result, make_forecasts(features, 0))
    assert len(result) == 6
    for _, group in result.groupby("event"):
        e0, e1 = (group.loc[group.setting == s].iloc[0] for s in ("E0", "E1"))
        assert e0.predicted_return == e0.actual_return
        assert e0.predicted_volatility == e0.actual_volatility
        assert e0.activation_start == e0.nominal_event_start
        assert e0.activation_last_inclusive == e0.nominal_event_end
        assert e0.condition_start == e1.condition_start
        assert e0.condition_end == e1.condition_end
        assert e1.return_lower <= e1.predicted_return <= e1.return_upper
        assert e1.volatility_lower <= e1.predicted_volatility <= e1.volatility_upper
        assert e1.wait_lower <= e1.predicted_wait_days <= e1.wait_upper
        release_i = features.index.get_loc(pd.Timestamp(e1.release_date))
        start_i = features.index.get_loc(pd.Timestamp(e1.activation_start))
        assert start_i - release_i == e1.predicted_wait_days
    # Changing the realized market on activation dates must not relocate labels.
    assert (result.condition_days == 21).all()


def test_background_histories_and_references_are_split_disjoint():
    _, f = load_features(DATA)
    all_days = []
    for split, (lo,hi,needed) in SPLITS.items():
        pool = background_pool(f, lo, hi)
        assert len(pool)*20 >= needed
        covered = set()
        for s in pool:
            assert f.index[s-63] >= pd.Timestamp(lo)
            assert f.index[s+20] <= pd.Timestamp(hi)
            covered.update(f.index[s-63:s+21])
        for prior in all_days:
            assert covered.isdisjoint(prior)
        all_days.append(covered)


def test_generation_gate_is_per_forecast_not_forecast_interval():
    actual = np.array([[-.11,.22],[-.13,.22],[.001,0],[0,0]])
    targets = np.array([[-.1,.2],[-.1,.2],[0,0],[0,0]])
    hit, absolute, relative = condition_hits(actual, targets)
    assert hit.tolist() == [True,False,False,True]
    assert absolute[2,0] == .001
    assert np.isnan(relative[2]).all()


def test_selection_caps_background_and_keeps_failures_visible():
    raw = np.arange(31*21*30, dtype=np.float32).reshape(31,21,30)
    ids = np.r_[np.zeros(25), np.ones(6)]
    eligible = np.ones(31, dtype=bool)
    raw[26] = raw[25]
    keep, reason = select_candidates(eligible, ids, raw, needed=28)
    assert keep.sum() == 25
    assert np.sum(keep & (ids == 0)) == 20
    assert reason[26] == "exact_duplicate"
    assert np.sum(reason == "background_cap") == 5
    assert len(reason) == 31


def test_failed_generation_persists_all_candidates_and_zero_future_decoder(tmp_path):
    prices, f = load_features(DATA)
    fs = Scaler.fit(f.loc["2005":"2017"].to_numpy())
    cs = Scaler([0,.2],[.05,.1])
    class Spy:
        device = torch.device("cpu")
        def __call__(self, history, _, dec, __, sample_times, market_condition):
            assert torch.count_nonzero(dec[:,-21:]) == 0
            return (torch.zeros(len(history),1,21,30),)
    pool = background_pool(f,"2005-01-01","2017-12-31")
    summary = generate_split(Spy(),fs,cs,f,prices,pool,pool,
                             {"predicted_return":-.7,"predicted_volatility":2.},
                             "train",3,tmp_path/"failed",7,batch_size=8)
    assert summary["status"] == "generation_failed_insufficient_paths"
    assert summary["generated"] == 15
    assert summary["retained"] == 0
    with np.load(tmp_path/"failed/candidates.npz") as saved:
        assert saved["raw_features"].shape == (15,21,30)
        assert (saved["target"][:,0] == -.7).all()
    with np.load(tmp_path/"failed/paths.npz") as saved:
        assert saved["close"].shape == (0,21,10)
