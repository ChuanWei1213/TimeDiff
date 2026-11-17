import numpy as np
import pytest

from scripts.analyze_condition_loss_ablation import (
    correlation_matrices, independent_statistics, pair_metrics,
)


def test_statistics_against_closed_form_equal_asset_path():
    daily=np.array([.1,-.1]*10+[0.])
    close=np.broadcast_to(np.log1p(daily)[None,:,None],(1,21,10)).copy()
    statistics,logs=independent_statistics(close)
    assert statistics[0,0]==pytest.approx(.99**10-1,abs=1e-14)
    assert statistics[0,1]==pytest.approx(np.log1p(daily).std(ddof=1)*np.sqrt(252),abs=1e-14)
    np.testing.assert_allclose(logs[0],np.log1p(daily),atol=1e-14)


def test_asset_correlation_for_known_positive_and_negative_comovement():
    signs=np.array([1,-1,1,1,-1,1,1,1,-1,1])
    close=np.linspace(-.02,.02,21)[None,:,None]*signs[None,None,:]
    result=correlation_matrices(close)
    np.testing.assert_allclose(result[0],np.outer(signs,signs),atol=1e-14)


def test_shape_diversity_distinguishes_copy_from_permutation_at_same_statistics():
    rng=np.random.default_rng(19)
    first=rng.normal(0,.01,(21,10))
    duplicate=np.stack([first,first])
    varied=np.stack([first,np.roll(first,3,axis=0)])
    duplicate_stats,duplicate_daily=independent_statistics(duplicate)
    varied_stats,varied_daily=independent_statistics(varied)
    np.testing.assert_allclose(duplicate_stats,varied_stats,atol=1e-14)
    args=(np.array([7,7]),np.array([1,1]),np.arange(2),np.ones(10),False)
    clone,_=pair_metrics(duplicate,duplicate_daily,*args)
    shape,_=pair_metrics(varied,varied_daily,*args)
    assert clone['centered_close_rmse_median']==0
    assert shape['centered_close_rmse_median']>0
    assert shape['shape_pairs']==1


def test_historical_diversity_requires_same_background_and_target_source():
    rng=np.random.default_rng(21)
    close=rng.normal(0,.01,(2,21,10))
    _,daily=independent_statistics(close)
    args=(np.array([7,7]),np.array([1,2]),np.arange(2),np.ones(10),True)
    result,pairs=pair_metrics(close,daily,*args)
    assert result['shape_pairs']==0
    assert np.isnan(result['centered_close_rmse_median'])
    assert len(pairs)==0


def test_unit_variance_shape_check_removes_pure_amplitude_change():
    rng=np.random.default_rng(31)
    first=rng.normal(0,.01,(21,10))
    close=np.stack([first,2*first])
    _,daily=independent_statistics(close)
    args=(np.array([7,7]),np.array([1,1]),np.arange(2),np.ones(10),False)
    result,_=pair_metrics(close,daily,*args)
    assert result['centered_close_rmse_median']>0
    assert result['unitvar_centered_close_rmse_median']==pytest.approx(0,abs=1e-14)
