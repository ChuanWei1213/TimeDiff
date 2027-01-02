"""Compatibility of the original SPX and Dow 10 experiment entry points."""

import numpy as np
import pytest
import torch

import dow10_cond_experiment as dow
import spx_experiment as spx
from data_provider import dow10_cond
from data_provider import spx as spx_data


def test_model_settings_are_independent_across_experiments():
    index = spx.model_args('cpu', 16, False, 'noise', 'none', future_mixup=True)
    portfolio = dow.model_args('cpu', 16, 'noise', 'none')
    expected = dict(vars(index), num_vars=30, market_condition_dim=2, use_future_mixup=False)
    assert vars(portfolio) == expected
    assert (index.num_vars, index.market_condition_dim, index.use_future_mixup) == (3, 0, True)
    portfolio.lambda_condition = .5
    assert not hasattr(dow.model_args('cpu'), 'lambda_condition')


@pytest.mark.parametrize('experiment,provider,width', [(spx, spx_data, 3), (dow, dow10_cond, 30)])
def test_checkpoint_scaling_and_decoder_layout(experiment, provider, width):
    # The last column has zero variance and must retain the historical scale floor.
    raw = np.arange(84 * width, dtype=np.float64).reshape(84, width)
    raw[:, -1] = 1.5
    scaler = provider.Scaler.fit(raw[:63])
    state = scaler.state()
    assert state['scale'][-1] == 1e-8
    restored = provider.Scaler(**state)
    normalized = restored.transform(raw)
    assert normalized.dtype == np.float32
    np.testing.assert_allclose(restored.inverse(normalized), raw, atol=1e-4)
    history = torch.from_numpy(normalized[:63]).unsqueeze(0)
    target = torch.from_numpy(normalized[63:]).unsqueeze(0)
    train = experiment.decoder(history, target)
    inference = experiment.decoder(history)
    assert torch.equal(train, torch.cat([history[:, -21:], target], dim=1))
    assert torch.equal(inference, torch.cat([history[:, -21:], torch.zeros_like(target)], dim=1))
