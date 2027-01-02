"""Shared TimeDiff configuration for SPX and conditional Dow 10 experiments."""
from types import SimpleNamespace

from data_provider.common import PRED_LEN, SEQ_LEN

LABEL_LEN = 21


def build_model_args(device, *, num_vars, channels, parameterization, sampler,
                     market_condition_dim=2, future_mixup=False):
    """Return a fresh namespace so a training run can attach its fitted scalers."""
    import torch

    return SimpleNamespace(
        device=torch.device(device), num_vars=num_vars, seq_len=SEQ_LEN, label_len=LABEL_LEN,
        pred_len=PRED_LEN, diff_steps=100, sampling_steps=20, UNet_Type='CNN',
        type_sampler=sampler, parameterization=parameterization, features='M',
        market_condition_dim=market_condition_dim, vis_ar_part=False,
        use_future_mixup=future_mixup,
        use_window_normalization=False, ddpm_inp_embed=channels,
        ddpm_dim_diff_steps=channels, ddpm_channels_conv=channels,
        ddpm_channels_fusion_I=channels, ddpm_layers_inp=5, ddpm_layers_I=5,
        ddpm_layers_II=5, cond_ddpm_num_layers=5, cond_ddpm_channels_conv=channels,
        ablation_study_F_type='CNN', ablation_study_case='none',
        our_ddpm_clip=100., noise_dist='gaussian', use_xt_residual=False,
        use_volatility_loss=False, use_leverage_loss=False, use_fat_tail_loss=False,
        lambda_energy_max=0., lambda_cross_max=0.,
    )


def decoder(history, future=None):
    """Append the training target or a zero placeholder to the recent history."""
    import torch

    if future is None:
        future = torch.zeros(history.shape[0], PRED_LEN, history.shape[-1], device=history.device)
    return torch.cat([history[:, -LABEL_LEN:], future], dim=1)
