"""Figures shared by the SPX comparison notebooks. Callers save and display them."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle
import numpy as np


def histograms(
    metrics, targets, return_tolerance, volatility_tolerance, colors, styles, *, height=None
):
    """Plot scenario distributions using the same bins across methods."""
    fig, axes = plt.subplots(
        len(targets),
        2,
        figsize=(12, height or 2.9 * len(targets)),
        sharex="col",
        squeeze=False,
        constrained_layout=True,
    )
    for j, (metric, tolerance, title) in enumerate(
        [
            ("actual_return", return_tolerance, "21-day cumulative return"),
            ("actual_volatility", volatility_tolerance, "Annualized log-return volatility"),
        ]
    ):
        lower = min(metrics[metric].min(), (targets[:, j] - tolerance).min())
        upper = max(metrics[metric].max(), (targets[:, j] + tolerance).max())
        bins = np.linspace(lower - 0.01, upper + 0.01, 35)
        for scenario in range(len(targets)):
            ax = axes[scenario, j]
            target = targets[scenario, j]
            ax.axvspan(target - tolerance, target + tolerance, color="#777777", alpha=0.12)
            for label in colors:
                values = metrics.loc[
                    (metrics.method == label) & (metrics.scenario == scenario), metric
                ]
                ax.hist(
                    values,
                    bins=bins,
                    histtype="step",
                    linewidth=1.8,
                    color=colors[label],
                    linestyle=styles[label],
                    label=f"{label} (n={len(values)})",
                )
            ax.axvline(
                target, color="#252525", linestyle=":", linewidth=1.6, label=f"Target {target:.0%}"
            )
            ax.set_title(
                f"S{scenario}: R={targets[scenario, 0]:+.0%}, vol={targets[scenario, 1]:.0%} | {title}"
            )
            ax.set_ylabel("Paths")
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(fontsize=8)
            if scenario == len(targets) - 1:
                ax.set_xlabel(title)
    return fig


def joint_conditions(
    metrics,
    targets,
    return_tolerance,
    volatility_tolerance,
    colors,
    markers,
    *,
    height=None,
    legend_size=9,
):
    """Show the joint hit region for each target."""
    fig, axes = plt.subplots(
        (len(targets) + 1) // 2,
        2,
        figsize=(11, height or 3.8 * ((len(targets) + 1) // 2)),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for scenario, ax in enumerate(axes.flat):
        if scenario >= len(targets):
            ax.set_visible(False)
            continue
        r, v = targets[scenario]
        ax.add_patch(
            Rectangle(
                (r - return_tolerance, v - volatility_tolerance),
                2 * return_tolerance,
                2 * volatility_tolerance,
                facecolor="#777777",
                edgecolor="#555555",
                alpha=0.16,
            )
        )
        for label, marker in markers.items():
            g = metrics[(metrics.method == label) & (metrics.scenario == scenario)]
            ax.scatter(
                g.actual_return,
                g.actual_volatility,
                color=colors[label],
                marker=marker,
                s=16,
                alpha=0.45,
                label=f"{label}: hit {g.hit.mean():.1%}",
            )
        ax.scatter([r], [v], color="#222222", marker="+", s=150, linewidths=2, label="Target")
        ax.set_title(f"S{scenario}: R={r:+.0%}, vol={v:.0%}")
        ax.set_xlabel("21-day cumulative return")
        ax.set_ylabel("Annualized volatility")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=legend_size)
    return fig


def training_curves(loaded, colors, styles, *, diffusion_only=False):
    """Plot logged loss and the best validation checkpoint per run."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for label, data in loaded.items():
        log = data["training"]
        for ax, column in zip(axes, ["train_loss", "validation_condition_mse"]):
            values = (
                log["diffusion_loss"]
                if diffusion_only and column == "train_loss" and "diffusion_loss" in log
                else log[column]
            )
            ax.plot(log.step, values, color=colors[label], linestyle=styles[label], label=label)
            ax.set_xlabel("Diffusion optimizer step")
            ax.set_ylabel("diffusion_loss" if diffusion_only and column == "train_loss" else column)
            ax.legend()
        best = data["meta"]["best_step"]
        score = data["meta"]["best_validation_condition_mse"]
        axes[1].scatter([best], [score], color=colors[label], s=60, zorder=5)
    axes[0].set_title(
        "Diffusion loss (excludes condition penalty)"
        if diffusion_only
        else "Training loss (logged batches)"
    )
    axes[1].set_title("Validation condition MSE (full sampling)")
    return fig


def example_paths(loaded, targets, colors, styles, *, height=None, legend_size=9):
    """Index up to ten sampled close paths to a starting value of 100."""
    fig, axes = plt.subplots(
        (len(targets) + 1) // 2,
        2,
        figsize=(11, height or 3.8 * ((len(targets) + 1) // 2)),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for scenario, ax in enumerate(axes.flat):
        if scenario >= len(targets):
            ax.set_visible(False)
            continue
        for label, data in loaded.items():
            paths = data["paths"]
            for path_id in range(min(10, data["sampling"]["n_paths"])):
                r = (
                    paths[(paths.scenario == scenario) & (paths.path == path_id)]
                    .sort_values("step")
                    .rclose.to_numpy()
                )
                indexed = np.r_[100.0, 100 * np.exp(np.cumsum(r))]
                ax.plot(
                    np.arange(22),
                    indexed,
                    color=colors[label],
                    linestyle=styles[label],
                    alpha=0.45,
                    linewidth=1,
                    label=label if path_id == 0 else None,
                )
        ax.axhline(
            100 * (1 + targets[scenario, 0]),
            color="#333333",
            linestyle=":",
            label="Target endpoint",
        )
        ax.set_title(f"S{scenario}: R={targets[scenario, 0]:+.0%}, vol={targets[scenario, 1]:.0%}")
        ax.set_xlabel("Future trading step (0 = last real close)")
        ax.set_ylabel("Close index (start = 100)")
        ax.set_xticks([0, 7, 14, 21])
        ax.legend(fontsize=legend_size)
    return fig


def condition_loss_components(log):
    """Show the return, volatility and weighted penalties for lambda 0.1."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    axes[0].plot(log.step, log.return_condition_loss, label="Return condition MSE", color="#376C9E")
    axes[0].plot(
        log.step,
        log.volatility_condition_loss,
        label="Volatility condition MSE",
        color="#C47C28",
        linestyle="--",
    )
    axes[1].plot(
        log.step, log.weighted_condition_loss, label="0.1 * (return MSE + vol MSE)", color="#C47C28"
    )
    for ax in axes:
        ax.set_xlabel("Diffusion optimizer step")
        ax.set_ylabel("Loss (logged batch)")
        ax.legend()
    return fig
