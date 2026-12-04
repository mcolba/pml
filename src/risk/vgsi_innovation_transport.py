"""Transport stored iid VGSI innovations through a selected regime."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaincinv

if TYPE_CHECKING:
    from vol_risk.vol_dynamics.vgsi_engine import VGSIEngineConfig
    from vol_risk.vol_dynamics.vgsi_market import ContinuationResult

    from src.data.vgsi import VGSIPath

FloatArray: TypeAlias = NDArray[np.float64]


def _states_for_scenarios(
    states: ArrayLike, *, count: int, state_dimension: int
) -> FloatArray:
    values = np.asarray(states, dtype=float)
    if values.shape == (state_dimension,):
        values = np.broadcast_to(values, (count, state_dimension))
    elif values.shape != (count, state_dimension):
        raise ValueError(
            "states must have shape (state_dimension,) or (scenarios, state_dimension)"
        )
    if not np.isfinite(values).all():
        raise ValueError("states must contain only finite values")
    return values


def _vg_clocks(nu: FloatArray, uniforms: FloatArray, dt: float) -> FloatArray:
    from vol_risk.models.vg_base import SMALL_NU

    clocks = np.full(nu.shape, dt, dtype=float)
    gamma = nu > SMALL_NU
    if np.any(uniforms[gamma] >= 1):
        raise ValueError(
            "non-degenerate VG clock uniforms must be strictly smaller than one"
        )
    clocks[gamma] = nu[gamma] * gammaincinv(dt / nu[gamma], uniforms[gamma])
    if not np.isfinite(clocks).all() or np.any(clocks < 0):
        raise FloatingPointError("inverse VG clocks must be finite and nonnegative")
    return clocks


def transport_vgsi_spot_innovations(
    config: VGSIEngineConfig,
    states: ArrayLike,
    gaussian_iid: ArrayLike,
    vg_clock_uniform: ArrayLike,
) -> FloatArray:
    r"""Transport VGSI innovations under the P law implied by regime states.

    Args:
        config: Archived VGSI engine configuration.
        states: One regime state ``(4 * assets,)`` to broadcast, or one regime
            state per scenario ``(scenarios, 4 * assets)``.
        gaussian_iid: Stored pre-Cholesky normals, shaped
            ``(scenarios, 5 * assets)``.
        vg_clock_uniform: Stored Gamma-clock PITs, shaped
            ``(scenarios, assets)`` in index/residual-factor order.

    Returns:
        Transported index/name log returns shaped ``(scenarios, assets)``.
        Scenario rows remain aligned with the historical IV innovations
        generated from the same iid Gaussian rows.
    """
    from vol_risk.models.vg_base import vg_cumulant
    from vol_risk.vol_dynamics.var import compose
    from vol_risk.vol_dynamics.vgsi_engine import factor_laws

    independent = np.asarray(gaussian_iid, dtype=float)
    uniforms = np.asarray(vg_clock_uniform, dtype=float)
    assets = 1 + config.n_names
    dynamics = compose(
        [factor.dynamics for factor in (config.index, *config.residuals)]
    )
    if independent.ndim != 2 or independent.shape[1] != dynamics.n_shocks:
        raise ValueError(
            f"gaussian_iid must have shape (scenarios, {dynamics.n_shocks})"
        )
    if not len(independent):
        raise ValueError("gaussian_iid must contain at least one scenario")
    if not np.isfinite(independent).all():
        raise ValueError("gaussian_iid must contain only finite values")
    if uniforms.shape != (len(independent), assets):
        raise ValueError(f"vg_clock_uniform must have shape (scenarios, {assets})")
    if not np.isfinite(uniforms).all() or np.any(uniforms < 0) or np.any(uniforms > 1):
        raise ValueError("vg_clock_uniform must lie in the closed unit interval")

    source_states = _states_for_scenarios(
        states, count=len(independent), state_dimension=config.n_state
    )
    standardized = independent @ dynamics.chol.T
    return_normals = standardized[:, dynamics.n_series :]
    if return_normals.shape != (len(independent), assets):
        raise RuntimeError("composed VGSI dynamics have an invalid return-shock layout")

    laws = factor_laws(config, source_states)
    sigma = np.column_stack((laws.index_p[:, 0], laws.residual_p[..., 0]))
    nu = np.column_stack((laws.index_p[:, 1], laws.residual_p[..., 1]))
    theta = np.column_stack((laws.index_p[:, 2], laws.residual_p[..., 2]))
    clocks = _vg_clocks(nu, uniforms, config.dt)
    increments = theta * clocks + sigma * np.sqrt(clocks) * return_normals

    sigma_index_q, nu_index_q, theta_index_q = np.moveaxis(laws.index_q, -1, 0)
    sigma_residual_q, nu_residual_q, theta_residual_q = np.moveaxis(
        laws.residual_q, -1, 0
    )
    beta = np.asarray(config.beta, dtype=float)
    omega_index = -vg_cumulant(sigma_index_q, nu_index_q, theta_index_q, 1.0)
    lambda_name = -vg_cumulant(
        sigma_index_q[:, None],
        nu_index_q[:, None],
        theta_index_q[:, None],
        beta,
    ) - vg_cumulant(sigma_residual_q, nu_residual_q, theta_residual_q, 1.0)
    index_returns = (config.r - config.q_idx + omega_index) * config.dt + increments[
        :, 0
    ]
    name_returns = (
        (config.r - config.q_sn + lambda_name) * config.dt
        + beta * increments[:, :1]
        + increments[:, 1:]
    )
    returns = np.column_stack((index_returns, name_returns))
    if not np.isfinite(returns).all():
        raise FloatingPointError("transported VGSI returns must be finite")
    return returns


def transport_vgsi_spot_scenarios(
    path: VGSIPath, origin: int | None = None
) -> FloatArray:
    """Transport all archived innovation rows under one path-date P law.

    Args:
        path: VGSI path containing stored Gaussian and clock primitives.
        origin: Source-date index whose VGSI law is applied to every row. The
            terminal date is used when omitted.

    Returns:
        Transported index/name log returns shaped ``(transitions, assets)``.
    """
    if path.gaussian_iid is None or path.vg_clock_uniform is None:
        raise ValueError(
            "VGSI path must contain gaussian_iid and vg_clock_uniform innovations"
        )
    source = len(path.times) - 1 if origin is None else origin
    if (
        isinstance(source, bool)
        or not isinstance(source, (int, np.integer))
        or not 0 <= source < len(path.times)
    ):
        raise ValueError("origin must index a date in the loaded path")
    return transport_vgsi_spot_innovations(
        path.engine_config(),
        path.states[int(source)],
        path.gaussian_iid,
        path.vg_clock_uniform,
    )


def transport_vgsi_continuation(
    path: VGSIPath,
    origin: int | None = None,
    *,
    scenario_ids: ArrayLike | None = None,
    state_seed: int | None = None,
) -> ContinuationResult:
    """Replay archived primitives as a joint terminal-law DGP continuation.

    Spot returns and next VGSI states are reconstructed from the same selected
    iid Gaussian rows. By default the archived state innovations are replayed
    exactly. When ``state_seed`` is supplied, state innovations are instead
    redrawn from their DGP conditional law given each retained return-normal
    row. The latter preserves the configured spot/state dependence while making
    the DGP IV draw independent of the archived historical IV innovation.

    Args:
        path: VGSI path containing stored primitive innovations.
        origin: Source-date state and spots. The terminal date is used when
            omitted.
        scenario_ids: Optional transition-row indices to replay, in output
            order. Every archived row is replayed when omitted.
        state_seed: Optional seed for an independent conditional state draw.
            ``None`` replays the archived state innovations exactly.

    Returns:
        A one-step continuation whose spots follow the selected archived return
        primitives and whose states are joint replay or conditional DGP draws.
    """
    from scipy.stats import invgauss
    from vol_risk.vol_dynamics.vgsi_engine import _market_var, decode_state
    from vol_risk.vol_dynamics.vgsi_market import ContinuationResult
    from vol_risk.vol_dynamics.vgsi_shocks import apply_residual_v0_scale

    if path.gaussian_iid is None or path.vg_clock_uniform is None:
        raise ValueError(
            "VGSI path must contain gaussian_iid and vg_clock_uniform innovations"
        )
    source_index = len(path.times) - 1 if origin is None else origin
    if (
        isinstance(source_index, bool)
        or not isinstance(source_index, (int, np.integer))
        or not 0 <= source_index < len(path.times)
    ):
        raise ValueError("origin must index a date in the loaded path")

    if scenario_ids is None:
        indices = np.arange(len(path.gaussian_iid), dtype=np.int64)
    else:
        raw_indices = np.asarray(scenario_ids)
        if (
            raw_indices.ndim != 1
            or not len(raw_indices)
            or raw_indices.dtype.kind not in "iu"
            or raw_indices.dtype.kind == "b"
        ):
            raise ValueError("scenario_ids must be a nonempty integer vector")
        indices = raw_indices.astype(np.int64, copy=False)
        if len(np.unique(indices)) != len(indices):
            raise ValueError("scenario_ids must not contain duplicates")
        if np.any(indices < 0) or np.any(indices >= len(path.gaussian_iid)):
            raise ValueError("scenario_ids must index archived transition rows")

    config = path.engine_config()
    independent = path.gaussian_iid[indices]
    clock_uniforms = path.vg_clock_uniform[indices]
    source_states = _states_for_scenarios(
        path.states[int(source_index)],
        count=len(indices),
        state_dimension=config.n_state,
    )
    returns = transport_vgsi_spot_innovations(
        config, source_states, independent, clock_uniforms
    )

    model, params = _market_var(config)
    if independent.shape != (len(indices), params.n_shocks):
        raise ValueError(f"gaussian_iid must have shape (scenarios, {params.n_shocks})")
    standardized = independent @ params.chol.T
    if state_seed is None:
        state_standardized = standardized[:, : params.n_series]
    else:
        if (
            isinstance(state_seed, bool)
            or not isinstance(state_seed, (int, np.integer))
            or state_seed < 0
        ):
            raise ValueError("state_seed must be a nonnegative integer or None")
        state_count = params.n_series
        covariance = np.asarray(params.corr, dtype=float)
        state_covariance = covariance[:state_count, :state_count]
        cross_covariance = covariance[:state_count, state_count:]
        return_covariance = covariance[state_count:, state_count:]
        conditional_weights = np.linalg.solve(return_covariance, cross_covariance.T)
        conditional_mean = standardized[:, state_count:] @ conditional_weights
        conditional_covariance = (
            state_covariance - cross_covariance @ conditional_weights
        )
        conditional_covariance = 0.5 * (
            conditional_covariance + conditional_covariance.T
        )
        eigenvalues, eigenvectors = np.linalg.eigh(conditional_covariance)
        tolerance = 1e-12 * max(1.0, float(np.max(np.abs(eigenvalues))))
        if np.any(eigenvalues < -tolerance):
            raise FloatingPointError(
                "conditional VGSI state covariance is not positive semidefinite"
            )
        factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
        conditional_noise = np.random.default_rng(int(state_seed)).standard_normal(
            (len(indices), state_count)
        )
        state_standardized = conditional_mean + conditional_noise @ factor.T
    state_innovations = state_standardized * params.d
    dependence = config.residual_dependence
    if dependence.distribution == "shared_nig":
        shape = dependence.inverse_gaussian_shape
        if state_seed is None:
            if path.shared_nig_uniform is None:
                raise ValueError(
                    "shared-NIG VGSI paths must contain shared_nig_uniform innovations"
                )
            uniforms = np.asarray(path.shared_nig_uniform[indices], dtype=float)
            if (
                uniforms.shape != (len(indices),)
                or not np.isfinite(uniforms).all()
                or np.any(uniforms < 0)
                or np.any(uniforms >= 1)
            ):
                raise ValueError(
                    "shared_nig_uniform must contain probabilities in [0, 1)"
                )
            clocks = invgauss.ppf(uniforms, mu=1.0 / shape, scale=shape)
        else:
            dependence_rng = np.random.default_rng(
                np.random.SeedSequence(int(state_seed), spawn_key=(1,))
            )
            clocks = dependence_rng.wald(mean=1.0, scale=shape, size=len(indices))
        if not np.isfinite(clocks).all() or np.any(clocks < 0):
            raise FloatingPointError(
                "inverse shared-NIG clocks must be finite and nonnegative"
            )
        state_innovations = apply_residual_v0_scale(
            state_innovations, np.sqrt(clocks), config.n_names
        )
    elif path.shared_nig_uniform is not None:
        raise ValueError(
            "shared_nig_uniform is only valid for shared-NIG residual dependence"
        )

    next_states = model.step(
        params, source_states[:, np.newaxis, :], state_innovations
    )[:, 0, :]
    decode_state(next_states, config.n_names, vol_floor=config.vol_floor)
    source = path.snapshot(int(source_index))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        index_spot = source.index_spot * np.exp(returns[:, 0])
        name_spot = source.name_spot * np.exp(returns[:, 1:])
    if (
        not np.isfinite(index_spot).all()
        or not np.isfinite(name_spot).all()
        or np.any(index_spot <= 0)
        or np.any(name_spot <= 0)
    ):
        raise FloatingPointError("transported continuation spots must be positive")
    return ContinuationResult(
        config,
        source,
        np.asarray(index_spot, dtype=float),
        np.asarray(name_spot, dtype=float),
        np.asarray(next_states, dtype=float),
        seed=None,
    )
