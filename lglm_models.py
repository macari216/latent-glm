from typing import Any, Callable, Optional, Tuple, Union, List
from nemos.typing import ArrayLike

import jax
import numpy as np
import jax.numpy as jnp

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from functools import partial
from poisson_point_process import utils
from poisson_point_process._regularizer_builder_PP import instantiate_regularizer
from poisson_point_process.optax_optimistix_solvers import OptimistixOptaxStochasticAdamRoP, OptimistixOptaxStochasticProximalAdamRoP


# the simplest version for now

### sin/cos basis
@partial(jax.jit, static_argnums=(1, 2))
def eta_eval(t, T, P, P_vals):
    omega_0 = 2 * jnp.pi / T

    omega_t = t[:, None] * (P_vals * omega_0)

    cos_basis = jnp.cos(omega_t)
    sin_basis = jnp.sin(omega_t)

    basis = jnp.stack([cos_basis, sin_basis], axis=-1).reshape(t.shape[0], P)

    return basis

def FourierEval(T, P, P_vals=None):
    # if not provided, use uniform spacing
    if P_vals is None:
        num_freqs = P // 2
        P_vals = jnp.arange(1, num_freqs + 1)
    eval_func = lambda t: eta_eval(t, T, P, P_vals)
    return eval_func


# models
class JointLatentGLM:
    def __init__(
            self,
            recording_time: Any,
            M_samples: int,
            history_window: float,
            glm_basis: Callable,
            latent_basis: Callable,
            fourier_basis: Callable,
            regularizer: str = "UnRegularized",
            regularizer_strength: Optional[float] = None,
            random_key: ArrayLike = jax.random.PRNGKey(0),
            inverse_link_function: Optional[Callable] = jnp.exp,
            scan_size: Optional[int] = 1,
            solver_kwargs: dict = None,
    ):
        self.regularizer = regularizer
        self.regularizer_strength = regularizer_strength
        self.solver_kwargs = solver_kwargs
        self.solver = None
        self.intercept_ = None
        self.coef_ = None
        self.loadings_ = None
        self.latents_ = None
        self.solver_state_ = None

        self.M_samples = M_samples
        self.scan_size = scan_size
        self.random_key = random_key
        self.T = None
        self.max_window = None
        self.M_grid = None

        self.inverse_link_function = inverse_link_function
        self.recording_time = recording_time
        self.history_window = history_window
        self.basis_fn_phi = glm_basis
        self.basis_fn_nu = latent_basis
        self.basis_fn_eta=fourier_basis

    def _set_final_params(self, params: Any):
        """Unpack and store params pytree to coef_ and intercept_."""
        self.coef_ = params[0]
        self.intercept_ = params[1]
        self.loadings_ = params[2]
        self.latents_ = params[3]

    def build_sampling_grid(self):
        dt = self.recording_time.tot_length() / self.M_samples
        starts, ends =  self.recording_time.start,  self.recording_time.end
        M_sub = jnp.floor((ends - starts) / dt).astype(int)
        M_sub = M_sub.at[-1].set(self.M_samples - jnp.sum(M_sub[:-1]))

        return jnp.concatenate([jnp.linspace(s + dt, e, m) - dt / 2 for s, e, m in zip(starts, ends, M_sub)])

    def draw_mc_sample(self, X, M, random_key):
        """draw sample for a Monte-Carlo estimate of /int_0^T(lambda(t))dt"""
        dt = self.recording_time.tot_length() / M
        epsilon_m = jax.random.uniform(random_key, shape=(M,), minval=0.0, maxval=dt)
        tau_m = self.M_grid + epsilon_m
        tau_m_idx = jnp.searchsorted(X[0], tau_m)
        mc_spikes = jnp.vstack((tau_m, tau_m_idx))

        return mc_spikes

    def lambda_tilde_latent(self, t, C, z):
        nu_t = self.basis_fn_nu(z, t)
        lam_tilde = nu_t @ C.T

        return lam_tilde

    def lambda_tilde_glm(self, dts, w, b):
        # w = jnp.zeros_like(w)
        fx = self.basis_fn_phi(dts)
        lam_tilde = jnp.sum(fx[:, :, None] * w, axis=(0, 1)) + b
        return lam_tilde

    def compute_summed_ll(self, X, y, params):
        w, b, C, z = params
        # assumes all-to-all
        w = w.reshape(w.shape[1], -1, w.shape[1])

        # body of the scan function
        def scan_fn(lam_s, i):
            spk_in_window = utils.slice_array(
                X, i[-1].astype(int), self.max_window
            )
            dts = spk_in_window[0] - i[0]
            lam_tilde_glm = self.lambda_tilde_glm(dts, w[spk_in_window[1].astype(int), :, i[1].astype(int), None],
                                             b[i[1].astype(int)])

            lam_tilde_lat = self.lambda_tilde_latent(jnp.atleast_1d(i[0]), C[i[1].astype(int)], z)
            lam_s += jnp.log(self.inverse_link_function(lam_tilde_glm + lam_tilde_lat)).sum()

            return lam_s, None

        scan_vmap = jax.vmap(lambda idxs: jax.lax.scan(scan_fn, jnp.array(0), idxs), in_axes=0)

        shifted_spikes_array, padding = utils.reshape_for_vmap(y, self.scan_size)
        out, _ = scan_vmap(shifted_spikes_array)
        sub, _ = scan_vmap(padding[None, :])

        return jnp.sum(out) - jnp.sum(sub)

    def compute_MC_est(self, X, y, M, params):
        w, b, C, z = params
        w = w.reshape(w.shape[1], -1, w.shape[1])

        def scan_fn(lam_s, i):
            spk_in_window = utils.slice_array(
                X, i[-1].astype(int), self.max_window
            )
            dts = spk_in_window[0] - i[0]
            lam_tilde_glm = self.lambda_tilde_glm(dts, w[spk_in_window[1].astype(int)], b)

            lam_tilde_lat = self.lambda_tilde_latent(jnp.atleast_1d(i[0]), C, z)

            lam_s += self.inverse_link_function(lam_tilde_glm + lam_tilde_lat).sum(0)

            return lam_s, None

        n_target = C.shape[0]

        scan_vmap = jax.vmap(lambda idxs: jax.lax.scan(scan_fn, jnp.zeros(n_target), idxs), in_axes=0)

        shifted_spikes_array, padding = utils.reshape_for_vmap(y, self.scan_size)
        out, _ = scan_vmap(shifted_spikes_array)
        sub, _ = scan_vmap(padding[None, :])

        return (self.T / M) * (jnp.sum(out) - jnp.sum(sub))

    def nll(self, X, y, params, random_key):

        log_lam_y =self.compute_summed_ll(X, y, params)

        mc_samples = self.draw_mc_sample(X, self.M_samples, random_key)
        mc_estimate = self.compute_MC_est(X, mc_samples, self.M_samples, params)

        nll = mc_estimate - log_lam_y

        return nll

    def compute_loss(self, params_with_key, X, y):

        params = params_with_key[:-1]
        key = params_with_key[-1].astype(jnp.uint32)

        new_key, _ = jax.random.split(key)

        neg_ll = self.nll(X, y, params, new_key)

        return neg_ll

    def _params_add_key(self, init_params):
        return init_params + (self.random_key.astype(jnp.float64), )

    def _initialize_data_params(self, X, y):
        if self.max_window is None:
            self.max_window = int(
                jnp.maximum(
                    utils.compute_max_window_size(jnp.array([-self.history_window, 0]), y[0], X[0]),
                    utils.compute_max_window_size(jnp.array([-self.history_window, 0]), X[0], X[0])
                )
            )
        if self.T is None:
            self.T = self.recording_time.tot_length()
        if self.M_grid is None:
            self.M_grid = self.build_sampling_grid()

    def init_solver(self, X, y, init_params, reg_kwargs:Optional[dict] = None):
        self._initialize_data_params(X, y)
        X, y = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window, y)

        if reg_kwargs is None:
            reg_kwargs = {}
        regularizer = instantiate_regularizer(name=self.regularizer, **reg_kwargs)

        if self.regularizer in ["Lasso", "GroupLasso"]:
            self.solver = OptimistixOptaxStochasticProximalAdamRoP(
                self.compute_loss,
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        else:
            self.solver = OptimistixOptaxStochasticAdamRoP(
                self.compute_loss,
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        init_params = self._params_add_key(init_params)
        opt_state = self.solver.init_state(init_params, X, y)

        return opt_state

    def update(self, params, state, X, y):
        self._initialize_data_params(X, y)
        X, y = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window, y)

        params_with_key = self._params_add_key(params)

        new_params, new_state =  self.solver.update(params_with_key, state, X, y)

        self._set_final_params(new_params[:-1])
        self.solver_state_ = new_state

        return (new_params[:-1], new_state)

    def init_and_run_solver(self, X, y, init_params, reg_kwargs:Optional[dict] = None):
        self._initialize_data_params(X, y)
        X, y = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window, y)

        if reg_kwargs is None:
            reg_kwargs = {}
        regularizer = instantiate_regularizer(name=self.regularizer, **reg_kwargs)

        if self.regularizer in ["Lasso", "GroupLasso"]:
            self.solver = OptimistixOptaxStochasticProximalAdamRoP(
                self.compute_loss,
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        else:
            self.solver = OptimistixOptaxStochasticAdamRoP(
                self.compute_loss,
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        init_params = self._params_add_key(init_params)
        self.solver.init_state(init_params, X, y)

        params, state = self.solver.run(init_params, X, y)

        self._set_final_params(params[:-1])
        self.solver_state_ = state

        return self

    def predict(
            self,
            X: ArrayLike,
            params: Tuple,
            time_int: Union[ArrayLike, Tuple, List],
            bin_size: Optional = 0.001,
            scan_size: Optional = None,
    ) -> jnp.ndarray:
        """Predict rates based on fit parameters."""

        def int_f_scan(carry, t):
            spk_in_window = utils.slice_array(
                X, t[-1].astype(int), self.max_window
            )
            dts = spk_in_window[0] - t[0]

            lat_rate = self.lambda_tilde_latent(jnp.atleast_1d(t[0]), C, z)
            glm_rate = self.lambda_tilde_glm(dts, w[spk_in_window[1].astype(int)], b)

            pred_rate = self.inverse_link_function(lat_rate + glm_rate).sum(0)
            return None, pred_rate

        scan_vmap = jax.vmap(lambda idxs: jax.lax.scan(int_f_scan, None, idxs), in_axes=0, out_axes=1)

        start, end = time_int
        duration = end - start

        if scan_size is None:
            scan_size = self.scan_size

        w, b, C, z = params
        w = w.reshape(w.shape[1], -1, w.shape[1])
        n_target = w.shape[-1]
        X = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window)

        bin_times = jnp.linspace(start + bin_size, end, int(duration / bin_size)) - bin_size / 2
        bin_idx = jnp.searchsorted(X[0], bin_times, "right")
        bin_array, _ = utils.reshape_for_vmap(jnp.vstack((bin_times, bin_idx)), scan_size)
        _, out = scan_vmap(bin_array)
        return out.reshape(-1, n_target).squeeze()[:bin_times.size]


class AlternatingLatentGLM(JointLatentGLM):
    def __init__(
            self,
            recording_time: Any,
            M_samples: int,
            history_window: float,
            glm_basis: Callable,
            latent_basis: Callable,
            fourier_basis: Callable,
            regularizer: str = "UnRegularized",
            regularizer_strength: Optional[float] = None,
            random_key: ArrayLike = jax.random.PRNGKey(0),
            inverse_link_function: Optional[Callable] = jnp.exp,
            scan_size: Optional[int] = 1,
            solver_kwargs: dict = None,
    ):

        super().__init__(
            recording_time=recording_time,
            M_samples=M_samples,
            history_window=history_window,
            glm_basis=glm_basis,
            latent_basis=latent_basis,
            fourier_basis=fourier_basis,
            regularizer=regularizer,
            regularizer_strength=regularizer_strength,
            random_key=random_key,
            inverse_link_function=inverse_link_function,
            scan_size=scan_size,
            solver_kwargs=solver_kwargs,
        )

        self.loss_m = []
        self.loss_z = []

        self.solver_m = None
        self.solver_z = None

    def compute_loss_alternating(self, params_with_key, X, y, params_fixed_with_key, model=True):
        params, params_fixed = params_with_key[:-1], params_fixed_with_key[:-1]
        key = params_with_key[-1].astype(jnp.uint32)

        new_key, _ = jax.random.split(key)

        if model:
            neg_ll = self.nll(X, y, params+params_fixed, new_key)
        else:
            neg_ll = self.nll(X, y, params_fixed+params, new_key)

        return neg_ll

    def init_solver(self, X, y, init_params, reg_kwargs:Optional[dict] = None):
        #split params
        init_params_m = init_params[:-1]
        init_params_z = (init_params[-1],)

        self._initialize_data_params(X, y)
        X, y = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window, y)

        if reg_kwargs is None:
            reg_kwargs = {}
        regularizer = instantiate_regularizer(name=self.regularizer, **reg_kwargs)

        if self.regularizer in ["Lasso", "GroupLasso"]:
            self.solver_m = OptimistixOptaxStochasticProximalAdamRoP(
                lambda p, X, y, pf: self.compute_loss_alternating(p, X, y, pf, model=True),
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        else:
            self.solver_m = OptimistixOptaxStochasticAdamRoP(
                lambda p, X, y, pf: self.compute_loss_alternating(p, X, y, pf, model=True),
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        # always UnReg
        self.solver_z = OptimistixOptaxStochasticAdamRoP(
            lambda p, X, y, pf: self.compute_loss_alternating(p, X, y, pf, model=False),
            regularizer=instantiate_regularizer("UnRegularized"),
            regularizer_strength=None,
            **self.solver_kwargs,
        )

        params_m = self._params_add_key(init_params_m)
        params_z = self._params_add_key(init_params_z)

        opt_state_m = self.solver_m.init_state(params_m, X, y, params_z)
        opt_state_z = self.solver_z.init_state(params_z, X, y, params_m)

        return opt_state_m, opt_state_z

    def update(self, params, state, X, y):
        #split params
        params_m_with_key = self._params_add_key(params[:-1])
        params_z_with_key = self._params_add_key((params[-1],))

        self._initialize_data_params(X, y)
        X, y = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window, y)

        new_params_m, new_opt_state_m = self.solver_m.update(params_m_with_key, state[0], X, y, params_z_with_key)
        new_params_z, new_opt_state_z = self.solver_z.update(params_z_with_key, state[1], X, y, new_params_m)

        self._set_final_params(new_params_m[:-1] + new_params_z[:-1])
        self.solver_state_ = (new_opt_state_m, new_opt_state_z)

        return (new_params_m[:-1] + new_params_z[:-1], (new_opt_state_m, new_opt_state_z))

    # can't use solver.run() but this handles full maxiter steps internally
    def init_and_run_solver(self, X, y, init_params, reg_kwargs:Optional[dict] = None):
        #split params
        init_params_m = init_params[:-1]
        init_params_z = (init_params[-1],)

        if "maxiter" not in self.solver_kwargs:
            raise ValueError(
                "maxiter must be specified in solver_kwargs for alternating optimization"
            )
        n_steps = self.solver_kwargs["maxiter"]

        self._initialize_data_params(X, y)
        X, y = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window, y)

        if reg_kwargs is None:
            reg_kwargs = {}
        regularizer = instantiate_regularizer(name=self.regularizer, **reg_kwargs)

        if self.regularizer in ["Lasso", "GroupLasso"]:
            self.solver_m = OptimistixOptaxStochasticProximalAdamRoP(
                lambda p, X, y, pf: self.compute_loss_alternating(p, X, y, pf, model=True),
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        else:
            self.solver_m = OptimistixOptaxStochasticAdamRoP(
                lambda p, X, y, pf: self.compute_loss_alternating(p, X, y, pf, model=True),
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        # always UnReg
        self.solver_z = OptimistixOptaxStochasticAdamRoP(
            lambda p, X, y, pf: self.compute_loss_alternating(p, X, y, pf, model=False),
            regularizer=instantiate_regularizer("UnRegularized"),
            regularizer_strength=None,
            **self.solver_kwargs,
        )

        params_m = self._params_add_key(init_params_m)
        params_z = self._params_add_key(init_params_z)

        opt_state_m = self.solver_m.init_state(params_m, X, y, params_z)
        opt_state_z = self.solver_z.init_state(params_z, X, y, params_m)

        self.loss_m = np.zeros(n_steps)
        self.loss_z = np.zeros(n_steps)
        for step in range(n_steps):
            params_m, opt_state_m = self.solver_m.update(params_m, opt_state_m, X, y, params_z)
            params_z, opt_state_z = self.solver_z.update(params_z, opt_state_z, X, y, params_m)

            self.loss_m[step] = opt_state_m.f
            self.loss_z[step] = opt_state_z.f

        # concatenate params before unpacking
        self._set_final_params(params_m[:-1] + params_z[:-1])
        # tuple with both solvers' states
        self.solver_state_ = (opt_state_m, opt_state_z)

        return self


class ELBOLatentGLM(JointLatentGLM):
    def __init__(
            self,
            recording_time: Any,
            M_samples: int,
            history_window: float,
            glm_basis: Callable,
            latent_basis: Callable,
            fourier_basis: Callable,
            prior_params: Tuple[ArrayLike, ArrayLike],
            regularizer: str = "UnRegularized",
            regularizer_strength: Optional[float] = None,
            random_key: ArrayLike = jax.random.PRNGKey(0),
            inverse_link_function: Optional[Callable] = jnp.exp,
            scan_size: Optional[int] = 1,
            solver_kwargs: dict = None,
    ):

        super().__init__(
            recording_time=recording_time,
            M_samples=M_samples,
            history_window=history_window,
            glm_basis=glm_basis,
            latent_basis=latent_basis,
            fourier_basis=fourier_basis,
            regularizer=regularizer,
            regularizer_strength=regularizer_strength,
            random_key=random_key,
            inverse_link_function=inverse_link_function,
            scan_size=scan_size,
            solver_kwargs=solver_kwargs,
        )

        self.prior_params = prior_params

    def _set_final_params(self, params: Any):
        """Unpack and store params pytree to coef_ and intercept_."""
        self.coef_ = params[0]
        self.intercept_ = params[1]
        self.loadings_ = params[2]
        self.post_mean_ = params[3]
        self.post_var_log_ = params[4]

    def compute_MC_est(self, X, y, M, params):
        w, b, C, z, log_sigma = params
        w = w.reshape(w.shape[1], -1, w.shape[1])

        def compute_var_correction(t):
            eta_t = self.basis_fn_eta(t)

            latent_var = eta_t ** 2 @ jnp.exp(log_sigma).T  # [T, P] @ [P, L] = [T, L]
            var_correction = latent_var @ (C ** 2).T  # [T, L] @ [L, N] = [T, N]

            return 0.5 * var_correction

        def scan_fn(lam_s, i):
            spk_in_window = utils.slice_array(
                X, i[-1].astype(int), self.max_window
            )
            dts = spk_in_window[0] - i[0]
            lam_tilde_glm = self.lambda_tilde_glm(dts, w[spk_in_window[1].astype(int)], b)

            lam_tilde_lat = self.lambda_tilde_latent(jnp.atleast_1d(i[0]), C, z)
            var_corr_term = compute_var_correction(jnp.atleast_1d(i[0]))

            lam_s += self.inverse_link_function(lam_tilde_glm + lam_tilde_lat + var_corr_term).sum(0)

            return lam_s, None

        n_target = C.shape[0]

        scan_vmap = jax.vmap(lambda idxs: jax.lax.scan(scan_fn, jnp.zeros(n_target), idxs), in_axes=0)

        shifted_spikes_array, padding = utils.reshape_for_vmap(y, self.scan_size)
        out, _ = scan_vmap(shifted_spikes_array)
        sub, _ = scan_vmap(padding[None, :])

        return (self.T / M) * (jnp.sum(out) - jnp.sum(sub))

    def compute_KL_divergence(self, mu_z, log_sigma_z):
        kl_elementwise = (
            mu_z ** 2 / self.prior_params[1]
            + jnp.exp(log_sigma_z) / self.prior_params[1]
            - log_sigma_z
            + jnp.log(self.prior_params[1])
            - 1
        )

        return 0.5 * kl_elementwise.sum()

    def nll(self, X, y, params, random_key):

        log_lam_y = self.compute_summed_ll(X, y, params=params[:4])

        mc_samples = self.draw_mc_sample(X, self.M_samples, random_key)
        mc_estimate = self.compute_MC_est(X, mc_samples, self.M_samples, params=params)

        kl_divergence = self.compute_KL_divergence(params[3], params[4])

        return -(log_lam_y - mc_estimate - kl_divergence)


def plot_ll_mse(
        train_losses: list,  # list of final train loss per model (or list of arrays, takes last value)
        test_losses: list,  # list of final test loss per model (or list of arrays, takes last value)
        lat_raw: list,  # list of (T, L) per model
        lat_true,  # (T, L)
        pred_rates: list,  # list of (T, N) per model
        true_rates,  # (T, N)
        model_names: list,
        n_neurons: int,
):
    """
    Three bar plots showing model performance:
      1. Final train and test loss (grouped bars per model)
      2. Latents MSE
      3. Rates MSE

    Layout: 1 row, 3 columns
    """
    M = len(model_names)
    if not (1 <= M <= 3):
        raise ValueError(f"Expected 1–3 models, got {M}")
    if not (len(train_losses) == len(test_losses) == len(lat_raw) == len(pred_rates) == M):
        raise ValueError("All input lists must have same length as model_names")

    lat_true = np.asarray(lat_true)
    true_rates = np.asarray(true_rates)
    T = lat_true.shape[0]
    L = lat_true.shape[1]

    # Extract final losses (if arrays provided, take last value)
    final_train = []
    final_test = []
    for i in range(M):
        train = train_losses[i]
        test = test_losses[i]
        if isinstance(train, (list, np.ndarray)):
            train = np.asarray(train).flatten()[-1]
        if isinstance(test, (list, np.ndarray)):
            test = np.asarray(test).flatten()[-1]
        final_train.append(float(train))
        final_test.append(float(test))

    # Validate shapes
    if true_rates.shape != (T, n_neurons):
        raise ValueError(f"true_rates has shape {true_rates.shape}, expected ({T},{n_neurons})")
    for i in range(M):
        lp = np.asarray(lat_raw[i])
        pr = np.asarray(pred_rates[i])
        if lp.shape != (T, L):
            raise ValueError(f"lat_raw[{i}] has shape {lp.shape}, expected ({T},{L})")
        if pr.shape != (T, n_neurons):
            raise ValueError(f"pred_rates[{i}] has shape {pr.shape}, expected ({T},{n_neurons})")

    # ---- figure grid: 1 row, 3 columns
    fig = plt.figure(figsize=(12, 4), constrained_layout=True)
    gs = fig.add_gridspec(nrows=1, ncols=3)
    ax_loss = fig.add_subplot(gs[0, 0])
    ax_lat_mse = fig.add_subplot(gs[0, 1])
    ax_rate_mse = fig.add_subplot(gs[0, 2])

    colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    if len(colors) == 0:
        colors = [f"C{i}" for i in range(10)]

    # ---- (1) Final train and test loss - grouped bars
    x_pos = np.arange(M)
    width = 0.35

    ax_loss.bar(x_pos - width / 2, final_train, width, label='train', alpha=0.8, color=colors[0])
    ax_loss.bar(x_pos + width / 2, final_test, width, label='test', alpha=0.8, color=colors[1])
    ax_loss.set_xticks(x_pos)
    ax_loss.set_xticklabels(model_names, rotation=45, ha='right')
    ax_loss.set_title("final loss")
    ax_loss.set_ylabel("loss")
    ax_loss.legend(frameon=False)

    # ---- (2) Latents MSE
    lat_mses = []
    for i in range(M):
        mse = np.mean((lat_raw[i] - lat_true) ** 2)
        lat_mses.append(mse)

    ax_lat_mse.bar(x_pos, lat_mses, alpha=0.7, color=colors[2:2 + M])
    ax_lat_mse.set_xticks(x_pos)
    ax_lat_mse.set_xticklabels(model_names, rotation=45, ha='right')
    ax_lat_mse.set_title("latents MSE")
    ax_lat_mse.set_ylabel("MSE")

    # ---- (3) Rates MSE
    rate_mses = []
    for i in range(M):
        mse = np.mean((pred_rates[i] - true_rates) ** 2)
        rate_mses.append(mse)

    ax_rate_mse.bar(x_pos, rate_mses, alpha=0.7, color=colors[2:2 + M])
    ax_rate_mse.set_xticks(x_pos)
    ax_rate_mse.set_xticklabels(model_names, rotation=45, ha='right')
    ax_rate_mse.set_title("rates MSE")
    ax_rate_mse.set_ylabel("MSE")

    return fig

def plot_loss_lat_mse(
        losses: list,
        lat_raw: list,  # list of (T, L) per model
        lat_true,  # (T, L)
        pred_rates: list,  # list of (T, N) per model
        true_rates,  # (T, N)
        model_names: list,
        n_neurons: int,
        time,  # (T,)
        *,
        alpha_pred: float = 0.8,
        alpha_true: float = 0.7,
        # alternating-loss handling (loss panel only)
        alt_keyword: str = "alternating",
        alt_loss_labels: tuple[str, str] = ("model", "latent"),
):
    """
    Layout (M models, M in {1,2,3}):
      Row 0: [ Losses | Latents ]
      Row 1: [ Rates MSE | Latents MSE ]

    Bottom row shows bar plots of MSE between true and predicted values.
    """
    time = np.asarray(time)
    T = time.shape[0]
    M = len(model_names)
    if not (1 <= M <= 3):
        raise ValueError(f"Expected 1–3 models, got {M}")
    if not (len(losses) == len(lat_raw) == len(pred_rates) == M):
        raise ValueError("losses, lat_raw, pred_rates, model_names must have same length")
    lat_true = np.asarray(lat_true)
    true_rates = np.asarray(true_rates)
    if lat_true.shape[0] != T:
        raise ValueError(f"lat_true has T={lat_true.shape[0]} but time has T={T}")
    if true_rates.shape != (T, n_neurons):
        raise ValueError(f"true_rates has shape {true_rates.shape}, expected ({T},{n_neurons})")
    L = lat_true.shape[1]
    for i in range(M):
        lp = np.asarray(lat_raw[i])
        pr = np.asarray(pred_rates[i])
        if lp.shape != (T, L):
            raise ValueError(f"lat_raw[{i}] has shape {lp.shape}, expected ({T},{L})")
        if pr.shape != (T, n_neurons):
            raise ValueError(f"pred_rates[{i}] has shape {pr.shape}, expected ({T},{n_neurons})")

    # ---- figure grid: 2x2 layout
    fig = plt.figure(figsize=(8.5, 7.5), constrained_layout=True)
    gs = fig.add_gridspec(nrows=2, ncols=2)
    ax_loss = fig.add_subplot(gs[0, 0])
    ax_lat = fig.add_subplot(gs[0, 1])
    ax_rate_mse = fig.add_subplot(gs[1, 0])
    ax_lat_mse = fig.add_subplot(gs[1, 1])

    # ---- (1) losses
    for i, name in enumerate(model_names):
        li = losses[i]
        if isinstance(li, (tuple, list)) and len(li) == 2:
            # explicitly provided two losses (recommended)
            l_model = li[0]
            l_lat = li[1]
            ax_loss.plot(l_model, label=f"{name} ({alt_loss_labels[0]})", linestyle='-')
            ax_loss.plot(l_lat, label=f"{name} ({alt_loss_labels[1]})", linestyle="--")
        else:
            l = np.asarray(li)
            if (alt_keyword.lower() in name.lower()):
                # alternating model but only one curve given: just plot it normally
                ax_loss.plot(l, label=name, linestyle='-')
            else:
                ax_loss.plot(l, label=name, linestyle='-')

    ax_loss.set_title("training loss")
    ax_loss.set_xlabel("step")
    ax_loss.set_ylabel("loss")
    ax_loss.legend(frameon=False, ncol=1)

    # ---- (2) latents
    colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    if len(colors) == 0:
        colors = [f"C{i}" for i in range(10)]
    linestyles = ["--", ":", "-."]
    for l in range(L):
        ax_lat.plot(time, lat_true[:, l], color=colors[l % len(colors)], lw=2.0, alpha=alpha_true)
    for i, name in enumerate(model_names):
        for l in range(L):
            ax_lat.plot(time, lat_raw[i][:, l], color=colors[l % len(colors)],
                        lw=1.5, linestyle=linestyles[i], alpha=alpha_pred)
    ax_lat.set_title("latents")
    ax_lat.set_xlabel("time")
    ax_lat.set_ylabel("latent")
    latent_handles = [Line2D([0], [0], color=colors[l % len(colors)], lw=2.0, label=f"z{l}")
                      for l in range(L)]
    model_handles = [Line2D([0], [0], color="k", lw=1.8, linestyle=linestyles[i], label=model_names[i])
                     for i in range(M)]
    ax_lat.legend(handles=latent_handles + model_handles, frameon=False, ncol=min(3, L + M))

    # ---- (3) rates MSE bar plot
    rate_mses = []
    for i in range(M):
        mse = np.mean((pred_rates[i] - true_rates) ** 2)
        rate_mses.append(mse)

    x_pos = np.arange(M)
    ax_rate_mse.bar(x_pos, rate_mses, alpha=0.7, color=colors[:M])
    ax_rate_mse.set_xticks(x_pos)
    ax_rate_mse.set_xticklabels(model_names, rotation=45, ha='right')
    ax_rate_mse.set_title("rates MSE")
    ax_rate_mse.set_ylabel("MSE")

    # ---- (4) latents MSE bar plot
    lat_mses = []
    for i in range(M):
        mse = np.mean((lat_raw[i] - lat_true) ** 2)
        lat_mses.append(mse)

    ax_lat_mse.bar(x_pos, lat_mses, alpha=0.7, color=colors[:M])
    ax_lat_mse.set_xticks(x_pos)
    ax_lat_mse.set_xticklabels(model_names, rotation=45, ha='right')
    ax_lat_mse.set_title("latents MSE")
    ax_lat_mse.set_ylabel("MSE")

    return fig

def plot_loss_lat_rate(
    losses: list,
    lat_raw: list,          # list of (T, L) per model
    lat_true,               # (T, L)
    pred_rates: list,       # list of (T, N) per model
    true_rates,             # (T, N)
    model_names: list,
    n_neurons: int,
    time,                   # (T,)
    *,
    rate_stack: bool = True,    # True: stacked line plots per neuron; False: overlay all rates in one axis
    stack_gap: float | None = None,  # vertical gap; default auto from data scale
    alpha_pred: float = 0.8,
    alpha_true: float = 0.7,
    # alternating-loss handling (loss panel only)
    alt_keyword: str = "alternating",
    alt_loss_labels: tuple[str, str] = ("model", "latent"),
):
    """
    Layout (M models, M in {1,2,3}):
      Row 0: [ Losses | Latents ]
      Row 1: [ Rates ]  (spans both columns)
    Rates:
      - Same color per neuron.
      - True rates are solid; model predictions use different linestyles.
      - If rate_stack=True: each neuron's traces are vertically offset (stacked) to avoid overlap.
      - If rate_stack=False: everything is overlaid (can get cluttered unless N is very small).
    """
    time = np.asarray(time)
    T = time.shape[0]
    M = len(model_names)
    if not (1 <= M <= 3):
        raise ValueError(f"Expected 1–3 models, got {M}")
    if not (len(losses) == len(lat_raw) == len(pred_rates) == M):
        raise ValueError("losses, lat_raw, pred_rates, model_names must have same length")
    lat_true = np.asarray(lat_true)
    true_rates = np.asarray(true_rates)
    if lat_true.shape[0] != T:
        raise ValueError(f"lat_true has T={lat_true.shape[0]} but time has T={T}")
    if true_rates.shape != (T, n_neurons):
        raise ValueError(f"true_rates has shape {true_rates.shape}, expected ({T},{n_neurons})")
    L = lat_true.shape[1]
    for i in range(M):
        lp = np.asarray(lat_raw[i])
        pr = np.asarray(pred_rates[i])
        if lp.shape != (T, L):
            raise ValueError(f"lat_raw[{i}] has shape {lp.shape}, expected ({T},{L})")
        if pr.shape != (T, n_neurons):
            raise ValueError(f"pred_rates[{i}] has shape {pr.shape}, expected ({T},{n_neurons})")
    # ---- figure grid
    fig = plt.figure(figsize=(8.5, 7.5), constrained_layout=True)
    gs = fig.add_gridspec(nrows=2, ncols=2, height_ratios=[1.0, 1.6])
    ax_loss = fig.add_subplot(gs[0, 0])
    ax_lat  = fig.add_subplot(gs[0, 1])
    ax_rate = fig.add_subplot(gs[1, :])
    # ---- (1) losses
    for i, name in enumerate(model_names):
        li = losses[i]
        if isinstance(li, (tuple, list)) and len(li) == 2:
            # explicitly provided two losses (recommended)
            l_model = li[0]
            l_lat = li[1]
            ax_loss.plot(l_model, label=f"{name} ({alt_loss_labels[0]})", linestyle='-')
            ax_loss.plot(l_lat, label=f"{name} ({alt_loss_labels[1]})", linestyle="--")
        else:
            l = np.asarray(li)
            if (alt_keyword.lower() in name.lower()):
                # alternating model but only one curve given: just plot it normally
                ax_loss.plot(l, label=name, linestyle='-')
            else:
                ax_loss.plot(l, label=name, linestyle='-')

    ax_loss.set_title("training loss")
    ax_loss.set_xlabel("step")
    ax_loss.set_ylabel("loss")
    ax_loss.legend(frameon=False, ncol=1)
    # ---- (2) latents
    colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    if len(colors) == 0:
        colors = [f"C{i}" for i in range(10)]
    linestyles = ["--", ":", "-."]
    for l in range(L):
        ax_lat.plot(time, lat_true[:, l], color=colors[l % len(colors)], lw=2.0, alpha=alpha_true)
    for i, name in enumerate(model_names):
        for l in range(L):
            ax_lat.plot(time, lat_raw[i][:, l], color=colors[l % len(colors)],
                        lw=1.5, linestyle=linestyles[i],  alpha=alpha_pred)
    ax_lat.set_title("latents")
    ax_lat.set_xlabel("time")
    ax_lat.set_ylabel("latent")
    latent_handles = [Line2D([0], [0], color=colors[l % len(colors)], lw=2.0, label=f"z{l}")
                      for l in range(L)]
    model_handles = [Line2D([0], [0], color="k", lw=1.8, linestyle=linestyles[i], label=model_names[i])
                     for i in range(M)]
    ax_lat.legend(handles=latent_handles + model_handles, frameon=False, ncol=min(3, L + M))
    # ---- (3) rates: stacked or overlay
    # neuron colors
    ncolors = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    if len(ncolors) == 0:
        ncolors = [f"C{i}" for i in range(10)]
    # choose vertical gap
    if rate_stack:
        if stack_gap is None:
            # robust scale: ~95th percentile of true rates across all neurons
            scale = np.nanpercentile(true_rates, 95)
            stack_gap = 1.2 * (scale if np.isfinite(scale) and scale > 0 else 1.0)
        offsets = np.arange(n_neurons) * stack_gap
    else:
        offsets = np.zeros(n_neurons)
    # plot per neuron: true solid + each model linestyle
    for n in range(n_neurons):
        c = ncolors[n % len(ncolors)]
        y_true = true_rates[:, n] + offsets[n]
        ax_rate.plot(time, y_true, color=c, lw=2.0, alpha=alpha_true)
        for i, name in enumerate(model_names):
            y_pred = pred_rates[i][:, n] + offsets[n]
            ax_rate.plot(time, y_pred, color=c, lw=1.4, linestyle=linestyles[i], alpha=alpha_pred)
    ax_rate.set_title("firing rates")
    ax_rate.set_xlabel("time")
    if rate_stack:
        # label y-ticks at offsets (neuron index)
        ax_rate.set_yticks(offsets)
        ax_rate.set_yticklabels([str(i) for i in range(n_neurons)])
        ax_rate.set_ylabel("# neuron")
    else:
        ax_rate.set_ylabel("firing rate")
    # legend: model linestyles (avoid neuron legend explosion)
    rate_model_handles = [Line2D([0], [0], color="k", lw=2.0, linestyle='-', label="true")]
    rate_model_handles += [
        Line2D([0], [0], color="k", lw=1.8, linestyle=linestyles[i], label=model_names[i])
        for i in range(M)
    ]
    ax_rate.legend(handles=rate_model_handles, frameon=False, ncol=min(4, 1 + M), loc="upper right")
    return fig