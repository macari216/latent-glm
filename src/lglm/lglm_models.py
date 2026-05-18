from typing import Any, Callable, Optional, Tuple, Union, List
from nemos.typing import ArrayLike

import jax
import numpy as np
import jax.numpy as jnp

from functools import partial
from poisson_point_process import utils
from poisson_point_process._regularizer_builder_PP import instantiate_regularizer
from poisson_point_process.regularizer_PP import Regularizer, GroupLasso
from poisson_point_process.solver.optax_optimistix_solvers import OptimistixOptaxStochasticAdamRoP, OptimistixOptaxStochasticProximalAdamRoP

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
            n_basis_funcs: int,
            M_samples: int,
            history_window: float,
            glm_basis: Callable,
            latent_basis: Callable,
            fourier_basis: Callable,
            regularizer: Union[str, Regularizer] = "UnRegularized",
            regularizer_strength: Optional[float] = None,
            regularizer_strength_C: Optional[float] = None,
            random_key: ArrayLike = jax.random.PRNGKey(0),
            inverse_link_function: Optional[Callable] = jnp.exp,
            scan_size: Optional[int] = 1,
            n_latent_windows: int = 1,
            solver_kwargs: dict = None,
    ):
        self.regularizer = regularizer
        self.regularizer_strength = regularizer_strength
        self.regularizer_strength_C = regularizer_strength_C
        self.solver_kwargs = solver_kwargs
        self.solver = None
        self.solver_test = None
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
        self.lat_window_length = None

        self.n_basis_funcs = n_basis_funcs
        self.inverse_link_function = inverse_link_function
        self.recording_time = recording_time
        self.history_window = history_window
        self.n_latent_windows = n_latent_windows
        self.basis_fn_phi = glm_basis
        self.basis_fn_nu = latent_basis
        self.basis_fn_eta=fourier_basis

    def _set_final_params(self, params: Any):
        """Unpack and store params pytree to coef_ and intercept_."""
        self.coef_ = params[0]
        self.intercept_ = params[1]
        self.loadings_ = params[2]
        self.latents_ = params[3]

    def _check_is_fit(self):
        """Ensure the instance has been fitted."""
        if self.coef_ is None:
            raise ValueError(
                "This GLM instance is not fitted yet. Call 'fit' with appropriate arguments."
            )

    def l2_penalty(self, loadings: jnp.ndarray, intercept: jnp.ndarray) -> jnp.ndarray:
        return (
                0.5
                * jnp.sum(self.regularizer_strength_C * jnp.power(loadings, 2))
                / intercept.shape[0]
        )

    def set_lat_window_length(self):
        return self.recording_time.tot_length() / self.n_latent_windows

    def add_latent_chunking(self, time_series):
        window_ids = jnp.floor((time_series[0] - self.recording_time.start) / self.lat_window_length).astype(int)
        window_ids = jnp.clip(window_ids, 0, self.n_latent_windows - 1)

        return jnp.vstack((time_series, window_ids))  # (4, S)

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

    def lambda_tilde_latent_window(self, t, w_id, C, z):
        """
        Evaluate the latent given z weights for the current window
        :param t: evaluation time, float
        :param w_id: latent chunk, int
        :param C: (L,)
        :param z: (L, W, P)
        :return: (N, L)
        """
        t_shifted = t - self.recording_time.start - w_id * self.lat_window_length
        z_window = z[:, w_id]
        nu_t = self.basis_fn_nu(z_window, t_shifted)
        lam_tilde = nu_t @ C.T

        return lam_tilde

    # def lambda_tilde_latent(self, t, C, z):
    #     nu_t = self.basis_fn_nu(z, t)
    #     lam_tilde = nu_t @ C.T
    #
    #     return lam_tilde

    def lambda_tilde_glm(self, dts, w, b):
        # w = jnp.zeros_like(w)
        fx = self.basis_fn_phi(dts)
        lam_tilde = jnp.sum(fx[:, :, None] * w, axis=(0, 1)) + b
        return lam_tilde

    def compute_summed_ll(self, X, y, params):
        w, b, C, z = params
        # assumes all-to-all
        w = w.reshape(-1, self.n_basis_funcs, w.shape[1])
        z = z.reshape(z.shape[0], self.n_latent_windows, -1)

        # body of the scan function
        def scan_fn(lam_s, i):
            spk_in_window = utils.slice_array(
                X, i[-2].astype(int), self.max_window
            )
            dts = spk_in_window[0] - i[0]
            lam_tilde_glm = self.lambda_tilde_glm(
                dts,
                w[spk_in_window[1].astype(int), :, i[1].astype(int), None],
                b[i[1].astype(int)]
            )

            # lam_tilde_lat = self.lambda_tilde_latent(jnp.atleast_1d(i[0]), C[i[1].astype(int)], z)
            lam_tilde_lat = self.lambda_tilde_latent_window(
                jnp.atleast_1d(i[0]),
                i[-1].astype(int),
                C[i[1].astype(int)],
                z
            )
            lam_s += jnp.log(self.inverse_link_function(lam_tilde_glm + lam_tilde_lat)).sum()

            return lam_s, None

        scan_vmap = jax.vmap(lambda idxs: jax.lax.scan(scan_fn, jnp.array(0), idxs), in_axes=0)

        # add window indices
        y = self.add_latent_chunking(y)
        reshaped_spikes_array, padding_val, padding_len = utils.reshape_input_for_scan(y, self.scan_size)
        out, _ = scan_vmap(reshaped_spikes_array)  # shape (n_scans,)

        # compute padding contribution separately to subtract it
        padding_contrib = scan_fn(jnp.array(0.), padding_val)[0] * padding_len

        return jnp.sum(out) - padding_contrib

    def compute_MC_est(self, X, y, M, params):
        w, b, C, z = params
        w = w.reshape(-1, self.n_basis_funcs, w.shape[1])
        z = z.reshape(z.shape[0], self.n_latent_windows, -1)

        def scan_fn(lam_s, i):
            spk_in_window = utils.slice_array(
                X, i[-2].astype(int), self.max_window
            )
            dts = spk_in_window[0] - i[0]
            lam_tilde_glm = self.lambda_tilde_glm(dts, w[spk_in_window[1].astype(int)], b)

            # lam_tilde_lat = self.lambda_tilde_latent(jnp.atleast_1d(i[0]), C, z)
            lam_tilde_lat = self.lambda_tilde_latent_window(
                jnp.atleast_1d(i[0]),
                i[-1].astype(int),
                C,
                z
            )

            lam_s += self.inverse_link_function(lam_tilde_glm + lam_tilde_lat).sum()

            return lam_s, None

        scan_vmap = jax.vmap(lambda idxs: jax.lax.scan(scan_fn, jnp.array(0), idxs), in_axes=0)

        y = self.add_latent_chunking(y)
        reshaped_spikes_array, padding_val, padding_len = utils.reshape_input_for_scan(y, self.scan_size)
        out, _ = scan_vmap(reshaped_spikes_array)  # shape (n_scans,)

        # compute padding contribution separately to subtract it
        padding_contrib = scan_fn(jnp.array(0.), padding_val)[0] * padding_len

        return (self.T / M) * (jnp.sum(out) - padding_contrib)

    def nll(self, X, y, params, random_key):

        log_lam_y =self.compute_summed_ll(X, y, params)

        mc_samples = self.draw_mc_sample(X, self.M_samples, random_key)
        mc_estimate = self.compute_MC_est(X, mc_samples, self.M_samples, params)

        nll = mc_estimate - log_lam_y

        n_spikes = y.shape[1]

        return nll / n_spikes

    def compute_loss(self, params_with_key, X, y):

        params = params_with_key[:-1]
        key = params_with_key[-1].astype(jnp.uint32)

        new_key, _ = jax.random.split(key)

        neg_ll = self.nll(X, y, params, new_key)

        n_spikes = y.shape[1]
        neg_ll = neg_ll / n_spikes

        # ridge penalty on loadings
        if self.regularizer_strength_C is not None:
            l2_C = self.l2_penalty(params[2], params[1])
            neg_ll = neg_ll + l2_C

        return neg_ll

    def compute_loss_test(self, params_with_key, X, y, params_fixed):
        params = params_with_key[:-1]
        key = params_with_key[-1].astype(jnp.uint32)

        new_key, _ = jax.random.split(key)

        neg_ll = self.nll(X, y, params_fixed+params, new_key)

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
        if self.lat_window_length is None:
            self.lat_window_length = self.set_lat_window_length()

    def init_solver(self, X, y, init_params, reg_kwargs:Optional[dict] = None):
        self._initialize_data_params(X, y)
        X, y = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window, y)

        if reg_kwargs is None:
            reg_kwargs = {}

        if isinstance(self.regularizer, str):
            regularizer = instantiate_regularizer(name=self.regularizer, **reg_kwargs)
        elif isinstance(self.regularizer, GroupLasso):
            regularizer = self.regularizer
        else:
            raise TypeError(
                "Regularizer must be either str or Regularizer instance"
            )

        if self.regularizer in ["Lasso", "GroupLasso"] or isinstance(self.regularizer, GroupLasso):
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

        if isinstance(self.regularizer, str):
            regularizer = instantiate_regularizer(name=self.regularizer, **reg_kwargs)
        elif isinstance(self.regularizer, GroupLasso):
            regularizer = self.regularizer
        else:
            raise TypeError(
                "Regularizer must be either str or Regularizer instance"
            )

        if self.regularizer in ["Lasso", "GroupLasso"] or isinstance(self.regularizer, GroupLasso):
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

    def run_test_solver(self, X, y, params_m, init_params_lat, recording_time, reg_kwargs:Optional[dict] = None):
        self._check_is_fit()

        self.recording_time = recording_time
        self.max_window = None
        self.T = None
        self.M_grid = None
        self._initialize_data_params(X, y)

        params_z_test = init_params_lat

        self._initialize_data_params(X, y)
        X, y = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window, y)

        if reg_kwargs is None:
            reg_kwargs = {}

        if isinstance(self.regularizer, str):
            regularizer = instantiate_regularizer(name=self.regularizer, **reg_kwargs)
        elif isinstance(self.regularizer, GroupLasso):
            regularizer = self.regularizer
        else:
            raise TypeError(
                "Regularizer must be either str or Regularizer instance"
            )

        if self.regularizer in ["Lasso", "GroupLasso"] or isinstance(self.regularizer, GroupLasso):
            self.solver_test = OptimistixOptaxStochasticProximalAdamRoP(
                lambda p, X, y, pf: self.compute_loss_test(p, X, y, pf),
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        else:
            self.solver_test = OptimistixOptaxStochasticAdamRoP(
                lambda p, X, y, pf: self.compute_loss_test(p, X, y, pf),
                regularizer=regularizer,
                regularizer_strength=self.regularizer_strength,
                **self.solver_kwargs,
            )

        params_z_test = self._params_add_key(params_z_test)

        self.solver_test.init_state(params_z_test, X, y, params_m)
        params_z_test, opt_state_z = self.solver_test.run(params_z_test, X, y, params_m)


        return params_z_test[:-1], opt_state_z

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
                X, t[-2].astype(int), self.max_window
            )
            dts = spk_in_window[0] - t[0]

            lat_rate = self.lambda_tilde_latent_window(jnp.atleast_1d(t[0]), t[-1].astype(int), C, z)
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
        z = z.reshape(z.shape[0], self.n_latent_windows, -1)
        n_target = w.shape[-1]
        X = utils.adjust_indices_and_spike_times(X, self.history_window, self.max_window)

        bin_times = (jnp.linspace(start + bin_size, end, int(duration / bin_size)) - bin_size / 2).squeeze()
        bin_idx = jnp.searchsorted(X[0], bin_times, "right").squeeze()
        time_series = self.add_latent_chunking(jnp.vstack((bin_times, bin_idx)))
        bin_array, _, _ = utils.reshape_input_for_scan(time_series, scan_size)
        _, out = scan_vmap(bin_array)
        return out.reshape(-1, n_target).squeeze()[:bin_times.size]


class AlternatingLatentGLM(JointLatentGLM):
    def __init__(
            self,
            recording_time: Any,
            n_basis_funcs: int,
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
            n_basis_funcs=n_basis_funcs,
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
        if isinstance(self.regularizer, str):
            regularizer = instantiate_regularizer(name=self.regularizer, **reg_kwargs)
        elif isinstance(self.regularizer, GroupLasso):
            regularizer = self.regularizer
        else:
            raise TypeError(
                "Regularizer must be either str or Regularizer instance"
            )

        if self.regularizer in ["Lasso", "GroupLasso"] or isinstance(self.regularizer, GroupLasso):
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
        if isinstance(self.regularizer, str):
            regularizer = instantiate_regularizer(name=self.regularizer, **reg_kwargs)
        elif isinstance(self.regularizer, GroupLasso):
            regularizer = self.regularizer
        else:
            raise TypeError(
                "Regularizer must be either str or Regularizer instance"
            )

        if self.regularizer in ["Lasso", "GroupLasso"] or isinstance(self.regularizer, GroupLasso):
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
            n_basis_funcs: int,
            M_samples: int,
            history_window: float,
            glm_basis: Callable,
            latent_basis: Callable,
            fourier_basis: Callable,
            prior_params: Tuple[ArrayLike, ArrayLike],
            regularizer: str = "UnRegularized",
            regularizer_strength: Optional[float] = None,
            regularizer_strength_C: Optional[float] = None,
            random_key: ArrayLike = jax.random.PRNGKey(0),
            scan_size: Optional[int] = 1,
            n_latent_windows: int = 1,
            solver_kwargs: dict = None,
    ):

        super().__init__(
            recording_time=recording_time,
            n_basis_funcs=n_basis_funcs,
            M_samples=M_samples,
            history_window=history_window,
            glm_basis=glm_basis,
            latent_basis=latent_basis,
            fourier_basis=fourier_basis,
            regularizer=regularizer,
            regularizer_strength=regularizer_strength,
            regularizer_strength_C=regularizer_strength_C,
            random_key=random_key,
            inverse_link_function=jnp.exp,
            scan_size=scan_size,
            n_latent_windows=n_latent_windows,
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
        w = w.reshape(-1, self.n_basis_funcs, w.shape[1])
        z = z.reshape(z.shape[0], self.n_latent_windows, -1)
        log_sigma = log_sigma.reshape( log_sigma.shape[0], self.n_latent_windows, -1)

        def compute_var_correction(t, w_id):
            t_shifted = t - self.recording_time.start - w_id * self.lat_window_length
            log_sigma_window = log_sigma[:, w_id]
            eta_t = self.basis_fn_eta(t_shifted)

            latent_var = eta_t ** 2 @ jnp.exp(log_sigma_window).T  # [T, P] @ [P, L] = [T, L]
            var_correction = latent_var @ (C ** 2).T  # [T, L] @ [L, N] = [T, N]

            return 0.5 * var_correction

        def scan_fn(lam_s, i):
            spk_in_window = utils.slice_array(
                X, i[-2].astype(int), self.max_window
            )
            dts = spk_in_window[0] - i[0]
            lam_tilde_glm = self.lambda_tilde_glm(dts, w[spk_in_window[1].astype(int)], b)

            # lam_tilde_lat = self.lambda_tilde_latent(jnp.atleast_1d(i[0]), C, z)
            lam_tilde_lat = self.lambda_tilde_latent_window(
                jnp.atleast_1d(i[0]),
                i[-1].astype(int),
                C,
                z
            )
            var_corr_term = compute_var_correction(jnp.atleast_1d(i[0]), i[-1].astype(int))

            lam_s += self.inverse_link_function(lam_tilde_glm + lam_tilde_lat + var_corr_term).sum()

            return lam_s, None

        scan_vmap = jax.vmap(lambda idxs: jax.lax.scan(scan_fn, jnp.array(0), idxs), in_axes=0)

        y = self.add_latent_chunking(y)
        reshaped_spikes_array, padding_val, padding_len = utils.reshape_input_for_scan(y, self.scan_size)
        out, _ = scan_vmap(reshaped_spikes_array)  # shape (n_scans,)

        # compute padding contribution separately to subtract it
        padding_contrib = scan_fn(jnp.array(0.), padding_val)[0] * padding_len

        return (self.T / M) * (jnp.sum(out) - padding_contrib)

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

        nll = -(log_lam_y - mc_estimate - kl_divergence)
        n_spikes = y.shape[1]

        return nll / n_spikes

    def log_likelihood(self, X, y, params, random_key):

        log_lam_y = self.compute_summed_ll(X, y, params=params[:4])

        mc_samples = self.draw_mc_sample(X, self.M_samples, random_key)
        mc_estimate = self.compute_MC_est(X, mc_samples, self.M_samples, params=params)

        ll = log_lam_y - mc_estimate
        n_spikes = y.shape[1]

        return ll / n_spikes