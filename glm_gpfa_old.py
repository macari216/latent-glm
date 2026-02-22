import jax
import numpy as np
import jax.numpy as jnp
import jaxopt
import optax

import pynapple as nap

from time import perf_counter

import matplotlib
# matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
# plt.ion()

from matplotlib import colormaps

from functools import partial
# from nemos.basis import FourierEval

from poisson_point_process.basis import GenLaguerreEval
from poisson_point_process import utils, simulate

# 1: joint
# 2: alternating
# 3: VI

MODE = 1
STEPSIZE = 0.05
N_STEPS = 300
ATOL = 1e-5

### sin/cos basis
@partial(jax.jit, static_argnums=(1, 2))
def eta_eval(t, T, P, P_vals):
    omega_0 = 2 * jnp.pi / T

    omega_t = t[:, None] * (P_vals * omega_0)

    cos_basis = jnp.cos(omega_t)
    sin_basis = jnp.sin(omega_t)

    basis = jnp.stack([cos_basis, sin_basis], axis=-1).reshape(t.shape[0], P)

    # normalized = jnp.sqrt(2.0 / T) * basis

    return basis #normalized

def FourierEval(T, P, P_vals=None):
    # if not provided, use uniform spacing
    if P_vals is None:
        num_freqs = P // 2
        P_vals = jnp.arange(1, num_freqs + 1)
    eval_func = lambda t: eta_eval(t, T, P, P_vals)
    return eval_func

### model
def build_sampling_grid(recording_time, M):
    dt = recording_time.tot_length() / M
    starts, ends = recording_time.start, recording_time.end
    M_sub = jnp.floor((ends - starts) / dt).astype(int)
    M_sub = M_sub.at[-1].set(M - jnp.sum(M_sub[:-1]))
    return jnp.concatenate([jnp.linspace(s + dt, e, m) - dt / 2 for s, e, m in zip(starts, ends, M_sub)])

def draw_mc_sample(X, M, M_grid, recording_time, random_key):
    """draw sample for a Monte-Carlo estimate of /int_0^T(lambda(t))dt"""
    dt = recording_time.tot_length()/M
    epsilon_m = jax.random.uniform(random_key, shape=(M,), minval=0.0, maxval=dt)
    tau_m = M_grid + epsilon_m
    tau_m_idx = jnp.searchsorted(X[0], tau_m)
    mc_spikes = jnp.vstack((tau_m, tau_m_idx))

    return mc_spikes

def lambda_tilde_latent(t, C, z, basis_fn_nu):
    nu_t = basis_fn_nu(z, t)
    lam_tilde = nu_t @ C.T

    return lam_tilde

def lambda_tilde_glm(dts, w, b):
    w = jnp.zeros_like(w)
    fx = basis_fn_phi(dts)
    lam_tilde = jnp.sum(fx[:, :, None] * w, axis=(0, 1)) + b
    return lam_tilde

def compute_summed_ll(X, y, params):

    C, w, b, z = params
    # assumes all-to-all
    w = w.reshape(w.shape[1], -1, w.shape[1])

    # body of the scan function
    def scan_fn(lam_s, i):
        spk_in_window = utils.slice_array(
                X, i[-1].astype(int), max_window
            )
        dts = spk_in_window[0] - i[0]
        lam_tilde_glm =lambda_tilde_glm(dts, w[spk_in_window[1].astype(int), :, i[1].astype(int), None],
                                          b[i[1].astype(int)])

        lam_tilde_lat = lambda_tilde_latent(jnp.atleast_1d(i[0]), C[i[1].astype(int)], z, basis_fn_nu)
        lam_s += jnp.log(inverse_link_function(lam_tilde_glm + lam_tilde_lat)).sum()

        return lam_s, None

    scan_vmap = jax.vmap(lambda idxs: jax.lax.scan(scan_fn, jnp.array(0), idxs), in_axes=0)

    shifted_spikes_array, padding = utils.reshape_for_vmap(y, n_batches_scan)
    out, _ = scan_vmap(shifted_spikes_array)
    sub, _ = scan_vmap(padding[None, :])

    return jnp.sum(out) - jnp.sum(sub)


def compute_MC_est(X, y, M, params, var_corr=False):

    if var_corr:
        C, w, b, z, sigma = params

    else:
        C, w, b, z = params
    w = w.reshape(-1, J, w.shape[1])

    def compute_var_correction(t):
        eta_t = basis_fn_eta(t)

        latent_var = eta_t ** 2 @ jnp.exp(sigma).T  # [T, P] @ [P, L] = [T, L]
        var_correction = latent_var @ (C ** 2).T  # [T, L] @ [L, N] = [T, N]

        return 0.5 * var_correction

    def scan_fn(lam_s, i):
        spk_in_window = utils.slice_array(
            X, i[-1].astype(int), max_window
        )
        dts = spk_in_window[0] - i[0]
        lam_tilde_glm = lambda_tilde_glm(dts, w[spk_in_window[1].astype(int)], b)

        lam_tilde_lat = lambda_tilde_latent(jnp.atleast_1d(i[0]), C, z, basis_fn_nu)
        var_corr_term = var_corr_fn(jnp.atleast_1d(i[0]))

        lam_s += inverse_link_function(lam_tilde_glm + lam_tilde_lat + var_corr_term).sum(0)

        return lam_s, None

    # return variance correction term = 0 when off
    var_corr_fn = compute_var_correction if var_corr else (lambda t: 0.0)

    n_target = C.shape[0]

    scan_vmap = jax.vmap(lambda idxs: jax.lax.scan(scan_fn, jnp.zeros(n_target), idxs), in_axes=0)

    shifted_spikes_array, padding = utils.reshape_for_vmap(y, n_batches_scan)
    out, _ = scan_vmap(shifted_spikes_array)
    sub, _ = scan_vmap(padding[None, :])

    return (T / M) * (jnp.sum(out) - jnp.sum(sub))
    # return out - sub

### 1.
def loss_joint_simple(X, y, params, random_key):
    """
    C: (N,L)
    z: (L,P)
    """
    # C, z = params

    # jax.debug.print("C: {}", C)

    log_lam_y = compute_summed_ll(X, y, params)

    mc_samples = draw_mc_sample(X, M, M_grid, recording_time, random_key)
    mc_estimate = compute_MC_est(X, mc_samples, M, params)

    # bf at spike times    # lambda_tilde_y = compute_lambda_tilde(y[0], C[y[1].astype(int)], z)
    #     #
    #     # log_lam_y = jnp.log(inverse_link_function(lambda_tilde_y + b_true)).sum()
    #     #
    #     # mc_samples = draw_mc_sample(X, M, M_grid, recording_time, random_key)
    #     # lambda_tilde_mc = compute_lambda_tilde(mc_samples[0], C[mc_samples[1].astype(int)], z)
    #     #
    #     # mc_estimate = inverse_link_function(lambda_tilde_mc+ b_true).sum()


    loss = mc_estimate - log_lam_y

    return loss


def predict_and_compute_loss_joint(params, X, y, aux):
    """Loss function for a given model to be optimized over."""

    new_key, subkey = jax.random.split(aux[0])

    neg_ll = loss_joint_simple(X, y, params, subkey)

    return neg_ll, (new_key,)


### 2.
def predict_and_compute_loss_model(params_m, X, y, params_z, aux):
    """Loss function for a given model to be optimized over."""

    random_key = aux[0]

    neg_ll = loss_joint_simple(X, y, params_m+params_z, random_key)

    return neg_ll, (random_key,)

def predict_and_compute_loss_latent(params_z, X, y, params_m, aux):
    """Loss function for a given model to be optimized over."""

    random_key = aux[0]

    neg_ll = loss_joint_simple(X, y, params_m+params_z, random_key)

    new_key, subkey = jax.random.split(aux[0])

    return neg_ll, (new_key,)


### 3.
# def compute_var_correction(t, M, C, log_sigma_z):
#     eta_t = basis_fn_eta(t)
#
#     latent_var = eta_t ** 2 @ jnp.exp(log_sigma_z).T  # [T, P] @ [P, L] = [T, L]
#     var_correction = latent_var @ (C ** 2).T  # [T, L] @ [L, N] = [T, N]
#
#     # var_correction = inverse_link_function(0.5 * var_correction)
#
#     return 0.5 * var_correction

def compute_KL_divergence(mu_z, log_sigma_z):
    kl_elementwise = (
        mu_z ** 2 / prior_params[1]
        + jnp.exp(log_sigma_z) / prior_params[1]
        - log_sigma_z
        + jnp.log(prior_params[1])
        - 1
    )

    return 0.5 * kl_elementwise.sum()

def loss_elbo(X, y, params, random_key):
    C, w, b, mu_z, sigma_z = params

    log_lam_y = compute_summed_ll(X, y, (C, w, b, mu_z))

    mc_samples = draw_mc_sample(X, M, M_grid, recording_time, random_key)
    mc_estimate = compute_MC_est(X, mc_samples, M, (C, w, b, mu_z, sigma_z), True)

    kl_divergence =  compute_KL_divergence(params[-2], params[-1])

    # jax.debug.print("1st: {}, 2nd: {}, kl: {}", log_lam_y, mc_estimate, kl_divergence)

    return -(log_lam_y - mc_estimate - kl_divergence)

def predict_and_compute_loss_elbo(params, X, y, aux):
    new_key, subkey = jax.random.split(aux[0])

    neg_ll = loss_elbo(X, y, params, subkey)

    return neg_ll, (new_key,)

if __name__ == "__main__":

    N = 5
    L = 2
    P_base = 25
    P = P_base * 2
    P_vals = jnp.repeat(jnp.arange(1, P_base + 1), 2)

    T = 5
    recording_time = nap.IntervalSet(0, T)

    M = int(1e5)
    M_grid = build_sampling_grid(recording_time, M)
    n_batches_scan = 1
    inverse_link_function = jnp.exp

    # eta is the sin/cos basis - in: (t,), out: (t, P)
    # nu is z^T eta(t) - in: ((L,P), t), out: (L,t)
    # fourier_basis = FourierEval(P_base+1, bounds=(0,T))
    # p_vals = jnp.repeat(jnp.array(fourier_basis.frequencies[0])[1:], 2)
    lengthscale = 2
    decay = jnp.exp(-P_vals/lengthscale)

    basis_fn_eta = lambda x: FourierEval(T, P)(x) * decay
    # basis_fn_eta = lambda x: fourier_basis.evaluate(x) * decay
    basis_fn_nu = lambda z, t: (basis_fn_eta(t)) @ z.T

    #glm basis
    history_window = 0.006
    J = 5
    basis_fn_phi = GenLaguerreEval(history_window, J)

    # simulate data
    binsize = 0.00005
    n_bins = int(T/binsize)

    # generative params
    np.random.seed(216)
    C_true = jnp.array(np.random.normal(0.5, 1.0, (N, L)))
    mu_z_true = 0.0
    sigma_z_true = 1.0
    z_true = jnp.array(np.random.normal(mu_z_true, sigma_z_true, (L, P)))

    b_true = jnp.array(np.random.normal(1.2, 0.1, N))
    bias_true = jnp.log(b_true)

    time = jnp.linspace(0,T,n_bins)
    lam_posts = inverse_link_function(lambda_tilde_latent(time, C_true, z_true, basis_fn_nu) + b_true) * binsize
    spike_counts = jax.random.poisson(jax.random.PRNGKey(2), lam_posts)
    print(spike_counts.sum(0) / T)

    spike_times, spike_ids = simulate.poisson_times(spike_counts, T, binsize)
    X_spikes = jnp.vstack((spike_times, spike_ids))
    y_spikes = jnp.vstack((X_spikes, jnp.arange(spike_times.size)))

    mean_rates = jnp.unique(y_spikes[1], return_counts=True)[1] / recording_time.tot_length()

    max_window = int(
                    jnp.maximum(
                        utils.compute_max_window_size(jnp.array([-history_window, 0]), y_spikes[0], X_spikes[0]),
                        utils.compute_max_window_size(jnp.array([-history_window, 0]), X_spikes[0], X_spikes[0])
                    )
                )
    X_spikes, y_spikes = utils.adjust_indices_and_spike_times(X_spikes, history_window, max_window, y_spikes)

    fig, ax = plt.subplots(figsize=(12, 6))
    cmap = colormaps["twilight"].resampled(N)
    colors = [cmap(i) for i in range(N)]
    spike_bins, neuron_ids = np.argwhere(spike_counts > 0).T
    time_values = spike_bins / spike_counts.shape[0] * T
    ax.plot(time, (lam_posts*binsize)+np.arange(N)[None, :], alpha=0.5)
    ax.vlines(time_values, neuron_ids - 0.4, neuron_ids + 0.4,
              colors='black', linewidths=0.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Neuron')
    ax.set_xlim(0, T)
    ax.set_ylim(-0.5, spike_counts.shape[1] - 0.5)
    plt.tight_layout()

    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(basis_fn_eta(time))
    plt.subplot(1,2,2)
    plt.plot(basis_fn_nu(z_true, time))
    # plt.show()

    # prior params: mu_prior, sigma_prior (std normal here)
    # prior params are passed to the model at initialization as attributes
    prior_params = (jnp.zeros((L, P)), jnp.ones((L, P)))
    # var params: mu_z, log_sigma_z
    var_params_init = (
        jnp.array(np.random.normal(0, 0.001, (L, P))),  # mu_z
        jnp.ones((L, P)) * -5,                    # log_sigma_z
    )
    # model params: C, w, b
    model_params_init = (
        jnp.array(np.random.normal(0, 0.001, (N,L))),
        jnp.zeros((N*J, N)),
        jnp.log(mean_rates)
    )
    # non-variational z
    latent_params_init = (jnp.array(np.random.normal(0,0.001, (L,P))),)
    # full params tuple: (C, mu_z, log_sigma_z) - for variational inference
    params_init_vi = model_params_init + var_params_init
    # full params tuple: (C, z) - without variational inference
    params_init = model_params_init + latent_params_init
    aux = (jax.random.PRNGKey(0),)

    ### FIT JOINTLY
    if MODE==1:

        t0 = perf_counter()
        optimizer = optax.adam(STEPSIZE)
        params_joint = params_init
        # params_joint = (C_true, b_true, z_true)

        opt_state = optimizer.init(params_joint)

        n_steps = N_STEPS
        error_joint = np.zeros(n_steps)

        for step in range(n_steps):
            (loss_val, aux_lambda), grads = jax.value_and_grad(
                predict_and_compute_loss_joint, has_aux=True
            )(params_joint, X_spikes, y_spikes, aux)

            updates, opt_state = optimizer.update(grads, opt_state, params_joint)
            params_joint = optax.apply_updates(params_joint, updates)

            aux = aux_lambda

            error_joint[step] = loss_val

            if step % 100 == 0:
                print(f"step: {step}, error: {error_joint[step]}")

        print(f"fit joint model, time: {perf_counter() - t0}")

        C_joint, w_joint, b_joint, z_joint = params_joint
        lam_joint = inverse_link_function(lambda_tilde_latent(time, C_joint, z_joint, basis_fn_nu) + b_joint) * binsize

        # print(f"b true: {b_true}, b joint: {b_joint}")
        # print(f"w true: {0}, w joint: {w_joint}")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(error_joint)
        axes[0].set_xlabel('Gradient step')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Joint')
        # axes[0].set_yscale("log")

        # axes[1].plot(time, lam_posts)
        axes[1].plot(time, basis_fn_nu(z_true, time))
        axes[1].set_xlabel('Time')
        # axes[1].set_ylabel('Firing rate')
        axes[1].set_ylabel('Latents')
        axes[1].set_title('True')

        # axes[2].plot(time, lam_joint)
        axes[2].plot(time, basis_fn_nu(z_joint, time))
        axes[2].set_xlabel('Time')
        # axes[2].set_ylabel('Firing rate')
        axes[2].set_ylabel('Latents')
        axes[2].set_title('Joint')

        plt.tight_layout()


    if MODE==2:
        ### FIT ALTERNATING
        optimizer_model = optax.adam(STEPSIZE)
        optimizer_latent = optax.adam(STEPSIZE)

        params_model = model_params_init
        # params_model = (C_true, b_true)
        params_latent = latent_params_init
        # params_latent = (z_true,)

        t0 = perf_counter()
        opt_state_model = optimizer_model.init(params_model)
        opt_state_latent = optimizer_latent.init(params_latent)


        n_steps = N_STEPS
        error_mod = np.zeros(n_steps)
        error_lat = np.zeros(n_steps)

        for step in range(n_steps):

            (loss_val_model, aux_lambda), grads_model = jax.value_and_grad(
                predict_and_compute_loss_model, has_aux=True
            )(params_model, X_spikes, y_spikes, aux)

            (loss_val_latent, _), grads_latent = jax.value_and_grad(
                predict_and_compute_loss_latent, has_aux=True
            )(params_latent, X_spikes, y_spikes, aux)

            updates_model, opt_state_model = optimizer_model.update(grads_model, opt_state_model, params_model)
            params_model = optax.apply_updates(params_model, updates_model)

            updates_latent, opt_state_latent = optimizer_latent.update(grads_latent, opt_state_latent, params_latent)
            params_latent = optax.apply_updates(params_latent, updates_latent)

            aux = aux_lambda

            error_mod[step] = loss_val_model
            error_lat[step] = loss_val_latent

            if step % 100 == 0:
                print(f"step: {step}, errors (m, l): {error_mod[step]},{ error_lat[step]}")

        print(f"fit alternating model, time: {perf_counter() - t0}")

        C_alt, w_alt, b_alt, z_alt = params_model[0], params_model[1], params_model[2], params_latent[0]
        lam_alt = inverse_link_function(lambda_tilde_latent(time, C_alt, z_alt, basis_fn_nu) + b_alt) * binsize

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(error_mod, label='model')
        axes[0].plot(error_lat, label='latent')
        axes[0].set_xlabel('Gradient step')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Alternating')
        axes[0].legend()
        # axes[0].set_yscale("log")

        # axes[1].plot(time, lam_posts)
        axes[1].plot(time, basis_fn_nu(z_true, time))
        axes[1].set_xlabel('Time')
        # axes[1].set_ylabel('Firing rate')
        axes[1].set_ylabel('Latents')
        axes[1].set_title('True')

        # axes[2].plot(time, lam_alt)
        axes[2].plot(time, basis_fn_nu(z_alt, time))
        axes[2].set_xlabel('Time')
        # axes[2].set_ylabel('Firing rate')
        axes[2].set_ylabel('Latents')
        axes[2].set_title('Alternating')

        plt.tight_layout()

    if MODE==3:
        ### FIT VI
        optimizer_elbo = optax.adam(STEPSIZE)

        t0 = perf_counter()
        params_elbo = params_init_vi
        # params_elbo = (C_true, bias_true, jnp.ones((L,P))*mu_z_true, jnp.ones((L,P))*jnp.log(sigma_z_true))

        opt_state_elbo = optimizer_elbo.init(params_elbo)

        n_steps = N_STEPS
        error_elbo = np.zeros(n_steps)

        prev_loss = float('inf')
        for step in range(n_steps):
            (loss_val, aux_lambda), grads = jax.value_and_grad(
                predict_and_compute_loss_elbo, has_aux=True
            )(params_elbo, X_spikes, y_spikes, aux)

            if abs(loss_val - prev_loss) < ATOL:
                print(f"Converged at step {step}, time: {perf_counter() - t0}")
                break

            updates, opt_state = optimizer_elbo.update(grads, opt_state_elbo, params_elbo)
            params_elbo = optax.apply_updates(params_elbo, updates)

            aux = aux_lambda

            error_elbo[step] = loss_val
            prev_loss = loss_val

            if step % 100 == 0:
                print(f"step: {step}, error: {error_elbo[step]}")

        print(f"fit VI model, time: {perf_counter() - t0}")

        C_vi, w_vi, b_vi, mu_z_vi, log_var_z_vi = params_elbo
        lam_vi_mean = inverse_link_function(lambda_tilde_latent(time, C_vi, mu_z_vi, basis_fn_nu) + b_vi) * binsize

        print(log_var_z_vi)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(error_elbo)
        axes[0].set_xlabel('Gradient step')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Variational Inference')
        # axes[0].set_yscale("log")

        # axes[1].plot(time, lam_posts)
        axes[1].plot(time, basis_fn_nu(z_true, time))
        axes[1].set_xlabel('Time')
        # axes[1].set_ylabel('Firing rate')
        axes[1].set_ylabel('Latents')
        axes[1].set_title('True')

        # axes[2].plot(time, lam_vi_mean)
        axes[2].plot(time, basis_fn_nu(mu_z_vi, time))
        axes[2].set_xlabel('Time')
        # axes[2].set_ylabel('Firing rate')
        axes[2].set_ylabel('Latents')
        axes[2].set_title('Variational Inference')

        plt.tight_layout()


    # ### PLOT ERRORS
    # fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    # # Subplot 1: Joint
    # axes[0].plot(error_joint)
    # axes[0].set_xlabel('Gradient step')
    # axes[0].set_ylabel('Error')
    # axes[0].set_title('Joint')
    # axes[0].set_yscale("log")
    # # Subplot 2: Alternating
    # axes[1].plot(error_mod, label='model')
    # axes[1].plot(error_lat, label='latent')
    # axes[1].set_xlabel('Gradient step')
    # axes[1].set_ylabel('Error')
    # axes[1].set_title('Alternating')
    # axes[1].legend()
    # axes[1].set_yscale("log")
    # # Subplot 3: Variational Inference
    # axes[2].plot(error_elbo)
    # axes[2].set_xlabel('Gradient step')
    # axes[2].set_ylabel('Error')
    # axes[2].set_title('Variational Inference')
    # axes[2].set_yscale("log")
    # plt.tight_layout()
    #
    #
    #
    #
    # fig, axes = plt.subplots(2,2, figsize=(8,6))
    # axes = axes.flat
    # # Subplot 1: True
    # axes[0].plot(time, lam_posts)
    # axes[0].set_xlabel('Time')
    # axes[0].set_ylabel('Predicted rate')
    # axes[0].set_title('True')
    #
    # # Subplot 2: Joint
    # axes[1].plot(time, lam_joint)
    # axes[1].set_xlabel('Time')
    # axes[1].set_ylabel('Predicted rate')
    # axes[1].set_title('Joint')
    #
    # # Subplot 3: Alternating
    # axes[2].plot(time, lam_alt)
    # axes[2].set_xlabel('Time')
    # axes[2].set_ylabel('Predicted rate')
    # axes[2].set_title('Alternating')
    #
    # # Subplot 4: Variational Inference
    # axes[3].plot(time, lam_vi_mean)
    # axes[3].set_xlabel('Time')
    # axes[3].set_ylabel('Predicted rate')
    # axes[3].set_title('Variational Inference')
    #
    # plt.tight_layout()

    plt.show()