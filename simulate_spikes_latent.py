import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import sys

sys.path.append("/mnt/home/amedvedeva/ceph/scripts/latent_glm")

import jax
import numpy as np
import jax.numpy as jnp

import pynapple as nap

from time import perf_counter

from poisson_point_process.basis import GenLaguerreEval, gp_basis, ChebyshevInterpolation
from poisson_point_process import simulate

import lglm_models as lglm

jax.config.update("jax_enable_x64", True)
os.environ["JAX_PLATFORM_NAME"] = "gpu"

cpu = jax.devices("cpu")[0]
gpu = jax.devices("gpu")[0]


def rsn_w(key, p=0.15, neg=0.3, m=0., v=1., n=100, bf=10):
    n_conx = int(n * n * p)
    n_neg = int(n_conx * neg)
    key, subkey1, subkey2, subkey3, subkey4 = jax.random.split(key, 5)
    indices = jax.random.choice(subkey1, n * n, (n_conx,), replace=False)
    row_idx = indices // n
    col_idx = indices % n
    weights = jnp.abs(jax.random.normal(subkey2, (n_conx, bf)) * jnp.sqrt(v) + m)
    neg_idx = jax.random.choice(subkey3, n_conx, (n_neg,), replace=False)
    weights = weights.at[neg_idx].set(-weights[neg_idx])
    # Initialize W with zeros
    W = jnp.zeros((n, n, bf))
    W = W.at[row_idx, col_idx].set(weights)
    self_coupling = -1 * jnp.abs(jax.random.normal(subkey4, (n, bf)) * jnp.sqrt(v) + m)
    W = W.at[jnp.arange(n), jnp.arange(n)].set(self_coupling)
    return W


N = 10  # neurons
L = 1  # latents
P_base = 200  # frequencies (sin and cos each)
P = P_base * 2
P_vals = jnp.repeat(jnp.arange(1, P_base + 1), 2)

binsize = 0.00005
T_train = 100
T_test = 10
T = T_train + T_test
recording_time_train = nap.IntervalSet(0, T_train)
recording_time_test = nap.IntervalSet(T, T+T_test)
n_bins_tot = int(T / binsize)
n_bins_train = int(T_train / binsize)
n_bins_test = int(T_test / binsize)
time_tot = jnp.linspace(0, T, n_bins_tot)
time_train = jnp.linspace(0, T_train, n_bins_train)
time_test = jnp.linspace(0, T_test, n_bins_test)

M = int(2e5)  # MC samples
n_batches_scan = 1  # points per scan
inverse_link_function = jnp.exp

# eta is the sin/cos basis - in: (t,), out: (t, P)
# nu is z^T eta(t) - in: ((L,P), t), out: (L,t)
lengthscale = 2
decay = jnp.exp(-P_vals / lengthscale)

basis_fn_eta = lambda x: lglm.FourierEval(T, P)(x) * decay
basis_fn_nu = lambda z, t: (basis_fn_eta(t)) @ z.T

# glm basis
history_window = 0.006
window_size = int(history_window / binsize)
time_window = jnp.linspace(0, history_window, window_size)
J = 10
# basis_fn_phi = GenLaguerreEval(history_window, J)
# kernels = basis_fn_phi(-time_window)

kernels, var_expl, x_pts = gp_basis(window_size, J, gamma=50, seed=0, rh=1, len_sc=0.15, a=3000., b=0.0025, w=0.055, delay=0.06)
basis_fn_phi = ChebyshevInterpolation(x_pts, kernels * var_expl, history_window)
kernels = basis_fn_phi(-time_window)

np.random.seed(216)

C_true = jnp.array(np.random.normal(0.08, 0.1, (N, L)))
mu_z_true = 0.0
sigma_z_true = 1.0
z_true = jnp.array(np.random.normal(mu_z_true, sigma_z_true, (L, P)))

b_true = jnp.array(np.random.normal(5.0, 0.5, N))
bias_true = jnp.log(b_true)

w_true = rsn_w(jax.random.PRNGKey(0), p=0.5, neg=0.3, m=0.01, v=0.04, n=N, bf=J)
filters_true = np.einsum("ikj,tk->ijt", w_true.transpose(0,2,1), kernels)

n_batches = np.ceil(n_bins_tot / 12000)
print(f"n batches: {n_batches}")
tt0 = perf_counter()
with jax.default_device(gpu):
    rates_glm = np.zeros((n_bins_tot, N))
    rates_lat = np.zeros((n_bins_tot, N))

    batch_size = int(n_bins_tot / n_batches)
    i = 0
    y_init = jnp.zeros((window_size, N))
    params_sim = (w_true.transpose(1, 0, 2), jnp.log(b_true * binsize))
    for s in range(0, n_bins_tot, batch_size):
        # t0 = perf_counter()
        bsize = min(batch_size, n_bins_tot - s)
        time_batch = time_tot[s:s + bsize]

        lat_b = basis_fn_nu(z_true, time_batch)
        # rates_lat[s:s + bsize] = inverse_link_function(lat_b @ C_true.T) * binsize
        rates_lat[s:s + bsize] = lat_b @ C_true.T

        X_c, fr = simulate.poisson_counts_recurrent(
            bsize, N, window_size, kernels, params_sim, inverse_link_function, init_spikes=y_init, seed=123 + i
        )
        print(X_c.sum())
        y_init = X_c[-window_size:]

        # rates_glm[s:s + bsize] = fr
        rates_glm[s:s + bsize] = jnp.log(fr / binsize)

        i += 1
        print(f"{i} / {n_batches}, {perf_counter() - tt0}")
print(f"generated rates, time {perf_counter() - tt0}")

# lam_posts = rates_glm + rates_lat
lam_posts = jnp.exp(rates_lat + rates_glm) * binsize

spike_counts = jax.random.poisson(jax.random.PRNGKey(2), lam_posts)
print(f" mean rates: {spike_counts.sum(0) / T}")

spike_times, spike_ids = simulate.poisson_times(spike_counts[:n_bins_train], T_train, binsize)
X_spikes = jnp.vstack((spike_times, spike_ids))
y_spikes = jnp.vstack((X_spikes, jnp.arange(spike_times.size)))

spike_times, spike_ids = simulate.poisson_times(spike_counts[n_bins_train:], T_test, binsize)
X_spikes_test = jnp.vstack((spike_times, spike_ids))
y_spikes_test = jnp.vstack((X_spikes_test, jnp.arange(spike_times.size)))

dataset = {
    "X_spikes": X_spikes,
    "y_spikes": y_spikes,
    "X_spikes_test": X_spikes_test,
    "y_spikes_test": y_spikes_test,
    "lam_posts": lam_posts,
    "rates_glm": rates_glm,
    "rates_lat": rates_lat,
    "kernels": kernels,
    "w_true": w_true,
    "b_true": bias_true,
    "C_true": C_true,
    "z_true": z_true,

}

np.savez("/mnt/home/amedvedeva/ceph/glm_lat_20n_110s.npz", **dataset)

print("Script terminated")