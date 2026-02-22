import jax
import numpy as np
import jax.numpy as jnp

import pynapple as nap

from time import perf_counter

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
plt.ion()

from poisson_point_process.basis import GenLaguerreEval
from poisson_point_process import simulate

import lglm_models as lglm

# 1: joint
# 2: alternating
# 3: VI

def rsn_w(key, p=0.15, neg=0.3, m=0., v=1., n=100, bf=10):
    n_conx = int(n * n * p)
    print(n_conx)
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

def plot_rates_spikes(lam_posts, spike_counts, time):
    fig, ax = plt.subplots(figsize=(12, 6))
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

    return fig

def plot_latents(z, time):
    fig = plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(basis_fn_eta(time))
    plt.subplot(1,2,2)
    plt.plot(basis_fn_nu(z, time))
    plt.tight_layout()

    return fig

def unpack_params(params, kernels, time, latent_basis):
    w, b, C, z = params[:4]
    weights = w.reshape(w.shape[1], -1, w.shape[1])

    filters_glm = jnp.einsum("ikj,tk->ijt", weights, kernels)
    latents_raw = latent_basis(z, time)
    latents_mapped_with_offset = latents_raw @ C.T + b[None,:]

    return filters_glm, latents_raw, latents_mapped_with_offset

######### SIMULATION PARAMS ##########
N = 20 # neurons
L = 1 # latents
P_base = 25 # frequencies (sin and cos each)
P = P_base * 2
P_vals = jnp.repeat(jnp.arange(1, P_base + 1), 2)

T = 20 # tot time (sec)
recording_time = nap.IntervalSet(0, T)
binsize = 0.00005
n_bins = int(T / binsize)

M = int(1e5) # MC samples
n_batches_scan = 1 # points per scan
inverse_link_function = jnp.exp

# eta is the sin/cos basis - in: (t,), out: (t, P)
# nu is z^T eta(t) - in: ((L,P), t), out: (L,t)
lengthscale = 2
decay = jnp.exp(-P_vals / lengthscale)
basis_fn_eta = lambda x: lglm.FourierEval(T, P)(x) * decay
basis_fn_nu = lambda z, t: (basis_fn_eta(t)) @ z.T

# glm basis
history_window = 0.006
window_size = int(history_window/binsize)
time_window = jnp.linspace(0, history_window, window_size)
J = 4
basis_fn_phi = GenLaguerreEval(history_window, J)
kernels = basis_fn_phi(-window_size)

########## SIMULATE DATA ##########
# generative params
np.random.seed(216)

C_true = jnp.array(np.random.normal(0.5, 1.0, (N, L)))
mu_z_true = 0.2
sigma_z_true = 0.8
z_true = jnp.array(np.random.normal(mu_z_true, sigma_z_true, (L, P)))

b_true = jnp.array(np.random.normal(1.2, 0.3, N))
bias_true = jnp.log(b_true)

w_true = rsn_w(jax.random.PRNGKey(0), p=0.1, neg=0.25, m=0, v=0.0017, n=N, bf=J)

tot_time = jnp.linspace(0, T, n_bins)
lat_true = basis_fn_nu(z_true, tot_time)
rates_lat = inverse_link_function(lat_true @ C_true.T + b_true[None,:]) * binsize

_, rates_glm = simulate.poisson_counts_recurrent(
    n_bins, N, window_size, kernels, (w_true, b_true), inverse_link_function
)

lam_posts = rates_glm * rates_lat

spike_counts = jax.random.poisson(jax.random.PRNGKey(2), lam_posts)
print(f" mean rates: {spike_counts.sum(0) / T}")

spike_times, spike_ids = simulate.poisson_times(spike_counts, T, binsize)
X_spikes = jnp.vstack((spike_times, spike_ids))
y_spikes = jnp.vstack((X_spikes, jnp.arange(spike_times.size)))

mean_rates = jnp.unique(y_spikes[1], return_counts=True)[1] / recording_time.tot_length()

# INITIALIZE PARAMS
# prior params: mu_prior, sigma_prior (std normal here)
# prior params are passed to the model at initialization as attributes
prior_params = (jnp.zeros((L, P)), jnp.ones((L, P)))

# var params: mu_z, log_sigma_z
var_params_init = (
    jnp.array(np.random.normal(0, 0.001, (L, P))),  # mu_z
    jnp.ones((L, P)) * -7,  # log_sigma_z
)

# model params: w, b, C
model_params_init = (
    jnp.zeros((N * J, N)),
    jnp.log(mean_rates),
    jnp.array(np.random.normal(0, 0.001, (N, L)))
)

# non-variational z
latent_params_init = (jnp.array(np.random.normal(0, 0.001, (L, P))),)

# full params tuple: (w, b, C, mu_z, log_sigma_z) - for variational inference
params_init_vi = model_params_init + var_params_init
# full params tuple: (w, b, C, z) - without variational inference
params_init = model_params_init + latent_params_init


# MODELS
STEPSIZE = 0.3
MAX_STEPS = 1000
ATOL = 0.8

# JOINT
model_joint = lglm.JointLatentGLM(
    recording_time=recording_time,
    M_samples=M,
    history_window=history_window,
    glm_basis=basis_fn_phi,
    latent_basis=basis_fn_nu,
    fourier_basis=basis_fn_eta,
    regularizer="UnRegularized",
    regularizer_strength=None,
    random_key=jax.random.PRNGKey(0),
    inverse_link_function=inverse_link_function,
    scan_size=n_batches_scan,
    solver_kwargs={"stepsize": STEPSIZE, "tol": ATOL, "maxiter": MAX_STEPS, "rtol_rop": 1e-1, "accumulation_size": 100},
)

t0 = perf_counter()

params_joint = params_init
state_joint = model_joint.init_solver(X_spikes, y_spikes, params_joint)
loss_joint = np.zeros(MAX_STEPS)
for step in range(MAX_STEPS):
    params_joint, state_joint = model_joint.update(params_joint, state_joint, X_spikes, y_spikes)
    loss_joint[step] = state_joint.f
    rop_state = state_joint.opt_state[2]
    if step % 10 == 0:
        print(f"Step {step}: count={rop_state.count}, avg_value={rop_state.avg_value}, scale={rop_state.scale} loss {state_joint.f}")

# model_joint.init_and_run_solver(X_spikes, y_spikes, params_init)
print(f"fit joint model, time: {perf_counter() - t0}, steps: {model_joint.solver_state_.step}")

rop_state = state_joint.opt_state[2]
print(f"\nReduceLROnPlateauState:")
print(f" scale: {rop_state.scale}")
print(f" best_value: {rop_state.best_value}")
print(f" plateau_count: {rop_state.plateau_count}")
print(f" count: {rop_state.count}")
print(f" avg_value: {rop_state.avg_value}")

# ALTERNATING
model_alternating = lglm.AlternatingLatentGLM(
    recording_time=recording_time,
    M_samples=M,
    history_window=history_window,
    glm_basis=basis_fn_phi,
    latent_basis=basis_fn_nu,
    fourier_basis=basis_fn_eta,
    solver_kwargs={"stepsize": STEPSIZE, "tol": ATOL, "maxiter": MAX_STEPS, "rtol_rop": 1e-1, "accumulation_size": 100},
)

t0 = perf_counter()
model_alternating.init_and_run_solver(X_spikes, y_spikes, params_init)
print(f"fit alternating model, time: {perf_counter() - t0}, steps: {model_alternating.solver_state_[0].step}")

loss_alt = (model_alternating.loss_m, model_alternating.loss_z)
params_alt = (model_alternating.coef_, model_alternating.intercept_, model_alternating.loadings_, model_alternating.latents_)

# VARIATIONAL INFERENCE
model_elbo = lglm.ELBOLatentGLM(
    prior_params=prior_params,
    recording_time=recording_time,
    M_samples=M,
    history_window=history_window,
    glm_basis=basis_fn_phi,
    latent_basis=basis_fn_nu,
    fourier_basis=basis_fn_eta,
    solver_kwargs={"stepsize": STEPSIZE, "tol": ATOL, "maxiter": MAX_STEPS},
)

t0 = perf_counter()

params_elbo= params_init_vi
state_elbo = model_elbo.init_solver(X_spikes, y_spikes, params_elbo)
loss_elbo = np.zeros(MAX_STEPS)
for step in range(MAX_STEPS):
    params_elbo, state_elbo = model_elbo.update(params_elbo, state_elbo, X_spikes, y_spikes)
    loss_elbo[step] = state_elbo.f
    rop_state = state_elbo.opt_state[2]
    if step % 10 == 0:
        print(f"Step {step}: count={rop_state.count}, avg_value={rop_state.avg_value}, scale={rop_state.scale} loss {state_elbo.f}")

# model_elbo.init_and_run_solver(X_spikes, y_spikes, params_init_vi)
print(f"fit VI model, time: {perf_counter() - t0}, steps: {model_elbo.solver_state_.step}")

# RESULTS
glm_filt_joint, lat_raw_joint, lat_joint = unpack_params(params_joint, kernels, tot_time, basis_fn_nu)
glm_filt_alt, lat_raw_alt, lat_alt = unpack_params(params_alt, kernels, tot_time, basis_fn_nu)
glm_filt_elbo, lat_raw_elbo, lat_elbo = unpack_params(params_elbo, kernels, tot_time, basis_fn_nu)
# gpfa only for now
pred_rate_joint = inverse_link_function(lat_joint)
pred_rate_alt = inverse_link_function(lat_alt)
pred_rate_elbo = inverse_link_function(lat_elbo)


lglm.plot_loss_lat_rate(
    losses=[loss_joint, loss_alt, loss_elbo],
    lat_raw=[lat_raw_joint, lat_raw_alt, lat_raw_elbo],
    lat_true=lat_true,
    pred_rates=[pred_rate_joint, pred_rate_alt, pred_rate_elbo],
    true_rates=lam_posts/binsize,
    model_names=["joint","alternating","vi"],
    n_neurons=N,
    time=tot_time,
    rate_stack=True)
plt.show()

