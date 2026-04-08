from time import perf_counter
import jax
import jax.numpy as jnp
import numpy as np
import networkx as nx
import pickle

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
plt.ion()

import pynapple as nap

from poisson_point_process import simulate
from poisson_point_process.regularizer_PP import GroupLasso
from poisson_point_process.basis import GenLaguerreEval, GenLaguerreInt, GenLaguerreProdIntegral, RaisedCosineLogEval, ChebyshevInterpolation, gp_basis
from poisson_point_process.poisson_process_obs_model import MonteCarloApproximation, PolynomialApproximation
from poisson_point_process.poisson_process_glm import ContinuousMC, PopulationContinuousMC, PopulationContinuousPA

from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, f1_score

from lglm import lglm_models as lglm

def rsn_w(key, p=0.15, frac_exc=0.8, m=0., v=1., self_m=0.1, self_v=0.0005, n=100, bf=10):
    n_conx = int(n * n * p)
    n_exc = int(n * frac_exc)  # number of excitatory neurons

    key, subkey1, subkey2, subkey3, subkey4 = jax.random.split(key, 5)

    # Random connectivity (off-diagonal only)
    off_diag_indices = jnp.array([i * n + j for i in range(n) for j in range(n) if i != j])
    indices = jax.random.choice(subkey1, off_diag_indices, (n_conx,), replace=False)
    row_idx = indices // n  # presynaptic neurons
    col_idx = indices % n  # postsynaptic neurons

    # Generate absolute weight values
    weights = jnp.abs(jax.random.normal(subkey2, (n_conx, bf)) * jnp.sqrt(v) + m)

    # Create neuron type mask: True for excitatory, False for inhibitory
    neuron_types = jnp.arange(n) < n_exc

    # Apply Dale's law: sign determined by presynaptic neuron type
    is_excitatory = neuron_types[row_idx]  # check type of source neuron
    weights = jnp.where(is_excitatory[:, None], weights, -weights)

    # Initialize W with zeros
    W = jnp.zeros((n, n, bf))
    W = W.at[row_idx, col_idx].set(weights)

    # Self-coupling: ALWAYS strongly negative (post-spike filters)
    # These represent refractoriness/adaptation, not Dale's law
    self_coupling = -jnp.abs(jax.random.normal(subkey4, (n, bf)) * jnp.sqrt(self_v) + self_m)
    W = W.at[jnp.arange(n), jnp.arange(n)].set(self_coupling)

    return W

def preprocess_spikes(spikes, n_list):
    n_neurons = len(n_list)
    spikes_n = jnp.array([spikes[n].shape[0] for n in n_list])
    spike_ids = jnp.repeat(jnp.arange(n_neurons), spikes_n)
    spike_times = jnp.concatenate([spikes.data[n].t for n in n_list])
    sorted_indices = jnp.argsort(spike_times)
    spike_times = spike_times[sorted_indices]
    spike_ids = spike_ids[sorted_indices]
    X_spikes = jnp.vstack((spike_times, spike_ids))
    y_spikes = jnp.vstack((X_spikes, jnp.arange(spike_times.size)))

    return X_spikes, y_spikes

def create_X(X, mapping):
    local_ids = mapping[X[1].astype(jnp.int32)]
    mask = local_ids >= 0
    return jnp.vstack((X[0, mask], local_ids[mask]))

n_neurons = 5
sim_time = 5
binsize = 0.0001
history_window = 0.005
window_size = int(history_window/binsize)
n_basis_funcs = 4
# basis_fn = RaisedCosineLogEval(history_window, n_basis_funcs)
int_fn = GenLaguerreInt(history_window, n_basis_funcs)
time = jnp.linspace(0,history_window,window_size)
# phi = jnp.exp
# phi_inverse = jnp.log
phi = jax.nn.softplus
phi_inverse = lambda x: jnp.log(jnp.exp(x) - 1)
# recording_time = nap.IntervalSet(0, sim_time)
# n_bins = int(sim_time / binsize)
# tot_time = jnp.linspace(0, sim_time, n_bins)

# def scaled_basis_fn(phi_sc, base_fn, *args, **kwargs):
#     return base_fn(*args, **kwargs) * phi_sc

basis_fn = GenLaguerreEval(history_window, n_basis_funcs)
kernels = basis_fn(-time)
# phi_sc = jnp.exp(-np.arange(n_basis_funcs) / 3)
# basis_fn_phi_inf = partial(scaled_basis_fn, phi_sc, GenLaguerreEval(history_window, n_basis_funcs))
# kernels_inf = basis_fn_phi_inf(-time)

print("simulating...")
weights_true = rsn_w(
    jax.random.PRNGKey(0),
    p=0.5,
    frac_exc=0.6,
    m=0.009,
    v=0.002,
    self_m=0.15,
    self_v=0.0005,
    n=n_neurons,
    bf=1,
).squeeze()

plt.figure()
vmax = np.abs(weights_true).max()
plt.imshow(weights_true, cmap='seismic', vmin=-vmax, vmax=vmax)
plt.ylabel("presynaptic")
plt.xlabel("postsynaptic")
plt.colorbar()

t0 = perf_counter()
spikes, act = simulate.sim_real_jax(
sim_time,
binsize,
n_neurons,
weights_true.T,
thres=0.03,
b=0.009,
b_std=0.8,
rise=0.0015,
fall=0.0020,
cond=1,
)

spikes_tsgroup = nap.TsGroup({n: np.array(jnp.argwhere(spikes[:,n] != 0).ravel() * binsize) for n in range(n_neurons)})

print(f"generated data, time {perf_counter() - t0}")

# weights_true = weights_true.T
true_conn = (weights_true!=0).astype(int)

# train/test split by time
train_dur = sim_time * 0.8
train_int = nap.IntervalSet(0, train_dur)
recording_time_train = train_int
n_bins_train = int(train_dur / binsize)
tot_time_train = jnp.linspace(train_int.start[0], train_int.end[-1], n_bins_train)

test_dur = sim_time - train_dur
test_int = nap.IntervalSet(train_dur, sim_time)
recording_time_test = test_int
n_bins_test = int(test_dur / binsize)
tot_time_test = jnp.linspace(test_int.start[0], test_int.end[-1], n_bins_train)

X_spikes, y_spikes = preprocess_spikes(spikes_tsgroup.restrict(train_int), np.arange(n_neurons))
X_spikes_test, y_spikes_test = preprocess_spikes(spikes_tsgroup.restrict(test_int), np.arange(n_neurons))

mean_rates = jnp.unique(y_spikes[1], return_counts=True)[1] / recording_time_train.tot_length()

## latent params
L = 1  # latents
P_base = 400  # frequencies (sin and cos each)
P = P_base * 2
P_vals = jnp.repeat(jnp.arange(1, P_base + 1), 2)

n_chunks = 10 # 40 seconds each
lat_w_len = recording_time_train.tot_length() / n_chunks

P_tot = P*n_chunks

kappa = 600
decay = jnp.exp(-P_vals / kappa)

# bump = 180
# lognorm_bump = jnp.exp(-(P_vals - bump)**2 / (2*2000))
# decay = lognorm_bump

basis_fn_eta = lambda x: lglm.FourierEval(lat_w_len, P)(x) * decay
basis_fn_nu = lambda z, t: (basis_fn_eta(t)) @ z.T

plt.figure()
plt.plot(P_vals/lat_w_len, decay)

plt.show()


prior_params = (
    jnp.zeros((L, P_tot)),
    np.tile(decay, (L, n_chunks)),  # jnp.ones((L, P)),
)
var_params_init = (
    jnp.array(np.random.normal(0, 0.001, (L, P_tot))),  # mu_z
    jnp.ones((L, P_tot)) * -0.1,  # log_sigma_z
)
lat_params_init = (
    jnp.array(np.random.normal(0, 0.001, (L, P_tot))),  # z
)
model_params_init = (
    jnp.zeros((n_neurons * n_basis_funcs, n_neurons)), # w
    jnp.log(mean_rates), # b
    jnp.array(np.random.normal(0, 0.001, (n_neurons, L))), # C
)
params_init_vi = model_params_init + var_params_init
params_init = model_params_init + lat_params_init

mask = np.kron(np.eye(n_neurons), np.ones(n_basis_funcs))
maxiter = 5
stepsize = 0.5
tol = 20
scan_size = 1
reg_str = 0.2

model_lat = lglm.JointLatentGLM(
    # prior_params=prior_params,
    inverse_link_function=phi,
    n_basis_funcs=n_basis_funcs,
    recording_time=recording_time_train,
    M_samples=int(1e4),
    history_window=history_window,
    glm_basis=basis_fn,
    latent_basis=basis_fn_nu,
    fourier_basis=basis_fn_eta,
    regularizer=GroupLasso(mask=mask),
    # regularizer="Lasso",
    regularizer_strength=reg_str,
    scan_size=scan_size,
    n_latent_windows=n_chunks,
    solver_kwargs={"stepsize": stepsize, "tol": tol, "maxiter": maxiter, "atol_rop": 10000, "accumulation_size": 40},
)
model_lat.init_and_run_solver(X_spikes, y_spikes, params_init)

params_lat =(model_lat.coef_, model_lat.intercept_, model_lat.loadings_,
              model_lat.latents_)
              # model_lat.post_mean_, model_lat.post_var_log_)

# print(params_lat)

# # now we subsample half of test neurons
n_range = np.arange(n_neurons)
half = int(n_neurons / 2)
id_mapping = jnp.repeat(-1, n_neurons)
sampled_ids = jnp.sort(np.random.choice(n_range, half, replace=False))
mapping = id_mapping.at[sampled_ids].set(np.arange(half))
X_test_fit = create_X(X_spikes_test, mapping)
y_test_fit = jnp.vstack((X_test_fit, np.arange(X_test_fit.shape[1])))

# now we want to just fit z
z_test, state_test = model_lat.run_test_solver(X_test_fit, y_test_fit, lat_params_init)

#now we want to predict the other half
test_ids = jnp.sort(jnp.array(np.setdiff1d(n_range, sampled_ids)))
id_mapping = jnp.repeat(-1, n_neurons)
test_mapping = id_mapping.at[test_ids].set(jnp.arange(n_neurons - half))
X_test_predict = create_X(X_spikes_test, test_mapping)
y_test_predict = jnp.vstack((X_test_predict, np.arange(X_test_predict.shape[1])))

assert jnp.allclose(X_spikes_test[0], jnp.sort(jnp.concatenate((X_test_fit[0], X_test_predict[0]))))

test_params = params_lat[:-1] + z_test
test_ll = -1 * model_lat.nll(X_test_predict, y_test_predict, test_params, random_key=jax.random.PRNGKey(1))