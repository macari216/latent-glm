import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import argparse

from time import perf_counter
import jax
import jax.numpy as jnp
import numpy as np
import networkx as nx
import pickle

import pynapple as nap

from poisson_point_process.basis import GenLaguerreEval, GenLaguerreInt, GenLaguerreProdIntegral, RaisedCosineLogEval, ChebyshevInterpolation, gp_basis
from poisson_point_process.poisson_process_obs_model import MonteCarloApproximation, PolynomialApproximation
from poisson_point_process.poisson_process_glm import ContinuousMC, PopulationContinuousMC, PopulationContinuousPA

from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, f1_score

import sys
sys.path.append("/mnt/home/amedvedeva/ceph/scripts/latent_glm")
import lglm_models as lglm

jax.config.update("jax_enable_x64", True)
os.environ["JAX_PLATFORM_NAME"] = "gpu"

cpu = jax.devices("cpu")[0]
gpu = jax.devices("gpu")[0]

parser = argparse.ArgumentParser()
parser.add_argument("-r", "--RandomSeed", help="Provide random seed")
args = parser.parse_args()
seed = int(args.RandomSeed)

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


def compute_roc_curve(true_conn, filters):
    abs_argmax = np.argmax(np.abs(filters), axis=1)
    peak_filt = np.array(np.take_along_axis(filters, abs_argmax[:, np.newaxis], axis=1).squeeze(axis=1))
    scores = np.abs(peak_filt)
    fpr, tpr, roc_thresh = roc_curve(true_conn, scores)
    roc_auc = auc(fpr, tpr)
    ap = average_precision_score(true_conn, scores)

    precision, recall, _ = precision_recall_curve(true_conn.ravel(), scores.ravel())
    pr_auc = auc(recall, precision)
    print(f"pr auc: {pr_auc}")

    # f1s = []
    # for t in roc_thresh:
    #     preds = (scores >= t).astype(int)
    #     f1s.append(f1_score(true_conn, preds))
    # best_t = roc_thresh[np.argmax(f1s)]
    # pred_conn = (scores >= best_t).astype(int)
    pred_conn = []

    return fpr, tpr, roc_auc, ap, pr_auc

def preprocess_spikes(spikes, n_neurons):
    spikes_n = jnp.array([spikes[n].shape[0] for n in range(n_neurons)])
    spike_ids = jnp.repeat(jnp.arange(n_neurons), spikes_n)
    spike_times = jnp.concatenate([spikes.data[n].t for n in range(n_neurons)])
    sorted_indices = jnp.argsort(spike_times)
    spike_times = spike_times[sorted_indices]
    spike_ids = spike_ids[sorted_indices]
    X_spikes = jnp.vstack((spike_times, spike_ids))
    y_spikes = jnp.vstack((X_spikes, jnp.arange(spike_times.size)))

    return X_spikes, y_spikes

def model_fit_lat(X_train, y_train, true_conn, reg_str, stepsize=0.1, maxiter=1000, tol=0.5, scan_size=1,
                  init_params=None):
    n_neurons = true_conn.shape[0]
    mean_rates = jnp.unique(X_train[1], return_counts=True)[1] / recording_time.tot_length()

    prior_params = (
        jnp.zeros((L, P)),
        np.tile(decay, L).reshape(L, P),  # jnp.ones((L, P)),
    )

    var_params_init = (
        jnp.array(np.random.normal(0, 0.001, (L, P))),  # mu_z
        jnp.ones((L, P)) * -2,  # log_sigma_z
    )

    # C0 = init_C(X_spikes, n_neurons, L, 0.05)
    model_params_init = (
        jnp.zeros((n_neurons * n_basis_funcs, n_neurons)),
        jnp.log(mean_rates),
        jnp.array(np.random.normal(0, 0.001, (n_neurons, L))),
    )
    params_init_vi = model_params_init + var_params_init

    model_lat = lglm.ELBOLatentGLM(
        prior_params=prior_params,
        recording_time=recording_time,
        M_samples=int(3e5),
        history_window=history_window,
        glm_basis=basis_fn,
        latent_basis=basis_fn_nu,
        fourier_basis=basis_fn_eta,
        regularizer="Lasso",
        regularizer_strength=reg_str,
        scan_size=scan_size,
        solver_kwargs={"stepsize": stepsize, "tol": tol, "maxiter": maxiter, "atol_rop": 10, "accumulation_size": 40},
    )

    t0 = perf_counter()
    model_lat.init_and_run_solver(X_train, y_train, params_init_vi)
    print(f"fit in {model_lat.solver_state_.step} steps, loss {model_lat.solver_state_.f}, time {perf_counter() - t0}")
    fit_time = perf_counter() - t0
    fit_params = (model_lat.coef_, model_lat.intercept_)

    # params = params_init_vi
    # state = model_lat.init_solver(X_train, y_train, params)
    # loss = np.zeros(maxiter)
    # prev_loss = jnp.inf
    # for step in range(maxiter):
    #     params, state = model_lat.update(params, state, X_train, y_train)
    #     loss[step] = state.f
    #     updates = state.f - prev_loss
    #     terminate = jnp.abs(updates) / stepsize < tol
    #     if terminate:
    #         print(f"completed: step {step}, loss {loss[step]}")
    #         break
    #     prev_loss = state.f
    #     if step % 10 == 0:
    #         print(f"Step {step}: loss {state.f}")
    #         weights, bias = model_lat.coef_.reshape(n_neurons,n_basis_funcs,n_neurons), model_lat.intercept_
    #         filters_raw = np.einsum("ikj,tk->ijt", weights, kernels)
    #         filters = phi(filters_raw + bias[None, :, None])
    #         fpr, tpr, roc_auc, ap, _ = compute_roc_curve(true_conn.reshape(n_neurons**2,-1), filters_raw.reshape(n_neurons**2,-1))
    #         print(f"roc auc: {roc_auc}")
    # plt.plot(loss[loss!=0])
    # plt.show()
    # fit_time = perf_counter() - t0

    # compute roc
    weights, bias = model_lat.coef_.reshape(n_neurons, n_basis_funcs, n_neurons), model_lat.intercept_
    filters_raw = np.einsum("ikj,tk->ijt", weights, kernels)
    filters = phi(filters_raw + bias[None, :, None])

    fpr, tpr, roc_auc, ap, pr_auc = compute_roc_curve(true_conn.reshape(n_neurons ** 2, -1),
                                                 filters_raw.reshape(n_neurons ** 2, -1))

    print(f"roc auc: {roc_auc}")

    return fit_time, filters, model_lat.post_mean_, model_lat.loadings_, fpr, tpr, roc_auc, pr_auc


def model_fit(X_train, y_train, true_conn, reg_str,
              stepsize=0.1, maxiter=1000, tol=0.5,  scan_size=1, init_params=None):
    n_neurons = true_conn.shape[0]

    obs_model_mc = MonteCarloApproximation(
        n_basis_funcs=n_basis_funcs,
        n_batches_scan=scan_size,
        history_window=history_window,
        control_var=True,
        int_function=int_fn,
        M_samples=int(3e5),
        eval_function=basis_fn,
    )

    model_mc = PopulationContinuousMC(
        solver_name="ProxStochasticAdamRoP",
        observation_model=obs_model_mc,
        recording_time=recording_time,
        inverse_link_function=phi,
        # regularizer=GroupLasso(mask=mask),
        regularizer="Lasso",
        regularizer_strength=reg_str,
        random_key=jax.random.PRNGKey(0),
        solver_kwargs={"stepsize": stepsize, "tol": tol, "maxiter": maxiter,
                       "atol_rop": 10, "accumulation_size": 40})

    t0 = perf_counter()
    if init_params is None:
        model_mc.fit(X_train, y_train)
    else:
        model_mc.fit(X_train, y_train, init_params=init_params)
    print(f"fit in {model_mc.solver_state_.step} steps")
    fit_time = perf_counter() - t0
    fit_params = (model_mc.coef_, model_mc.intercept_)

    # if init_params is None:
    #     params = model_mc.initialize_params(X_train, y_train)
    # else:
    #     params = model_mc.initialize_params(X_train, y_train, init_params=init_params)
    # state = model_mc.initialize_state(X_train, y_train, params)
    # loss = np.zeros(maxiter)
    # prev_loss = jnp.inf
    # for step in range(maxiter):
    #     params, state = model_mc.update(params, state, X_train, y_train)
    #     # print(np.argwhere(np.isnan(params[0])))
    #     loss[step] = state.f
    #     updates = state.f - prev_loss
    #     terminate = jnp.abs(updates) / stepsize < tol
    #     if terminate:
    #         print(f"completed: step {step}, loss {loss[step]}, time {perf_counter() - t0}")
    #         break
    #     prev_loss = state.f
    #     if step % 10 == 0:
    #         print(f"Step {step}: loss {state.f}")
    #         weights, bias = model_mc.coef_.reshape(n_neurons,n_basis_funcs,n_neurons), model_mc.intercept_
    #         filters_raw = np.einsum("ikj,tk->ijt", weights, kernels)
    #         filters = phi(filters_raw + bias[None, :, None])
    #         fpr, tpr, roc_auc, ap, _ = compute_roc_curve(true_conn.reshape(n_neurons**2,-1), filters_raw.reshape(n_neurons**2,-1))
    #         print(f"roc auc: {roc_auc}")
    # plt.plot(loss[loss!=0])
    # plt.show()
    # fit_time = perf_counter() - t0
    # fit_params = (model_mc.coef_, model_mc.intercept_)

    # compute roc
    weights, bias = model_mc.coef_.reshape(n_neurons, n_basis_funcs, n_neurons), model_mc.intercept_
    filters_raw = np.einsum("ikj,tk->ijt", weights, kernels)
    filters = phi(filters_raw + bias[None, :, None])

    fpr, tpr, roc_auc, ap, pr_auc = compute_roc_curve(true_conn.reshape(n_neurons ** 2, -1),
                                                 filters_raw.reshape(n_neurons ** 2, -1))

    print(f"roc auc: {roc_auc}")

    return fit_time, filters, fpr, tpr, roc_auc, pr_auc


def create_ridge_schedule(n_range, sample_sizes,
                          lambda_min=0, lambda_max=75
                          ):
    lambdas = lambda_min + (lambda_max - lambda_min) * n_range / n_range.max()

    return lambdas[sample_sizes - 1]


def init_C(spikes, N, L, binsize=0.05):
    spikes_tsgroup = nap.TsGroup({n: nap.Ts(spikes[0, spikes[1] == n]) for n in range(N)})
    spikes_binned = spikes_tsgroup.count(bin_size=binsize)
    centered = spikes_binned - spikes_binned.mean(0)
    _, _, V = np.linalg.svd(centered, full_matrices=False)
    C0 = V[:L].T
    col_norms = np.linalg.norm(C0, axis=0) + jnp.finfo(C0.dtype).eps

    # sign anchoring
    for l in range(L):
        idx = np.argmax(np.abs(C0[:, l]))
        if C0[idx, l] < 0:
            C0[:, l] *= -1.0

    return C0 / col_norms


def create_X(X, mapping):
    local_ids = mapping[X[1].astype(jnp.int32)]
    mask = local_ids >= 0
    return jnp.vstack((X[0, mask], local_ids[mask]))

graph = nx.read_graphml('/mnt/home/amedvedeva/ceph/LIF_simulator/graph0_fast.graphml')
true_conn = nx.adjacency_matrix(graph).todense()
true_conn = true_conn + np.eye(true_conn.shape[0])
spikes = pickle.load(open('/mnt/home/amedvedeva/ceph/LIF_simulator/spikes1_1000_fast.pckl', 'rb'))
spikes_tsgroup = nap.TsGroup({n: np.array(spikes[n])/1000 for n in range(len(spikes))})

n_neurons = 100
sim_time = 500
binsize = 0.0003
history_window = 0.025
window_size = int(history_window/binsize)
n_basis_funcs = 5
time = jnp.linspace(0,history_window,window_size)
# phi = jnp.exp
# phi_inverse = jnp.log
phi = jax.nn.softplus
phi_inverse = lambda x: jnp.log(jnp.exp(x) - 1)

recording_time = nap.IntervalSet(2, 2+sim_time)
n_bins = int(sim_time / binsize)
tot_time = jnp.linspace(2, 2+sim_time, n_bins)

# train_dur = 500
# train_int = nap.IntervalSet(2, 2+train_dur)
# test_int = nap.IntervalSet(2+train_dur, 2+sim_time)
# recording_time_train = train_int
# n_bins_train = int(train_dur / binsize)
# tot_time_train = jnp.linspace(2, 2+train_dur, n_bins)


basis_fn = GenLaguerreEval(history_window, n_basis_funcs)
kernels = basis_fn(-time)
int_fn = GenLaguerreInt(history_window, n_basis_funcs)

L = 1  # latents
P_base = 1000  # frequencies (sin and cos each)
P = P_base * 2
P_vals = jnp.repeat(jnp.arange(1, P_base + 1), 2)

# eta is the sin/cos basis - in: (t,), out: (t, P)
# nu is z^T eta(t) - in: ((L,P), t), out: (L,t)
kappa = 10
decay = jnp.exp(-P_vals / kappa)

basis_fn_eta = lambda x: lglm.FourierEval(sim_time, P)(x) * decay
basis_fn_nu = lambda z, t: (basis_fn_eta(t)) @ z.T

X_spikes, y_spikes = preprocess_spikes(spikes_tsgroup.restrict(recording_time), n_neurons)
mean_rates = jnp.unique(y_spikes[1], return_counts=True)[1] / recording_time.tot_length()

# set up subsampling
n_range = np.arange(n_neurons)
sample_sizes = np.linspace(5,100,6).astype(int)

reg_str = create_ridge_schedule(n_range, sample_sizes,1,20)

np.random.seed(seed)
id_mapping = jnp.repeat(-1, n_neurons)
sampled_ids = [jnp.sort(np.random.choice(n_range, ss, replace=False)) for ss in sample_sizes]

# WITHOUT LATENT
stepsize = [0.75, 1.0, 1.0, 1.2, 1.2, 1.4]
tol = [0.5, 1, 3, 5, 5, 5]
scan_sizes = [1,1,1,2,2,2]

roc_auc_ss = np.zeros(6)
pr_auc_ss = np.zeros(6)
fpr_ss = []
tpr_ss = []
filters_ss = []

for i, ss in enumerate(sample_sizes):
    mapping = id_mapping.at[sampled_ids[i]].set(np.arange(ss))
    X_train = create_X(X_spikes, mapping)
    y_train = jnp.vstack((X_train, np.arange(X_train.shape[1])))
    sampled_conn = true_conn[np.ix_(sampled_ids[i], sampled_ids[i])]
    fit_time, filters, fpr, tpr, roc_auc, pr_auc = model_fit(X_train, y_train, sampled_conn, reg_str[i],
              stepsize=stepsize[i], maxiter=700, tol=tol[i], scan_size=scan_sizes[i], init_params=None)
    filters_ss.append(filters)
    fpr_ss.append(fpr)
    tpr_ss.append(tpr)
    roc_auc_ss[i] = roc_auc
    pr_auc_ss[i] = pr_auc

    print(f"fit {i+1}/{sample_sizes.size}, {ss} neurons, auc {roc_auc}, time {fit_time}")


# WITH LATENT
reg_str = create_ridge_schedule(n_range, sample_sizes, 1, 20)
stepsize = [0.01, 0.05, 0.05, 0.05, 0.01, 0.01]
tol = [0.1, 1, 3, 5, 5, 5]
scan_sizes = [1,1,2,2,2,5]

roc_auc_ss_lat = np.zeros(6)
pr_auc_ss_lat = np.zeros(6)
latent_ss = np.zeros((6,L,P))
loadings_ss = []
fpr_ss_lat = []
tpr_ss_lat = []
filters_ss_lat = []

for i, ss in enumerate(sample_sizes):
    mapping = id_mapping.at[sampled_ids[i]].set(np.arange(ss))
    X_train = create_X(X_spikes, mapping)
    y_train = jnp.vstack((X_train, np.arange(X_train.shape[1])))
    sampled_conn = true_conn[np.ix_(sampled_ids[i], sampled_ids[i])]

    fit_time, filters, latent, loadings, fpr, tpr, roc_auc, pr_auc = model_fit_lat(
        X_train, y_train, sampled_conn, reg_str[i], stepsize=stepsize[i],
        maxiter=700, tol=tol[i], scan_size=scan_sizes[i], init_params=None
    )
    filters_ss_lat.append(filters)
    fpr_ss_lat.append(fpr)
    tpr_ss_lat.append(tpr)
    loadings_ss.append(loadings)
    roc_auc_ss_lat[i] = roc_auc
    pr_auc_ss_lat[i] = pr_auc
    latent_ss[i] = latent

    print(f"fit {i + 1}/{sample_sizes.size}, {ss} neurons, auc {roc_auc}")

results = {
        "roc_auc_ss": roc_auc_ss, # array (6,)
        "pr_auc_ss": pr_auc_ss, # array (6,)
        "fpr_ss": fpr_ss, # list (6,) inhomogeneous
        "tpr_ss": tpr_ss, # list (6,) inhomogeneous
        "filters_ss": filters_ss, # list (6,) inhomogeneous
        "roc_auc_ss_lat": roc_auc_ss_lat, # array (6,)
        "pr_auc_ss_lat": pr_auc_ss_lat, # array (6,)
        "fpr_ss_lat": fpr_ss_lat, # list (6,) inhomogeneous
        "tpr_ss_lat": tpr_ss_lat, # list (6,) inhomogeneous
        "filters_ss_lat": filters_ss_lat, # list (6,) inhomogeneous
        "latent_ss": latent_ss, # array (6, 1, 2000)
        "loadings_ss": loadings_ss, # list (6,) inhomogeneous
        "seed": seed, # int
        "sample_sizes": sample_sizes, # array (6,)
        "samples_ids": sampled_ids, # list (6,) inhomogeneous
}

with open(f"/mnt/home/amedvedeva/ceph/100LIFn_subsampling_results_{seed}_k30.pkl", "wb") as f:
    pickle.dump(results, f)

print("Script terminated.")