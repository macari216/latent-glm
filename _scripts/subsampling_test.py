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

from poisson_point_process.basis import GenLaguerreEval, GenLaguerreInt, RaisedCosineLogEval
from poisson_point_process.poisson_process_obs_model import MonteCarloApproximation
from poisson_point_process.poisson_process_glm import ContinuousMC, PopulationContinuousMC

from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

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


def compute_roc_curve(true_conn, filters):
    abs_argmax = np.argmax(np.abs(filters), axis=1)
    peak_filt = np.array(np.take_along_axis(filters, abs_argmax[:, np.newaxis], axis=1).squeeze(axis=1))
    scores = np.abs(peak_filt)
    fpr, tpr, roc_thresh = roc_curve(true_conn, scores)
    roc_auc = auc(fpr, tpr)
    ap = average_precision_score(true_conn, scores)

    precision, recall, thresholds = precision_recall_curve(true_conn.ravel(), scores.ravel())
    pr_auc = auc(recall, precision)

    return fpr, tpr, roc_auc, precision, recall, pr_auc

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

def lat_model_fit(X, y, ss, sampled_conn, reg_str,
                  maxiter=500, stepsize=0.5, tol=1e-5, scan_size=50):
    # WITH LATNET
    prior_params = (
        jnp.zeros((L, P_tot)),
        # jnp.tile(decay, (L, n_chunks)),
        jnp.ones((L, P_tot)),
    )

    var_params_init = (
        jnp.array(np.random.normal(0, 0.001, (L, P_tot))),  # mu_z
        jnp.ones((L, P_tot)) * -0.1,  # log_sigma_z
    )

    lat_params_init = (
        jnp.array(np.random.normal(0, 0.001, (L, P_tot))),  # z
    )

    model_params_init = (
        jnp.zeros((ss * n_basis_funcs, ss)),
        phi_inverse(mean_rates_ss),
        jnp.array(np.random.normal(0, 0.001, (ss, L))),
    )

    params_init_vi = model_params_init + var_params_init
    params_init = model_params_init + lat_params_init
    mask = np.kron(np.eye(ss), np.ones(n_basis_funcs))

    model_lat = lglm.ELBOLatentGLM(
        prior_params=prior_params,
        # inverse_link_function=phi,
        n_basis_funcs=n_basis_funcs,
        recording_time=recording_time,
        M_samples=int(5e5),
        history_window=history_window,
        glm_basis=basis_fn,
        latent_basis=basis_fn_nu,
        fourier_basis=basis_fn_eta,
        # regularizer=GroupLasso(mask=mask),
        regularizer="Ridge",
        regularizer_strength=reg_str,
        # regularizer_strength_C=1,
        scan_size=scan_size,
        n_latent_windows=n_chunks,
        solver_kwargs={"stepsize": stepsize, "tol": tol, "maxiter": maxiter, "atol_rop": 0.1, "accumulation_size": 20},
    )
    t0 = perf_counter()
    model_lat.init_and_run_solver(X, y, params_init_vi)
    params = (model_lat.coef_, model_lat.intercept_, model_lat.loadings_,
                  # model_lat.latents_)
                  model_lat.post_mean_, model_lat.post_var_log_)
    fit_time = perf_counter() - t0
    print(f"fit in {model_lat.solver_state_.step} steps, loss {model_lat.solver_state_.f}, time {fit_time}")

    sparsity = (params[0].reshape(ss, -1, ss).sum(1)==0).sum() / params[0].reshape(ss, -1, ss).sum(1).size
    print(f"connx set to 0: {sparsity}")

    weights, bias = params[0].reshape(ss, -1, ss), params[1]
    filters_raw_lat = np.einsum("ikj,tk->ijt", weights, kernels)

    fpr, tpr, roc_auc, pr, rec, pr_auc = compute_roc_curve(sampled_conn.reshape(ss ** 2, -1),
                                                           filters_raw_lat.reshape(ss **2, -1))

    print(f"ROC AUC: {roc_auc}, PR AUC: {pr_auc}")

    return params, fpr, tpr, roc_auc, pr, rec, pr_auc


def model_fit(X, y, ss, sampled_conn, reg_str,
              maxiter=500, stepsize=0.5, tol=1e-5, scan_size=50):
    mask = np.kron(np.eye(ss), np.ones(n_basis_funcs))

    t0 = perf_counter()
    obs_model_mc = MonteCarloApproximation(
        n_basis_funcs=n_basis_funcs,
        n_batches_scan=scan_size,
        history_window=history_window,
        # control_var=True,
        # int_function=int_fn,
        M_samples=int(5e5),
        eval_function=basis_fn,
    )

    model_mc = PopulationContinuousMC(
        solver_name="StochasticAdamRoP",
        observation_model=obs_model_mc,
        recording_time=recording_time,
        inverse_link_function=phi,
        # regularizer=GroupLasso(mask=mask),
        regularizer="Ridge",
        regularizer_strength=reg_str, #compute_reg_strength_gl(reg_str, mean_rates_ss, ss),
        random_key=jax.random.PRNGKey(0),
        solver_kwargs={"stepsize": stepsize, "tol": tol, "maxiter": maxiter,
                       "atol_rop": 0.1, "accumulation_size": 20})

    # jax.config.update("jax_log_compiles", True)
    model_mc.fit(X, y)
    fit_time = perf_counter() - t0
    print(f"fit in {model_mc.solver_state_.step} steps, loss {model_mc.solver_state_.f}, time {fit_time}")

    params = (model_mc.coef_, model_mc.intercept_)

    # sparsity = (params[0].reshape(ss, -1, ss).sum(1)==0).sum() / params[0].reshape(ss, -1, ss).sum(1).size
    # # sparsity = (params[0].ravel()==0).sum() / params[0].size
    # print(f"connx set to 0: {sparsity}")

    weights, bias = params[0].reshape(ss, -1, ss), params[1]
    filters_raw = np.einsum("ikj,tk->ijt", weights, kernels)

    fpr, tpr, roc_auc, pr, rec, pr_auc = compute_roc_curve(sampled_conn.reshape(ss ** 2, -1),
                                                           filters_raw.reshape(ss **2, -1))

    print(f"ROC AUC: {roc_auc}, PR AUC: {pr_auc}")

    return params, fpr, tpr, roc_auc, pr, rec, pr_auc

def create_ridge_schedule(n_range, sample_sizes,
                          lambda_min=0, lambda_max=75
                          ):
    lambdas = lambda_min + (lambda_max - lambda_min) * n_range / n_range.max()

    return lambdas[sample_sizes -1]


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

graph = nx.read_graphml('/mnt/home/amedvedeva/ceph/LIF_simulator/graph1_500_neur.graphml')
true_conn = nx.adjacency_matrix(graph).todense()
true_conn = true_conn + np.eye(true_conn.shape[0])
spikes = pickle.load(open('/mnt/home/amedvedeva/ceph/LIF_simulator/spikes_500_neur_graph1_delay_3ms_600s.pckl', 'rb'))
spikes_tsgroup = nap.TsGroup({n: np.array(spikes[n])/1000 for n in range(len(spikes))})

n_neurons = 500
sim_time = 600
binsize = 0.0001

history_window = 0.01
window_size = int(history_window/binsize)
time = jnp.linspace(0,history_window,window_size)

n_basis_funcs = 5
int_fn = GenLaguerreInt(history_window, n_basis_funcs)
# basis_fn = GenLaguerreEval(history_window, n_basis_funcs)
basis_fn = RaisedCosineLogEval(history_window, n_basis_funcs)
kernels = basis_fn(-time)

phi = jnp.exp
phi_inverse = jnp.log
# phi = jax.nn.softplus
# phi_inverse = lambda x: jnp.log(jnp.exp(x) - 1)

recording_time = spikes_tsgroup.time_support
n_bins = int(sim_time / binsize)
tot_time = jnp.linspace(recording_time.start[0], recording_time.end[-1], n_bins)

L = 1  # latents
P_base = 80  # frequencies (sin and cos each)
P = P_base * 2
P_vals = jnp.repeat(jnp.arange(1, P_base + 1), 2)

n_chunks = 600 # 1 seconds each
lat_w_len = recording_time.tot_length() / n_chunks

P_tot = P*n_chunks
kappa = 200
decay = jnp.exp(-P_vals / kappa)

basis_fn_eta = lambda x: lglm.FourierEval(lat_w_len, P)(x) * decay
basis_fn_nu = lambda z, t: (basis_fn_eta(t)) @ z.T

X_spikes, y_spikes = preprocess_spikes(spikes_tsgroup, np.arange(n_neurons))
mean_rates = jnp.unique(y_spikes[1], return_counts=True)[1] / recording_time.tot_length()

# set up subsampling
nE = 375
E_range = np.arange(nE)
I_range = np.arange(nE, n_neurons)
sample_sizes_E = np.array([9, 60, 112, 165, 218, 270, 322, 375])
sample_sizes_I = np.array([3, 20, 38, 55, 72, 90, 108, 125])
sample_sizes = (sample_sizes_E + sample_sizes_I).astype(int)

np.random.seed(seed)
id_mapping = jnp.repeat(-1, n_neurons)
sampled_ids_E =  [jnp.sort(np.random.choice(E_range, ss, replace=False)) for ss in sample_sizes_E]
sampled_ids_I =  [jnp.sort(np.random.choice(I_range, ss, replace=False)) for ss in sample_sizes_I]
sampled_ids = [jnp.concatenate([ss_E, ss_I]) for ss_E, ss_I in zip(sampled_ids_E, sampled_ids_I)]

# WITHOUT LATENT
stepsize = [0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03]
tol = [1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-5]
scan_sizes = [1, 1, 1, 1, 1, 1, 1, 1]
reg_str = [1, 0.1, 0.1, 0.09, 0.05, 0.05, 0.05, 0.05]

roc_auc_ss = np.zeros(8)
pr_auc_ss = np.zeros(8)
pr_ss = []
rec_ss = []
params_ss = []

for i, ss in enumerate(sample_sizes):
    mapping = id_mapping.at[sampled_ids[i]].set(np.arange(ss))
    X_spikes_ss = create_X(X_spikes, mapping)
    y_spikes_ss = jnp.vstack((X_spikes_ss, np.arange(X_spikes_ss.shape[1])))
    mean_rates_ss = jnp.unique(y_spikes_ss[1], return_counts=True)[1] / recording_time.tot_length()
    sampled_conn = true_conn[np.ix_(sampled_ids[i], sampled_ids[i])]
    params, fpr, tpr, roc_auc, pr, rec, pr_auc = model_fit(X_spikes_ss, y_spikes_ss, ss, sampled_conn,
                                                           reg_str=reg_str[i], stepsize=0.03, scan_size=1,
                                                           maxiter=400, tol=tol[i])

    params_ss.append(params)
    pr_ss.append(pr)
    rec_ss.append(rec)
    roc_auc_ss[i] = roc_auc
    pr_auc_ss[i] = pr_auc

    print(f"fit {i+1}/{sample_sizes.size}, {ss} neurons")


# WITH LATENT
# reg_str = []
# stepsize = []
# tol = []
# scan_sizes = []
#
# roc_auc_ss_lat = np.zeros(8)
# pr_auc_ss_lat = np.zeros(8)
# latent_ss = np.zeros((8,L,P))
# loadings_ss = []
# fpr_ss_lat = []
# tpr_ss_lat = []
# filters_ss_lat = []
#
# for i, ss in enumerate(sample_sizes):
#     mapping = id_mapping.at[sampled_ids[i]].set(np.arange(ss))
#     X_train = create_X(X_spikes, mapping)
#     y_train = jnp.vstack((X_train, np.arange(X_train.shape[1])))
#     sampled_conn = true_conn[np.ix_(sampled_ids[i], sampled_ids[i])]
#
#     fit_time, filters, latent, loadings, fpr, tpr, roc_auc, pr_auc = model_fit_lat(
#         X_train, y_train, sampled_conn, reg_str[i], stepsize=stepsize[i],
#         maxiter=700, tol=tol[i], scan_size=scan_sizes[i], init_params=None
#     )
#     filters_ss_lat.append(filters)
#     fpr_ss_lat.append(fpr)
#     tpr_ss_lat.append(tpr)
#     loadings_ss.append(loadings)
#     roc_auc_ss_lat[i] = roc_auc
#     pr_auc_ss_lat[i] = pr_auc
#     latent_ss[i] = latent
#
#     print(f"fit {i + 1}/{sample_sizes.size}, {ss} neurons, auc {roc_auc}")

results = {
        "roc_auc_ss": roc_auc_ss, # array (8,)
        "pr_auc_ss": pr_auc_ss, # array (8,)
        "pr_ss": pr_ss, # list (8,) inhomogeneous
        "rec_ss": rec_ss, # list (8,) inhomogeneous
        "params_ss": params_ss, # list (8,) inhomogeneous
        # "roc_auc_ss_lat": roc_auc_ss_lat, # array (8,)
        # "pr_auc_ss_lat": pr_auc_ss_lat, # array (8,)
        # "fpr_ss_lat": fpr_ss_lat, # list (8,) inhomogeneous
        # "tpr_ss_lat": tpr_ss_lat, # list (8,) inhomogeneous
        # "filters_ss_lat": filters_ss_lat, # list (8,) inhomogeneous
        # "latent_ss": latent_ss, # array (8, 1, P_tot)
        # "loadings_ss": loadings_ss, # list (8,) inhomogeneous
        "seed": seed, # int
        "sample_sizes": sample_sizes, # array (8,)
        "samples_ids": sampled_ids, # list (8,) inhomogeneous
}

with open(f"/mnt/home/amedvedeva/ceph/500LIFn_subsampling_results_{seed}_nolat.pkl", "wb") as f:
    pickle.dump(results, f)

print("Script terminated.")