import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import argparse

from time import perf_counter
from datetime import date
import jax
import jax.numpy as jnp
import numpy as np
import networkx as nx
import pickle

import pynapple as nap

from poisson_point_process.regularizer_PP import GroupLasso
from poisson_point_process.basis import GenLaguerreEval, GenLaguerreInt, GenLaguerreProdIntegral, RaisedCosineLogEval
from poisson_point_process.poisson_process_glm import PopulationContinuousMC
from poisson_point_process.poisson_process_obs_model import MonteCarloApproximation

from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, f1_score

import sys

sys.path.append("/mnt/home/amedvedeva/ceph/scripts/latent_glm") ### change to your path
import lglm_models as lglm

jax.config.update("jax_enable_x64", True)
os.environ["JAX_PLATFORM_NAME"] = "gpu"

cpu = jax.devices("cpu")[0]
gpu = jax.devices("gpu")[0]

today = date.today().strftime("%m%d")

parser = argparse.ArgumentParser()
parser.add_argument("-s", "--RandomSeed", help="Provide random seed")
parser.add_argument("-k", "--Kappa", help="Provide smoothness constant")
parser.add_argument("-r", "--RegStrength", help="Provide regularizer strength")
parser.add_argument("-n", "--Subsample", help="Provide the number of neurons to subsample")
parser.add_argument("-l", "--LatentMode", help="Whether or not to use the latent model (binary)")
args = parser.parse_args()
seed = int(args.RandomSeed)
kappa = int(args.Kappa)
reg_str = float(args.RegStrength)
ss = int(args.Subsample)

latent_mod = bool(int(args.LatentMode))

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


def model_fit(X, y, ss, sampled_conn, reg_str,
              maxiter=500, stepsize=0.5, tol=1e-5, scan_size=50):
    mask = np.kron(np.eye(ss), np.ones(n_basis_funcs))

    t0 = perf_counter()
    obs_model_mc = MonteCarloApproximation(
        n_basis_funcs=n_basis_funcs,
        n_batches_scan=scan_size,
        history_window=history_window,
        control_var=True,
        int_function=int_fn,
        M_samples=int(5e5),
        eval_function=basis_fn,
    )

    model_mc = PopulationContinuousMC(
        solver_name="ProxStochasticAdamRoP",
        observation_model=obs_model_mc,
        recording_time=recording_time,
        inverse_link_function=phi,
        regularizer=GroupLasso(mask=mask),
        # regularizer="Lasso",
        regularizer_strength=reg_str,
        random_key=jax.random.PRNGKey(0),
        solver_kwargs={"stepsize": stepsize, "tol": tol, "maxiter": maxiter,
                       "atol_rop": 0.1, "accumulation_size": 20})

    model_mc.fit(X, y)
    fit_time = perf_counter() - t0
    print(f"fit in {model_mc.solver_state_.step} steps, loss {model_mc.solver_state_.f}, time {fit_time}")

    params = (model_mc.coef_, model_mc.intercept_)

    sparsity = (params[0].reshape(ss, -1, ss).sum(1)==0).sum() / params[0].reshape(ss, -1, ss).sum(1).size
    print(f"connx set to 0: {sparsity}")

    weights, bias = params[0].reshape(ss, -1, ss), params[1]
    filters_raw = np.einsum("ikj,tk->ijt", weights, kernels)

    fpr, tpr, roc_auc, pr, rec, pr_auc = compute_roc_curve(sampled_conn.reshape(ss ** 2, -1),
                                                           filters_raw.reshape(ss **2, -1))

    print(f"ROC AUC: {roc_auc}, PR AUC: {pr_auc}")

    np.savez(f"/mnt/home/amedvedeva/ceph/{today}_params_{ss}n_rs{reg_str}.npz", **{
        "coef": params[0],
        "intercept": params[1],
        "reg_str": reg_str,
        "seed": seed,
        "sparsity": sparsity,
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc,
        "pt": pr,
        "rec": rec,
        "pr_auc": pr_auc,
        "train_loss": model_mc.solver_state_.f,
    })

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

    model_lat = lglm.JointLatentGLM(
        prior_params=prior_params,
        # inverse_link_function=phi,
        n_basis_funcs=n_basis_funcs,
        recording_time=recording_time,
        M_samples=int(5e5),
        history_window=history_window,
        glm_basis=basis_fn,
        latent_basis=basis_fn_nu,
        fourier_basis=basis_fn_eta,
        regularizer=GroupLasso(mask=mask),
        # regularizer="Lasso",
        regularizer_strength=reg_str,
        regularizer_strength_C=5,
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

    fpr_lat, tpr_lat, roc_auc_lat, pr_lat, rec_lat, pr_auc_lat = compute_roc_curve(sampled_conn.reshape(ss ** 2, -1),
                                                           filters_raw_lat.reshape(ss **2, -1))

    print(f"ROC AUC: {roc_auc_lat}, PR AUC: {pr_auc_lat}")

    np.savez(f"/mnt/home/amedvedeva/ceph/{today}_params_{ss}_k{kappa}_n_rs{reg_str}.npz", **{
        "coef": params[0],
        "intercept": params[1],
        "loadings": params[2],
        "z": params[3],
        "post_var": params[4],
        "kappa": kappa,
        "reg_str": reg_str,
        "seed": seed,
        "sparsity": sparsity,
        "fpr_lat": fpr_lat,
        "tpr_lat": tpr_lat,
        "roc_auc_lat": roc_auc_lat,
        "pt_lat": pr_lat,
        "rec_lat": rec_lat,
        "pr_auc_lat": pr_auc_lat,
        "train_loss": model_lat.solver_state_.f,
    })


print(f"MODEL CONFIGS:  \n"
      f"Subsample size: {ss} \n"
      f"Latent: {latent_mod} \n"
      f"Kappa: {kappa} \n"
      f"Reg strength: {reg_str} \n"
      f"Random Seed: {seed} \n")


graph = nx.read_graphml('/mnt/home/amedvedeva/ceph/LIF_simulator/graph0_1000_neur.graphml')  ### change to your path
true_conn = nx.adjacency_matrix(graph).todense()
true_conn = true_conn + np.eye(true_conn.shape[0])
spikes = pickle.load(open('/mnt/home/amedvedeva/ceph/LIF_simulator/spikes_1000_neur_delay_3ms_60s.pckl', 'rb'))
spikes_tsgroup = nap.TsGroup({n: np.array(spikes[n])/1000 for n in range(len(spikes))})

n_neurons = 1000
sim_time = 600
binsize = 0.0003

history_window = 0.006
window_size = int(history_window/binsize)
time = jnp.linspace(0,history_window,window_size)

n_basis_funcs = 5
int_fn = GenLaguerreInt(history_window, n_basis_funcs)
basis_fn = GenLaguerreEval(history_window, n_basis_funcs)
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

decay = jnp.exp(-P_vals / kappa)

basis_fn_eta = lambda x: lglm.FourierEval(lat_w_len, P)(x) * decay
basis_fn_nu = lambda z, t: (basis_fn_eta(t)) @ z.T


X_spikes, y_spikes = preprocess_spikes(spikes_tsgroup, np.arange(n_neurons))
mean_rates = jnp.unique(y_spikes[1], return_counts=True)[1] / recording_time.tot_length()

# select subsample
np.random.seed(seed)
n_range = np.arange(n_neurons)
id_mapping = jnp.repeat(-1, n_neurons)
sampled_ids = jnp.sort(np.random.choice(n_range, ss, replace=False))
mapping = id_mapping.at[sampled_ids].set(np.arange(ss))
X_spikes_ss = create_X(X_spikes, mapping)
y_spikes_ss = jnp.vstack((X_spikes_ss, np.arange(X_spikes_ss.shape[1])))
mean_rates_ss = jnp.unique(y_spikes_ss[1], return_counts=True)[1] / recording_time.tot_length()
sampled_conn = true_conn[np.ix_(sampled_ids, sampled_ids)]


if latent_mod:
    lat_model_fit(X_spikes_ss, y_spikes_ss, ss, sampled_conn, reg_str, stepsize=0.1, scan_size=50, maxiter=1000, tol=1e-6)

else:
    model_fit(X_spikes_ss, y_spikes_ss, ss, sampled_conn, reg_str, stepsize=0.1, scan_size=50, maxiter=200, tol=1e-6)


print("Script terminated.")