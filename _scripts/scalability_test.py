import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import jax
import numpy as np
import jax.numpy as jnp

import pynapple as nap

from time import perf_counter

import argparse

from poisson_point_process.basis import GenLaguerreEval
from poisson_point_process import simulate

from lglm import lglm_models as lglm

jax.config.update("jax_enable_x64", True)
os.environ["JAX_PLATFORM_NAME"] = "gpu"

cpu = jax.devices("cpu")[0]
gpu = jax.devices("gpu")[0]


def unpack_params(params, kernels, time, latent_basis):
    w, b, C, z = params[:4]
    weights = w.reshape(w.shape[1], -1, w.shape[1])

    filters_glm = jnp.einsum("ikj,tk->ijt", weights, kernels)
    latents_raw = latent_basis(z, time)
    latents_mapped_with_offset = latents_raw @ C.T + b[None,:]

    return filters_glm, latents_raw, latents_mapped_with_offset

parser = argparse.ArgumentParser()
parser.add_argument("-j", "--StepSizeJoint", help="Set initial step size for joint/v")
parser.add_argument("-a", "--StepSizeAlt", help="Set initial step size for alt")
parser.add_argument("-m", "--Mode", help="N (neurons), L (latents), P (frequencies)")
args = parser.parse_args()
stepsize_j = float(args.StepSizeJoint)
stepsize_a = float(args.StepSizeAlt)
mode = str(args.Mode)

print(f"MODE: {mode}")

######### SIMULATION PARAMS ##########
n_sc = 10
N_range = np.linspace(5,200,n_sc).astype(int)  # neurons
N = 20
L_range = np.linspace(2,10,n_sc).astype(int) # latents
L = 3
P_base_range = np.geomspace(20,2000,n_sc).astype(int) # frequencies (sin and cos each)
P_base = 25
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

# eta is the sin/cos basis - in: (t,), out: (t, P)
# nu is z^T eta(t) - in: ((L,P), t), out: (L,t)
lengthscale = 2
decay = jnp.exp(-P_vals / lengthscale)
basis_fn_eta = lambda x: lglm.FourierEval(T, P)(x) * decay
basis_fn_nu = lambda z, t: (basis_fn_eta(t)) @ z.T

# glm basis
history_window = 0.006
time_window = jnp.linspace(0, history_window, int(history_window/binsize))
J = 5
basis_fn_phi = GenLaguerreEval(history_window, J)
kernels = basis_fn_phi(-time_window)

M = int(3e5) # MC samples
n_batches_scan = 1 # points per scan
inverse_link_function = jnp.exp

## generate all datasets
np.random.seed(216)
datasets = {}
results = {}
fit_times = np.zeros((3,n_sc))
mse = np.zeros((3,n_sc))
N_spikes = np.zeros(n_sc)
for i in range(n_sc):
    if mode=="N":
        N = N_range[i]
    elif mode=="L":
        L = L_range[i]
    else:
        P_base = P_base_range[i]
        P = P_base * 2
        P_vals = jnp.repeat(jnp.arange(1, P_base + 1), 2)
        decay = jnp.exp(-P_vals / lengthscale)
        basis_fn_eta = lambda x: lglm.FourierEval(T, P)(x) * decay
        basis_fn_nu = lambda z, t: (basis_fn_eta(t)) @ z.T

    C_true = jnp.array(np.random.normal(0.15, 0.3, (N, L)))
    mu_z_true = 0.0
    sigma_z_true = 1.0
    z_true = jnp.array(np.random.normal(mu_z_true, sigma_z_true, (L, P)))

    b_true = jnp.array(np.random.normal(2., 0.5, N))
    bias_true = jnp.log(b_true)

    lat_true = basis_fn_nu(z_true, jnp.linspace(0, T, n_bins_tot))
    lam_posts = inverse_link_function(lat_true @ C_true.T + b_true[None, :]) * binsize
    spike_counts = jax.random.poisson(jax.random.PRNGKey(2), lam_posts)
    print(f" mean rates: {spike_counts.sum(0) / T}")

    spike_times, spike_ids = simulate.poisson_times(spike_counts[:n_bins_train], T_train, binsize)
    X_spikes = jnp.vstack((spike_times, spike_ids))
    y_spikes = jnp.vstack((X_spikes, jnp.arange(spike_times.size)))

    mean_rates = jnp.unique(y_spikes[1], return_counts=True)[1] / recording_time_train.tot_length()

    #test set
    spike_times, spike_ids = simulate.poisson_times(spike_counts[n_bins_train:], T_test, binsize)
    X_spikes_test = jnp.vstack((spike_times, spike_ids))
    y_spikes_test = jnp.vstack((X_spikes_test, jnp.arange(spike_times.size)))

    # datasets[i] = (X_spikes, y_spikes, mean_rates)
    N_spikes[i] = X_spikes.shape[1]
    datasets[f"{i}_X_spikes"] = X_spikes
    datasets[f"{i}_y_spikes"] = y_spikes
    datasets[f"{i}_X_spikes_test"] = X_spikes_test
    datasets[f"{i}_y_spikes_test"] = y_spikes_test

    # init params
    prior_params = (jnp.zeros((L, P)), jnp.ones((L, P)))
    var_params_init = (
        jnp.array(np.random.normal(0, 0.001, (L, P))),  # mu_z
        jnp.ones((L, P)) * -7,  # log_sigma_z
    )
    model_params_init = (
        jnp.zeros((N * J, N)),
        jnp.log(mean_rates),
        jnp.array(np.random.normal(0, 0.001, (N, L)))
    )
    latent_params_init = (jnp.array(np.random.normal(0, 0.001, (L, P))),)

    # full params tuple: (w, b, C, mu_z, log_sigma_z) - for variational inference
    params_init_vi = model_params_init + var_params_init
    # full params tuple: (w, b, C, z) - without variational inference
    params_init = model_params_init + latent_params_init

    # fit joint
    model_joint = lglm.JointLatentGLM(
        recording_time=recording_time_train,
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
        solver_kwargs={"stepsize": stepsize_j, "tol": 0.1, "maxiter": 400, "rtol_rop": 5e-1,
                       "accumulation_size": 20},
    )

    t0 = perf_counter()
    model_joint.init_and_run_solver(X_spikes, y_spikes, params_init)
    print(f"{i}: fit joint model, time: {perf_counter() - t0}, steps: {model_joint.solver_state_.step}")
    fit_times[0,i] = perf_counter() - t0
    loss_joint = model_joint.solver_state_.f
    params_joint = (
    model_joint.coef_, model_joint.intercept_, model_joint.loadings_, model_joint.latents_)

    # fit alternating
    model_alt = lglm.AlternatingLatentGLM(
        recording_time=recording_time_train,
        M_samples=M,
        history_window=history_window,
        glm_basis=basis_fn_phi,
        latent_basis=basis_fn_nu,
        fourier_basis=basis_fn_eta,
        random_key=jax.random.PRNGKey(1),
        solver_kwargs={"stepsize": stepsize_a, "tol": 0.1, "maxiter": 400, "rtol_rop": 5e-1,
                       "accumulation_size": 20},
    )

    t0 = perf_counter()

    params_alt = params_init
    state_alt = model_alt.init_solver(X_spikes, y_spikes, params_alt)
    loss_alt_m = np.zeros(400)
    loss_alt_z = np.zeros(400)

    prev_loss = np.inf
    for step in range(400):
        params_alt, state_alt = model_alt.update(params_alt, state_alt, X_spikes, y_spikes)
        loss_alt_m[step] = state_alt[0].f
        loss_alt_z[step] = state_alt[1].f
        if np.abs(prev_loss - loss_alt_z[step]) < 0.1:
            break
        else:
            prev_loss = loss_alt_z[step]
        if step % 10 == 0:
            print(f"Step {step}: loss m {loss_alt_m[step]}, loss z {loss_alt_z[step]}")

    # model_alt.init_and_run_solver(X_spikes, y_spikes, params_init)
    print(f"{i}: fit alternating model, time: {perf_counter() - t0}, steps: {model_alt.solver_state_[1].step}")
    fit_times[1,i] = perf_counter() - t0

    # VI
    model_elbo = lglm.ELBOLatentGLM(
        prior_params=prior_params,
        recording_time=recording_time_train,
        M_samples=M,
        history_window=history_window,
        glm_basis=basis_fn_phi,
        latent_basis=basis_fn_nu,
        fourier_basis=basis_fn_eta,
        solver_kwargs={"stepsize": stepsize_j, "tol": 0.1, "maxiter": 400, "rtol_rop": 5e-1,
                       "accumulation_size": 20},
    )

    t0 = perf_counter()
    model_elbo.init_and_run_solver(X_spikes, y_spikes, params_init_vi)
    print(f"{i}: fit VI model, time: {perf_counter() - t0}, steps: {model_elbo.solver_state_.step}")
    fit_times[2,i] = perf_counter() - t0
    loss_elbo = model_elbo.solver_state_.f
    params_elbo = (
    model_elbo.coef_, model_elbo.intercept_, model_elbo.loadings_, model_elbo.post_mean_, model_elbo.post_var_log_)

    # train lls
    train_ll = -1 * np.array(
        [
            model_joint.nll(X_spikes, y_spikes, params_joint, jax.random.PRNGKey(1)),
            model_joint.nll(X_spikes, y_spikes, params_alt, jax.random.PRNGKey(1)),
            model_joint.nll(X_spikes, y_spikes, params_elbo[:4], jax.random.PRNGKey(1)),
        ]
    )

    # RESULTS
    glm_filt_joint, lat_raw_joint, lat_joint = unpack_params(params_joint, kernels, time_train, basis_fn_nu)
    glm_filt_alt, lat_raw_alt, lat_alt = unpack_params(params_alt, kernels, time_train, basis_fn_nu)
    glm_filt_elbo, lat_raw_elbo, lat_elbo = unpack_params(params_elbo, kernels, time_train, basis_fn_nu)
    # gpfa only for now
    pred_rate_joint = inverse_link_function(lat_joint)
    pred_rate_alt = inverse_link_function(lat_alt)
    pred_rate_elbo = inverse_link_function(lat_elbo)

    mse[0,i] = np.mean((pred_rate_joint - lam_posts[:n_bins_train] / binsize) ** 2)
    mse[1, i] = np.mean((pred_rate_alt - lam_posts[:n_bins_train] / binsize) ** 2)
    mse[2, i] = np.mean((pred_rate_elbo - lam_posts[:n_bins_train] / binsize) ** 2)

    #compute test_ll - THIS IS WRONG, REDO
    test_ll = np.zeros(3)

    # test_joint = lglm.JointLatentGLM(
    #     recording_time=recording_time_test,
    #     M_samples=int(1e6),
    #     history_window=history_window,
    #     glm_basis=basis_fn_phi,
    #     latent_basis=basis_fn_nu,
    #     fourier_basis=basis_fn_eta,
    #     random_key=jax.random.PRNGKey(1),
    #     inverse_link_function=inverse_link_function,
    #     scan_size=n_batches_scan,
    #     solver_kwargs={"stepsize": 0.1}
    # )
    # test_joint.init_solver(X_spikes_test, y_spikes_test, params_init)
    # test_ll[0] =-1 *  test_joint.nll(X_spikes_test, y_spikes_test, params_joint, jax.random.PRNGKey(1))
    #
    # test_alt = lglm.AlternatingLatentGLM(
    #     recording_time=recording_time_test,
    #     M_samples=int(1e6),
    #     history_window=history_window,
    #     glm_basis=basis_fn_phi,
    #     latent_basis=basis_fn_nu,
    #     fourier_basis=basis_fn_eta,
    #     random_key=jax.random.PRNGKey(1),
    #     inverse_link_function=inverse_link_function,
    #     scan_size=n_batches_scan,
    #     solver_kwargs={"stepsize": 0.1}
    # )
    # test_alt.init_solver(X_spikes_test, y_spikes_test, params_init)
    # test_ll[1] =-1 *  test_alt.nll(X_spikes_test, y_spikes_test, params_alt, jax.random.PRNGKey(1))
    #
    # test_elbo = lglm.ELBOLatentGLM(
    #     prior_params=prior_params,
    #     recording_time=recording_time_test,
    #     M_samples=int(1e6),
    #     history_window=history_window,
    #     glm_basis=basis_fn_phi,
    #     latent_basis=basis_fn_nu,
    #     fourier_basis=basis_fn_eta,
    #     random_key=jax.random.PRNGKey(1),
    #     inverse_link_function=inverse_link_function,
    #     scan_size=n_batches_scan,
    #     solver_kwargs={"stepsize": 0.1}
    # )
    # test_elbo.init_solver(X_spikes_test, y_spikes_test, params_init_vi)
    # test_ll[2] =-1 *  test_elbo.nll(X_spikes_test, y_spikes_test, params_elbo, jax.random.PRNGKey(1))


    results[f"{i}_joint_p1"] = params_joint[0]
    results[f"{i}_joint_p2"] = params_joint[1]
    results[f"{i}_joint_p3"] = params_joint[2]
    results[f"{i}_joint_p4"] = params_joint[3]
    results[f"{i}_alt_p1"] = params_alt[0]
    results[f"{i}_alt_p2"] = params_alt[1]
    results[f"{i}_alt_p3"] = params_alt[2]
    results[f"{i}_alt_p4"] = params_alt[3]
    results[f"{i}_alt_loss"] = np.array([loss_alt_m, loss_alt_z])
    results[f"{i}_vi_p1"] = params_elbo[0]
    results[f"{i}_vi_p2"] = params_elbo[1]
    results[f"{i}_vi_p3"] = params_elbo[2]
    results[f"{i}_vi_p4"] = params_elbo[3]
    results[f"{i}_vi_p5"] = params_elbo[4]
    results[f"{i}_test_lls"] = test_ll
    results[f"{i}_train_lls"] = train_ll
    results["fit_times"] = fit_times
    results["mse"] = mse
    results["N_spikes"] = N_spikes


    np.savez(f"/mnt/home/amedvedeva/ceph/gpfa_sc_{mode}_res_400.npz", **results)
    np.savez(f"/mnt/home/amedvedeva/ceph/gpfa_sc_{mode}_data.npz", **datasets)
    print(f"FIT S={i}")

print("Script terminated.")
