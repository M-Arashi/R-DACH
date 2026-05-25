"""
Faster simulation runner.
- vectorise horseshoe local-scale updates
- fewer reps but maintain trends
- write partial results progressively
"""
import numpy as np
import pandas as pd
from scipy import linalg
import time, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20251115)


def gen_dag(p, prob_edge=0.05, L_range=(0.4, 0.9), seed=None):
    rg = np.random.default_rng(seed) if seed is not None else rng
    L = np.eye(p)
    for j in range(1, p):
        for k in range(j):
            if rg.uniform() < prob_edge:
                sign = rg.choice([-1.0, 1.0])
                mag = rg.uniform(L_range[0], L_range[1])
                L[j, k] = sign * mag
    D = np.diag(rg.uniform(0.5, 1.5, size=p))
    Dinv = np.linalg.inv(D)
    Omega = L.T @ Dinv @ L
    Sigma = np.linalg.inv(Omega)
    return dict(L=L, D=D, Omega=Omega, Sigma=Sigma)


def sim_data(n, dag, dist="gaussian", nu=4, contam_prop=0.0, contam_scale=5.0, seed=None):
    rg = np.random.default_rng(seed) if seed is not None else rng
    p = dag["Sigma"].shape[0]
    Z = rg.multivariate_normal(np.zeros(p), dag["Sigma"], size=n)
    if dist == "gaussian":
        Y = Z
    elif dist == "t":
        w = rg.gamma(nu / 2, 2 / nu, size=n)
        Y = Z / np.sqrt(w)[:, None]
    elif dist == "laplace":
        w = rg.exponential(scale=1.0, size=n)
        Y = Z / np.sqrt(w)[:, None]
    if contam_prop > 0:
        nc = int(round(contam_prop * n))
        idx = rg.choice(n, nc, replace=False)
        Y[idx] = Y[idx] * contam_scale
    return Y


def rdach_gibbs(Y, n_iter=400, burnin=150, nu=4.0, use_mixture=True, seed=None):
    rg = np.random.default_rng(seed) if seed is not None else rng
    n, p = Y.shape
    L = np.eye(p)
    D = np.ones(p)
    lam2 = np.ones((p, p))
    eta  = np.ones((p, p))
    tau2 = 1.0; xi = 1.0
    omg  = np.ones(n)
    alpha_d, beta_d = 1e-3, 1e-3

    L_sum = np.zeros((p, p))
    Omega_sum = np.zeros((p, p))
    edge_freq = np.zeros((p, p))
    n_saved = 0

    for t in range(n_iter):
        for j in range(1, p):
            idx_k = np.arange(j)
            X = Y[:, idx_k]
            WX = X * omg[:, None]
            Lam_inv = np.diag(1.0 / (tau2 * lam2[j, idx_k]))
            M = X.T @ WX + Lam_inv + 1e-6 * np.eye(j)
            try:
                Mchol = linalg.cholesky(M, lower=False)
            except np.linalg.LinAlgError:
                M += 1e-3 * np.eye(j)
                Mchol = linalg.cholesky(M, lower=False)
            m = X.T @ (omg * Y[:, j])
            mu_post = -linalg.cho_solve((Mchol, False), m)
            z = rg.standard_normal(j)
            sample = mu_post + np.sqrt(D[j]) * linalg.solve_triangular(Mchol, z, lower=False)
            L[j, idx_k] = sample

            r = Y[:, j] + X @ sample
            d_rate = (beta_d + np.sum(omg * r**2)) / 2
            d_shape = (n + alpha_d) / 2
            D[j] = 1.0 / rg.gamma(d_shape, 1.0 / d_rate)

            # vectorised horseshoe local scale + aux
            l_jk = L[j, idx_k]
            rate_lam = 1.0 / eta[j, idx_k] + l_jk**2 / (2.0 * tau2)
            rate_lam = np.maximum(rate_lam, 1e-12)
            lam2[j, idx_k] = 1.0 / rg.gamma(1.0, 1.0 / rate_lam)
            rate_eta = 1.0 + 1.0 / lam2[j, idx_k]
            eta[j, idx_k]  = 1.0 / rg.gamma(1.0, 1.0 / rate_eta)

        tri_l = np.tril(np.ones_like(L), -1).astype(bool)
        sumL2 = np.sum(L[tri_l]**2 / np.clip(lam2[tri_l], 1e-12, None))
        n_off = p * (p - 1) / 2
        tau2 = 1.0 / rg.gamma((n_off + 1) / 2, 1.0 / (1.0/xi + 0.5*sumL2))
        xi   = 1.0 / rg.gamma(1.0, 1.0 / (1.0 + 1.0/tau2))

        if use_mixture:
            R = Y @ L.T
            quad = np.sum(R**2 / np.clip(D[None, :], 1e-12, None), axis=1)
            omg = rg.gamma((nu + p) / 2, 2.0 / (nu + quad))

        if t >= burnin:
            L_sum += L
            Omega_sum += L.T @ np.diag(1.0/D) @ L
            kappa = 1.0 / (1.0 + lam2 * tau2)
            edge_freq += (kappa < 0.5).astype(float)
            n_saved += 1

    return dict(L_mean=L_sum/n_saved,
                Omega_mean=Omega_sum/n_saved,
                edge_prob=edge_freq/n_saved)


def eval_metrics(fit, dag):
    p = dag["L"].shape[0]
    tri = np.tril(np.ones((p, p), dtype=bool), -1)
    true_edges = (np.abs(dag["L"]) > 1e-6) & tri
    pred_edges = (fit["edge_prob"] > 0.5) & tri
    TP = int(np.sum(true_edges & pred_edges))
    FP = int(np.sum(~true_edges & pred_edges & tri))
    FN = int(np.sum(true_edges & ~pred_edges))
    TN = int(np.sum(~true_edges & ~pred_edges & tri))
    tpr = TP / max(TP + FN, 1)
    fpr = FP / max(FP + TN, 1)
    f1 = 2*TP / max(2*TP + FP + FN, 1)
    errL = float(np.sqrt(np.sum((fit["L_mean"] - dag["L"])**2)))
    diff = fit["Omega_mean"] - dag["Omega"]
    op = float(np.linalg.norm(diff, 2))
    return dict(TPR=tpr, FPR=fpr, F1=f1, errL=errL, opOmega=op,
                TP=TP, FP=FP, FN=FN, TN=TN)


if __name__ == "__main__":
    os.chdir("/home/claude/paper/code")
    configs = []
    # smaller more focused experiment
    for n, p in [(100, 30), (100, 60), (200, 60), (200, 100)]:
        for dist in ["gaussian", "t"]:
            for cont in [0.0, 0.10]:
                for rep in range(2):
                    configs.append(dict(n=n, p=p, dist=dist,
                                        contam=cont, rep=rep))
    print(f"Total configs: {len(configs)}")
    rows = []
    overall_t0 = time.time()
    for i, cfg in enumerate(configs):
        dag = gen_dag(cfg["p"], prob_edge=min(3.0/cfg["p"], 0.10),
                       seed=1000*cfg["rep"] + cfg["p"])
        Y = sim_data(cfg["n"], dag, dist=cfg["dist"], nu=4,
                     contam_prop=cfg["contam"],
                     seed=2000 + cfg["rep"] + cfg["p"] + cfg["n"])
        t0 = time.time()
        fit_r = rdach_gibbs(Y, n_iter=300, burnin=120, use_mixture=True,
                             seed=3000 + cfg["rep"])
        t_r = time.time() - t0
        t0 = time.time()
        fit_g = rdach_gibbs(Y, n_iter=300, burnin=120, use_mixture=False,
                             seed=3000 + cfg["rep"])
        t_g = time.time() - t0
        mR = eval_metrics(fit_r, dag)
        mG = eval_metrics(fit_g, dag)
        rows.append({"method":"R-DACH",      "time_s":t_r, **cfg, **mR})
        rows.append({"method":"Gaussian-CH", "time_s":t_g, **cfg, **mG})
        elapsed = time.time() - overall_t0
        print(f"[{i+1}/{len(configs)}] n={cfg['n']} p={cfg['p']} "
              f"dist={cfg['dist']} c={cfg['contam']} r={cfg['rep']} "
              f"RD F1={mR['F1']:.2f} GA F1={mG['F1']:.2f} "
              f"t_R={t_r:.1f}s t_G={t_g:.1f}s tot={elapsed:.0f}s")
        # write progressively
        pd.DataFrame(rows).to_csv("sim_results.csv", index=False)
    df = pd.DataFrame(rows)
    agg = (df.groupby(["method", "n", "p", "dist", "contam"])
              [["TPR", "FPR", "F1", "errL", "opOmega", "time_s"]]
              .mean().reset_index())
    agg.to_csv("sim_aggregate.csv", index=False)
    print(agg.to_string())
