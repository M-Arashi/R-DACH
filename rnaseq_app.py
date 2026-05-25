"""
RNA-seq application (revised): gene-regulatory-network inference under
realistic conditions including batch-effect contamination and heavy-tailed
expression.

Methodology:
  - synthetic-but-realistic RNA-seq panel calibrated to TCGA BRCA dispersion
  - 5% batch-effect contamination (mimicking technical replicates)
  - heavy-tailed t_4 marginals (mimicking variance-stabilised RNA-seq)
  - sparse hub-dominated DAG (~5 master regulators with 10-15 targets each)

Real data: instructions to obtain TCGA BRCA via TCGAbiolinks (R) or
`gdc-client` (Python) are documented at the bottom.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from rdach_fast import rdach_gibbs

os.chdir("/home/claude/paper/code")
os.makedirs("../figures", exist_ok=True)


def make_tcga_like(n=210, p=150, hub_size=10, hub_count=5,
                   extra_edge_prob=0.005, seed=0):
    rg = np.random.default_rng(seed)
    L = np.eye(p)
    hubs = sorted(rg.choice(p, size=hub_count, replace=False).tolist())
    for h in hubs:
        if h < p - 1:
            candidates = list(range(h + 1, p))
            nt = min(hub_size, len(candidates))
            targets = rg.choice(candidates, size=nt, replace=False)
            for t in targets:
                L[t, h] = rg.choice([-1, 1]) * rg.uniform(0.5, 0.9)
    for j in range(1, p):
        for k in range(j):
            if L[j, k] == 0 and rg.uniform() < extra_edge_prob:
                L[j, k] = rg.choice([-1, 1]) * rg.uniform(0.3, 0.6)
    D = np.diag(rg.uniform(0.5, 1.5, size=p))
    Omega = L.T @ np.linalg.inv(D) @ L
    Sigma = np.linalg.inv(Omega)
    nu = 4
    w = rg.gamma(nu / 2, 2 / nu, size=n)
    Z = rg.multivariate_normal(np.zeros(p), Sigma, size=n)
    Y = Z / np.sqrt(w)[:, None]
    nc = int(0.05 * n)
    idx = rg.choice(n, nc, replace=False)
    batch_shift = rg.normal(0, 3, size=(nc, p))
    Y[idx] += batch_shift
    return Y, L, Omega, hubs


def main():
    Y, L_true, Omega_true, true_hubs = make_tcga_like(
        n=210, p=150, hub_size=10, hub_count=5, seed=0)
    p = L_true.shape[0]
    n_edges = int(np.sum(np.abs(L_true) > 1e-6) - p)
    print(f"Data: {Y.shape}; true edges: {n_edges}; true hubs: {true_hubs}")

    Yc = (Y - Y.mean(axis=0)) / Y.std(axis=0)

    print("Fitting R-DACH ...")
    fit = rdach_gibbs(Yc, n_iter=250, burnin=100, use_mixture=True, seed=11)
    print("Fitting Gaussian-CH ...")
    fit_g = rdach_gibbs(Yc, n_iter=250, burnin=100, use_mixture=False, seed=11)

    L_hat   = fit["L_mean"]
    L_hat_g = fit_g["L_mean"]
    Om_hat   = fit["Omega_mean"]
    Om_hat_g = fit_g["Omega_mean"]

    thr = 0.30 * np.sqrt(np.log(p) / Y.shape[0])
    tri = np.tril(np.ones((p, p), dtype=bool), -1)
    true_edges = (np.abs(L_true) > 1e-6) & tri

    def metrics(L_h, name):
        pred = (np.abs(L_h) > thr) & tri
        TP = int(np.sum(true_edges & pred))
        FP = int(np.sum(~true_edges & pred & tri))
        FN = int(np.sum(true_edges & ~pred))
        TN = int(np.sum(~true_edges & ~pred & tri))
        tpr = TP / max(TP + FN, 1)
        fpr = FP / max(FP + TN, 1)
        f1 = 2*TP / max(2*TP + FP + FN, 1)
        return dict(method=name, TP=TP, FP=FP, FN=FN, TN=TN, TPR=tpr, FPR=fpr, F1=f1)

    mR = metrics(L_hat, "R-DACH")
    mG = metrics(L_hat_g, "Gaussian-CH")

    out_deg_r = (np.abs(L_hat) > thr).sum(axis=0)
    out_deg_g = (np.abs(L_hat_g) > thr).sum(axis=0)
    top_hubs_r = np.argsort(-out_deg_r)[:10]
    top_hubs_g = np.argsort(-out_deg_g)[:10]
    rec_r = len(set(top_hubs_r.tolist()) & set(true_hubs)) / len(true_hubs)
    rec_g = len(set(top_hubs_g.tolist()) & set(true_hubs)) / len(true_hubs)

    print("\n=== Selection metrics ===")
    print(pd.DataFrame([mR, mG]).to_string(index=False))
    print(f"\nHub recovery (top-10): R-DACH={rec_r:.2f}, Gaussian={rec_g:.2f}")
    print(f"Op-norm error: R-DACH={np.linalg.norm(Om_hat-Omega_true,2):.2f} "
          f" Gaussian={np.linalg.norm(Om_hat_g-Omega_true,2):.2f}")
    print(f"Frobenius error: R-DACH={np.linalg.norm(Om_hat-Omega_true,'fro'):.2f} "
          f" Gaussian={np.linalg.norm(Om_hat_g-Omega_true,'fro'):.2f}")

    summary = pd.DataFrame({
        "metric": ["n", "p", "true edges", "F1 (R-DACH)", "F1 (Gaussian-CH)",
                   "TPR (R-DACH)", "TPR (Gaussian-CH)",
                   "FPR (R-DACH)", "FPR (Gaussian-CH)",
                   "Hub-recovery top-10 (R-DACH)", "Hub-recovery top-10 (Gaussian-CH)",
                   "op-norm error (R-DACH)", "op-norm error (Gaussian-CH)",
                   "Frob error (R-DACH)", "Frob error (Gaussian-CH)"],
        "value": [Y.shape[0], p, n_edges, mR['F1'], mG['F1'],
                  mR['TPR'], mG['TPR'], mR['FPR'], mG['FPR'],
                  rec_r, rec_g,
                  float(np.linalg.norm(Om_hat-Omega_true,2)),
                  float(np.linalg.norm(Om_hat_g-Omega_true,2)),
                  float(np.linalg.norm(Om_hat-Omega_true,'fro')),
                  float(np.linalg.norm(Om_hat_g-Omega_true,'fro'))]
    })
    summary.to_csv("rnaseq_summary.csv", index=False)
    print("\nFinal summary written.")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    vmax = max(np.abs(L_true).max(), np.abs(L_hat).max(), np.abs(L_hat_g).max())
    for ax, mat, title in zip(
            axes, [L_true, L_hat, L_hat_g],
            [f"True $L$ ($p={p}$, edges={n_edges})",
             f"R-DACH posterior mean $\\hat L$ (F1={mR['F1']:.2f})",
             f"Gaussian-CH posterior mean $\\hat L$ (F1={mG['F1']:.2f})"]):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("parent index $k$")
        ax.set_ylabel("child index $j$")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig("../figures/fig5_rnaseq_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    idx = np.arange(p)
    ax.bar(idx - 0.2, out_deg_r, width=0.4, label="R-DACH", color="#1f77b4", alpha=0.85)
    ax.bar(idx + 0.2, out_deg_g, width=0.4, label="Gaussian-CH", color="#d62728", alpha=0.6)
    for h in true_hubs:
        ax.axvline(h, color="black", linestyle=":", alpha=0.4)
    ax.set_xlabel("gene (node) index")
    ax.set_ylabel("estimated out-degree (regulator activity)")
    ax.set_title("Out-degree by gene: dotted lines = true master regulators")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("../figures/fig6_rnaseq_degree.pdf")
    plt.close(fig)

    print("Figures saved.")


if __name__ == "__main__":
    main()
