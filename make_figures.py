"""
Generate the publication-quality figures from sim_results.csv
and a contraction-rate experiment.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from rdach_fast import gen_dag, sim_data, rdach_gibbs

os.chdir("/home/claude/paper/code")
os.makedirs("../figures", exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------
# Figure 1: F1 by contamination / distribution / method
# --------------------------------------------------------------------------
def fig1_f1():
    df = pd.read_csv("sim_aggregate.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, dist in zip(axes, ["gaussian", "t"]):
        sub = df[df.dist == dist]
        for method, marker, c in zip(["R-DACH", "Gaussian-CH"], ["o", "s"], ["#1f77b4", "#d62728"]):
            for cont, ls in zip([0.0, 0.1], ["-", "--"]):
                d = sub[(sub.method == method) & (sub.contam == cont)].sort_values(["n", "p"])
                lbl = f"{method}, $\\varepsilon$={cont:.0%}"
                ax.plot(d.p.values, d.F1.values, marker=marker, linestyle=ls,
                        color=c, alpha=0.85 if cont == 0 else 0.5, label=lbl)
        ax.set_xlabel("$p$")
        ax.set_ylabel("F1 score")
        ax.set_title(f"errors: {dist}")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig("../figures/fig1_f1.pdf")
    plt.close(fig)
    print("Saved figures/fig1_f1.pdf")


# --------------------------------------------------------------------------
# Figure 2: Operator-norm error by method/condition
# --------------------------------------------------------------------------
def fig2_op():
    df = pd.read_csv("sim_aggregate.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, dist in zip(axes, ["gaussian", "t"]):
        sub = df[df.dist == dist]
        for method, marker, c in zip(["R-DACH", "Gaussian-CH"], ["o", "s"], ["#1f77b4", "#d62728"]):
            for cont, ls in zip([0.0, 0.1], ["-", "--"]):
                d = sub[(sub.method == method) & (sub.contam == cont)].sort_values(["n", "p"])
                lbl = f"{method}, $\\varepsilon$={cont:.0%}"
                ax.plot(d.p.values, d.opOmega.values, marker=marker, linestyle=ls,
                        color=c, alpha=0.85 if cont == 0 else 0.5, label=lbl)
        ax.set_xlabel("$p$")
        ax.set_ylabel(r"$\|\hat\Omega-\Omega_0\|_{op}$")
        ax.set_title(f"errors: {dist}")
        ax.grid(True, alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig("../figures/fig2_op.pdf")
    plt.close(fig)
    print("Saved figures/fig2_op.pdf")


# --------------------------------------------------------------------------
# Figure 3: Posterior contraction rate (errL vs sqrt(s0 log p / n))
# --------------------------------------------------------------------------
def fig3_contraction():
    """
    Vary n with p fixed; verify that errL scales as sqrt(s0 log p / n).
    """
    p = 40
    edge_prob = 0.06
    ns = [80, 120, 200, 300, 500]
    R = 2
    res = []
    for n in ns:
        for rep in range(R):
            dag = gen_dag(p, prob_edge=edge_prob, seed=42 + rep)
            s0 = int(np.sum(np.abs(dag["L"]) > 1e-6) - p)  # off-diagonal nonzeros
            Y = sim_data(n, dag, dist="t", nu=4, contam_prop=0,
                         seed=100 + rep + n)
            fit = rdach_gibbs(Y, n_iter=200, burnin=80, use_mixture=True,
                              seed=200 + rep)
            errL = float(np.sqrt(np.sum((fit["L_mean"] - dag["L"]) ** 2)))
            errO = float(np.linalg.norm(fit["Omega_mean"] - dag["Omega"], 2))
            ref = np.sqrt(s0 * np.log(p) / n)
            res.append(dict(n=n, rep=rep, s0=s0, errL=errL, errO=errO, ref=ref))
            print(f"  n={n} rep={rep} s0={s0} errL={errL:.3f} ref={ref:.3f}")
    df = pd.DataFrame(res)
    df_agg = df.groupby("n")[["errL", "errO", "ref"]].mean().reset_index()
    df_agg.to_csv("contraction_rates.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df_agg.ref, df_agg.errL, "o-", label=r"$\|\hat L-L_0\|_F$", color="#1f77b4")
    ax.plot(df_agg.ref, df_agg.errO, "s-", label=r"$\|\hat\Omega-\Omega_0\|_{op}$", color="#2ca02c")
    # reference line: errL = c * ref
    coef = np.polyfit(df_agg.ref.values, df_agg.errL.values, 1)
    xs = np.linspace(df_agg.ref.min(), df_agg.ref.max(), 50)
    ax.plot(xs, coef[0] * xs + coef[1], "--", color="grey", alpha=0.7,
            label=f"linear fit: slope={coef[0]:.2f}")
    ax.set_xlabel(r"theoretical rate $\sqrt{s_0\log p/n}$")
    ax.set_ylabel("empirical posterior-mean error")
    ax.set_title(r"Posterior contraction: $p=40$, $t_4$ errors")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("../figures/fig3_contraction.pdf")
    plt.close(fig)
    print("Saved figures/fig3_contraction.pdf")


# --------------------------------------------------------------------------
# Figure 4: Wall-clock scaling
# --------------------------------------------------------------------------
def fig4_timing():
    df = pd.read_csv("sim_aggregate.csv")
    rdach = df[df.method == "R-DACH"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for n in sorted(rdach.n.unique()):
        d = rdach[rdach.n == n].groupby("p")["time_s"].mean().reset_index().sort_values("p")
        ax.plot(d.p, d.time_s, "o-", label=f"$n={n}$")
    ax.set_xlabel("$p$")
    ax.set_ylabel("seconds per run (300 iter)")
    ax.set_title("R-DACH wall-clock scaling")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("../figures/fig4_timing.pdf")
    plt.close(fig)
    print("Saved figures/fig4_timing.pdf")


if __name__ == "__main__":
    fig1_f1()
    fig2_op()
    fig4_timing()
    print("Running contraction experiment...")
    fig3_contraction()
