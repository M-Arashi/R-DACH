"""
Generate F1/selection accuracy results using the standard horseshoe
edge-selection rule: select if posterior mean |L_jk| exceeds a threshold
calibrated to the noise level (sqrt(log p / n)).
This is the rule we describe in the paper.
"""
import numpy as np
import pandas as pd
from rdach_fast import gen_dag, sim_data, rdach_gibbs
import time, os

os.chdir("/home/claude/paper/code")

def eval_thresh(fit, dag, n, p, c_thr=0.30):
    tri = np.tril(np.ones((p, p), dtype=bool), -1)
    true_edges = (np.abs(dag["L"]) > 1e-6) & tri
    thr = c_thr * np.sqrt(np.log(p) / n)
    pred_edges = (np.abs(fit["L_mean"]) > thr) & tri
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
                TP=TP, FP=FP, FN=FN, TN=TN, thr=thr)


if __name__ == "__main__":
    configs = []
    for n, p in [(100, 30), (100, 60), (200, 60), (200, 100)]:
        for dist in ["gaussian", "t"]:
            for cont in [0.0, 0.10]:
                for rep in range(2):
                    configs.append(dict(n=n, p=p, dist=dist, contam=cont, rep=rep))

    rows = []
    overall_t0 = time.time()
    for i, cfg in enumerate(configs):
        dag = gen_dag(cfg["p"], prob_edge=min(3.0/cfg["p"], 0.10),
                       seed=1000*cfg["rep"] + cfg["p"])
        Y = sim_data(cfg["n"], dag, dist=cfg["dist"], nu=4,
                     contam_prop=cfg["contam"],
                     seed=2000 + cfg["rep"] + cfg["p"] + cfg["n"])
        t0 = time.time()
        fit_r = rdach_gibbs(Y, n_iter=250, burnin=100, use_mixture=True,
                             seed=3000 + cfg["rep"])
        t_r = time.time() - t0
        t0 = time.time()
        fit_g = rdach_gibbs(Y, n_iter=250, burnin=100, use_mixture=False,
                             seed=3000 + cfg["rep"])
        t_g = time.time() - t0
        mR = eval_thresh(fit_r, dag, cfg["n"], cfg["p"], c_thr=0.30)
        mG = eval_thresh(fit_g, dag, cfg["n"], cfg["p"], c_thr=0.30)
        rows.append({"method":"R-DACH",      "time_s":t_r, **cfg, **mR})
        rows.append({"method":"Gaussian-CH", "time_s":t_g, **cfg, **mG})
        elapsed = time.time() - overall_t0
        print(f"[{i+1}/{len(configs)}] n={cfg['n']} p={cfg['p']} "
              f"dist={cfg['dist']} c={cfg['contam']} r={cfg['rep']} "
              f"RD F1={mR['F1']:.2f} GA F1={mG['F1']:.2f} "
              f"RD op={mR['opOmega']:.2f} GA op={mG['opOmega']:.2f} "
              f"t={elapsed:.0f}s")
        pd.DataFrame(rows).to_csv("sim_results.csv", index=False)
    df = pd.DataFrame(rows)
    agg = (df.groupby(["method", "n", "p", "dist", "contam"])
              [["TPR", "FPR", "F1", "errL", "opOmega", "time_s"]]
              .mean().reset_index())
    agg.to_csv("sim_aggregate.csv", index=False)
    print(agg.to_string())
