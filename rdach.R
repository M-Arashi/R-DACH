###############################################################################
##  R-DACH: Robust DAG-Cholesky Horseshoe
##  Full reproducible code for simulation and RNA-seq application
##  Authors: S. Nazari, M. Arashi, A. Sadeghkhani
###############################################################################

suppressPackageStartupMessages({
  library(MASS)
  library(Matrix)
  library(mvtnorm)
  library(ggplot2)
  library(reshape2)
  library(igraph)
})

set.seed(20251115)

###############################################################################
## 1. Utility: random DAG generation in a topological order
###############################################################################

gen_dag <- function(p, prob_edge = 0.05, L_range = c(0.4, 0.9)) {
  L <- diag(p)
  for (j in 2:p) {
    for (k in 1:(j-1)) {
      if (runif(1) < prob_edge) {
        sign  <- sample(c(-1, 1), 1)
        magn  <- runif(1, L_range[1], L_range[2])
        L[j, k] <- sign * magn
      }
    }
  }
  D <- diag(runif(p, 0.5, 1.5))
  Omega <- t(L) %*% solve(D) %*% L
  Sigma <- solve(Omega)
  list(L = L, D = D, Omega = Omega, Sigma = Sigma)
}

###############################################################################
## 2. Data simulation under Gaussian or scale-mixture errors
###############################################################################

sim_data <- function(n, dag, dist = "gaussian", nu = 4, contam_prop = 0,
                     contam_scale = 5) {
  p <- nrow(dag$Sigma)
  Y <- matrix(0, n, p)
  if (dist == "gaussian") {
    Y <- mvrnorm(n, mu = rep(0, p), Sigma = dag$Sigma)
  } else if (dist == "t") {
    w <- rgamma(n, shape = nu/2, rate = nu/2)
    Z <- mvrnorm(n, mu = rep(0, p), Sigma = dag$Sigma)
    Y <- Z / sqrt(w)
  } else if (dist == "laplace") {
    w <- rexp(n, rate = 1)
    Z <- mvrnorm(n, mu = rep(0, p), Sigma = dag$Sigma)
    Y <- Z / sqrt(w)
  }
  if (contam_prop > 0) {
    n_contam <- round(contam_prop * n)
    idx <- sample(seq_len(n), n_contam)
    Y[idx, ] <- Y[idx, ] * contam_scale
  }
  Y
}

###############################################################################
## 3. R-DACH Gibbs sampler
###############################################################################

rdach_gibbs <- function(Y, n_iter = 1500, burnin = 500, nu = 4,
                        verbose = FALSE) {
  n <- nrow(Y); p <- ncol(Y)
  L <- diag(p)
  D <- rep(1, p)
  lam2 <- matrix(1, p, p)    # local scales squared
  eta  <- matrix(1, p, p)    # auxiliary
  tau2 <- 1; xi <- 1
  omg  <- rep(1, n)          # scale mixture latent

  alpha_d <- 1e-3; beta_d <- 1e-3
  L_store <- array(0, dim = c(n_iter - burnin, p, p))
  Omega_store <- array(0, dim = c(n_iter - burnin, p, p))
  edge_freq <- matrix(0, p, p)

  for (t in seq_len(n_iter)) {

    ## --- update L row by row, j = 2..p
    for (j in 2:p) {
      idx_k <- seq_len(j - 1)
      X <- Y[, idx_k, drop = FALSE]
      WX <- X * sqrt(omg)
      Lam_inv <- diag(1 / (tau2 * lam2[j, idx_k]), length(idx_k))
      M <- crossprod(WX) + Lam_inv
      Mchol <- chol(M + diag(1e-8, length(idx_k)))
      m <- colSums(omg * Y[, j] * X)
      mu_post <- -solve(M, m)
      z <- rnorm(length(idx_k))
      L_j <- mu_post + sqrt(D[j]) * backsolve(Mchol, z)
      L[j, idx_k] <- L_j

      ## --- update d_j
      r <- Y[, j] + X %*% L_j
      d_rate <- (beta_d + sum(omg * r^2)) / 2
      d_shape <- (n + alpha_d) / 2
      D[j] <- 1 / rgamma(1, shape = d_shape, rate = d_rate)

      ## --- update local scales and auxiliaries (horseshoe via IG)
      for (kk in idx_k) {
        lam2[j, kk] <- 1 / rgamma(1, shape = 1,
                                  rate = 1/eta[j, kk] + L[j, kk]^2 / (2 * tau2))
        eta[j, kk]  <- 1 / rgamma(1, shape = 1,
                                  rate = 1 + 1/lam2[j, kk])
      }
    }

    ## --- update tau2 and xi
    sumL2 <- sum(L[lower.tri(L)]^2 / lam2[lower.tri(lam2)])
    n_off <- p * (p - 1) / 2
    tau2 <- 1 / rgamma(1, shape = (n_off + 1) / 2,
                       rate = 1/xi + 0.5 * sumL2)
    xi <- 1 / rgamma(1, shape = 1, rate = 1 + 1/tau2)

    ## --- update mixing scales omega_i
    R <- Y %*% t(L)
    quad <- rowSums((R^2) %*% diag(1/D))
    omg <- rgamma(n, shape = (nu + p) / 2,
                  rate = (nu + quad) / 2)

    if (t > burnin) {
      s <- t - burnin
      L_store[s, , ] <- L
      Omega <- t(L) %*% diag(1/D) %*% L
      Omega_store[s, , ] <- Omega
      ## edge selection via horseshoe shrinkage factor
      kappa <- 1 / (1 + lam2 * tau2)
      edge_freq <- edge_freq + (kappa < 0.5)
    }
    if (verbose && t %% 200 == 0) cat("iter", t, "\n")
  }

  list(
    L_mean   = apply(L_store, c(2, 3), mean),
    Omega_mean = apply(Omega_store, c(2, 3), mean),
    edge_prob = edge_freq / (n_iter - burnin),
    L_store = L_store
  )
}

###############################################################################
## 4. Baseline competitor: Gaussian-only Cholesky horseshoe (no mixture)
###############################################################################

rdach_gaussian <- function(Y, n_iter = 1500, burnin = 500) {
  ## same as rdach_gibbs but with omg fixed to 1
  n <- nrow(Y); p <- ncol(Y)
  L <- diag(p); D <- rep(1, p)
  lam2 <- matrix(1, p, p); eta <- matrix(1, p, p)
  tau2 <- 1; xi <- 1
  alpha_d <- 1e-3; beta_d <- 1e-3
  L_store <- array(0, dim = c(n_iter - burnin, p, p))
  Omega_store <- array(0, dim = c(n_iter - burnin, p, p))
  edge_freq <- matrix(0, p, p)

  for (t in seq_len(n_iter)) {
    for (j in 2:p) {
      idx_k <- seq_len(j - 1)
      X <- Y[, idx_k, drop = FALSE]
      Lam_inv <- diag(1 / (tau2 * lam2[j, idx_k]), length(idx_k))
      M <- crossprod(X) + Lam_inv
      Mchol <- chol(M + diag(1e-8, length(idx_k)))
      m <- colSums(Y[, j] * X)
      mu_post <- -solve(M, m)
      z <- rnorm(length(idx_k))
      L_j <- mu_post + sqrt(D[j]) * backsolve(Mchol, z)
      L[j, idx_k] <- L_j
      r <- Y[, j] + X %*% L_j
      d_rate <- (beta_d + sum(r^2)) / 2
      d_shape <- (n + alpha_d) / 2
      D[j] <- 1 / rgamma(1, shape = d_shape, rate = d_rate)
      for (kk in idx_k) {
        lam2[j, kk] <- 1 / rgamma(1, shape = 1,
                                  rate = 1/eta[j, kk] + L[j, kk]^2 / (2 * tau2))
        eta[j, kk]  <- 1 / rgamma(1, shape = 1,
                                  rate = 1 + 1/lam2[j, kk])
      }
    }
    sumL2 <- sum(L[lower.tri(L)]^2 / lam2[lower.tri(lam2)])
    n_off <- p * (p - 1) / 2
    tau2 <- 1 / rgamma(1, shape = (n_off + 1) / 2,
                       rate = 1/xi + 0.5 * sumL2)
    xi <- 1 / rgamma(1, shape = 1, rate = 1 + 1/tau2)

    if (t > burnin) {
      s <- t - burnin
      L_store[s, , ] <- L
      Omega <- t(L) %*% diag(1/D) %*% L
      Omega_store[s, , ] <- Omega
      kappa <- 1 / (1 + lam2 * tau2)
      edge_freq <- edge_freq + (kappa < 0.5)
    }
  }
  list(L_mean = apply(L_store, c(2, 3), mean),
       Omega_mean = apply(Omega_store, c(2, 3), mean),
       edge_prob = edge_freq / (n_iter - burnin))
}

###############################################################################
## 5. Evaluation metrics
###############################################################################

eval_metrics <- function(fit, dag) {
  true_edges <- (abs(dag$L) > 1e-6) & lower.tri(dag$L)
  pred_edges <- (fit$edge_prob > 0.5) & lower.tri(fit$edge_prob)
  TP <- sum(true_edges & pred_edges)
  FP <- sum(!true_edges & pred_edges)
  FN <- sum(true_edges & !pred_edges)
  TN <- sum(!true_edges & !pred_edges & lower.tri(dag$L))
  tpr <- TP / max(TP + FN, 1)
  fpr <- FP / max(FP + TN, 1)
  f1  <- 2 * TP / max(2*TP + FP + FN, 1)
  err_L <- sqrt(sum((fit$L_mean - dag$L)^2))
  err_O <- sqrt(sum((fit$Omega_mean - dag$Omega)^2))
  op_O  <- max(svd(fit$Omega_mean - dag$Omega)$d)
  list(TPR = tpr, FPR = fpr, F1 = f1, errL = err_L, errOmega = err_O, opOmega = op_O)
}

###############################################################################
## 6. Simulation experiments
###############################################################################

run_simulation <- function() {
  configs <- expand.grid(
    n = c(100, 200),
    p = c(30, 60, 100),
    dist = c("gaussian", "t"),
    contam = c(0, 0.10),
    rep = 1:3
  )
  results <- list()
  for (i in seq_len(nrow(configs))) {
    cfg <- configs[i, ]
    dag <- gen_dag(cfg$p, prob_edge = min(3/cfg$p, 0.10))
    Y   <- sim_data(cfg$n, dag, dist = as.character(cfg$dist),
                    nu = 4, contam_prop = cfg$contam)
    t0  <- Sys.time()
    fit <- rdach_gibbs(Y, n_iter = 800, burnin = 300, nu = 4)
    elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    fit_g <- rdach_gaussian(Y, n_iter = 800, burnin = 300)

    m  <- eval_metrics(fit,   dag)
    mg <- eval_metrics(fit_g, dag)

    results[[i]] <- data.frame(
      n = cfg$n, p = cfg$p, dist = cfg$dist, contam = cfg$contam, rep = cfg$rep,
      method = c("R-DACH", "Gaussian-CH"),
      TPR = c(m$TPR, mg$TPR),
      FPR = c(m$FPR, mg$FPR),
      F1  = c(m$F1,  mg$F1),
      errL = c(m$errL, mg$errL),
      opOmega = c(m$opOmega, mg$opOmega),
      time_s = c(elapsed, NA)
    )
    cat(sprintf("Done %d/%d (n=%d, p=%d, dist=%s, c=%.2f, rep=%d)  RDACH F1=%.2f  Gauss F1=%.2f  t=%.1fs\n",
                i, nrow(configs), cfg$n, cfg$p, cfg$dist, cfg$contam, cfg$rep,
                m$F1, mg$F1, elapsed))
  }
  do.call(rbind, results)
}

###############################################################################
## 7. Run and save
###############################################################################

cat("Running simulation experiments...\n")
sim_results <- run_simulation()
write.csv(sim_results, "sim_results.csv", row.names = FALSE)

## ---- aggregate for the paper
agg <- aggregate(cbind(TPR, FPR, F1, errL, opOmega) ~ method + n + p + dist + contam,
                 data = sim_results, mean)
write.csv(agg, "sim_aggregate.csv", row.names = FALSE)

cat("\nAggregate results:\n")
print(agg)
