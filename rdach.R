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
        sgn  <- sample(c(-1, 1), 1)
        magn <- runif(1, L_range[1], L_range[2])
        L[j, k] <- sgn * magn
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
## 2b. Stable linear-solve helper
##     Given a SPD matrix M and rhs vector m, returns mu = M^{-1} m and the
##     Cholesky factor of M, using a jitter that scales with the diagonal
##     magnitude so that the conditioning is uniformly bounded.
###############################################################################

solve_chol <- function(M, m, jitter_rel = 1e-6) {
  d <- diag(M)
  jitter <- max(jitter_rel * mean(d), 1e-8)
  R <- tryCatch(chol(M + diag(jitter, nrow(M))),
                error = function(e) NULL)
  if (is.null(R)) {
    ## last-resort: keep doubling jitter until chol succeeds
    j <- jitter
    repeat {
      j <- j * 10
      R <- tryCatch(chol(M + diag(j, nrow(M))), error = function(e) NULL)
      if (!is.null(R) || j > 1) break
    }
    if (is.null(R)) stop("chol() failed even with large jitter")
  }
  mu <- backsolve(R, forwardsolve(t(R), m))
  list(mu = mu, R = R)
}

###############################################################################
## 3. R-DACH Gibbs sampler
###############################################################################

rdach_gibbs <- function(Y, n_iter = 1500, burnin = 500, nu = 4,
                        verbose = FALSE) {
  n <- nrow(Y); p <- ncol(Y)

  ## --- warm-start L from row-wise OLS so the horseshoe sees a signal
  L <- diag(p)
  D <- rep(1, p)
  for (j in 2:p) {
    idx_k <- seq_len(j - 1)
    X <- Y[, idx_k, drop = FALSE]
    fit_ols <- tryCatch(
      solve(crossprod(X) + diag(1e-2, length(idx_k)),
            crossprod(X, Y[, j])),
      error = function(e) rep(0, length(idx_k))
    )
    L[j, idx_k] <- -as.numeric(fit_ols)
    resid <- Y[, j] + X %*% L[j, idx_k]
    D[j]  <- max(mean(resid^2), 1e-3)
  }

  lam2 <- matrix(1, p, p)
  eta  <- matrix(1, p, p)
  tau2 <- 1; xi <- 1
  omg  <- rep(1, n)

  alpha_d <- 1e-3; beta_d <- 1e-3
  n_post  <- n_iter - burnin
  L_store     <- array(0, dim = c(n_post, p, p))
  Omega_store <- array(0, dim = c(n_post, p, p))
  edge_freq   <- matrix(0, p, p)

  for (t in seq_len(n_iter)) {

    ## --- update L row by row, j = 2..p
    for (j in 2:p) {
      idx_k   <- seq_len(j - 1)
      X       <- Y[, idx_k, drop = FALSE]
      sqrt_w  <- sqrt(omg)
      WX      <- X * sqrt_w
      lam_loc <- pmax(tau2 * lam2[j, idx_k], 1e-8)
      Lam_inv <- diag(1 / lam_loc, length(idx_k))
      M       <- crossprod(WX) + Lam_inv
      m       <- as.numeric(colSums(omg * Y[, j] * X))

      sc <- solve_chol(M, m)
      mu_post <- -sc$mu
      R       <- sc$R                       # chol of (M + jitter)

      z   <- rnorm(length(idx_k))
      L_j <- mu_post + sqrt(D[j]) * backsolve(R, z)
      L[j, idx_k] <- L_j

      ## --- update d_j
      r       <- Y[, j] + X %*% L_j
      d_rate  <- (beta_d + sum(omg * r^2)) / 2
      d_shape <- (n + alpha_d) / 2
      D[j]    <- 1 / rgamma(1, shape = d_shape, rate = max(d_rate, 1e-8))

      ## --- update local scales lam2 and auxiliaries eta (slice of horseshoe)
      for (kk in idx_k) {
        rate_lam <- 1/eta[j, kk] + L[j, kk]^2 / (2 * tau2)
        lam2[j, kk] <- 1 / rgamma(1, shape = 1, rate = max(rate_lam, 1e-8))
        lam2[j, kk] <- max(lam2[j, kk], 1e-8)
        rate_eta <- 1 + 1/lam2[j, kk]
        eta[j, kk]  <- 1 / rgamma(1, shape = 1, rate = max(rate_eta, 1e-8))
        eta[j, kk]  <- max(eta[j, kk], 1e-8)
      }
    }

    ## --- update tau2 and xi
    lt   <- lower.tri(L)
    sumL2 <- sum(L[lt]^2 / pmax(lam2[lt], 1e-8))
    n_off <- p * (p - 1) / 2
    tau2  <- 1 / rgamma(1, shape = (n_off + 1) / 2,
                        rate = max(1/xi + 0.5 * sumL2, 1e-8))
    tau2  <- max(tau2, 1e-8)
    xi    <- 1 / rgamma(1, shape = 1, rate = 1 + 1/tau2)
    xi    <- max(xi, 1e-8)

    ## --- update mixing scales omega_i (vectorised)
    R_mat <- Y %*% t(L)                      # n x p
    quad  <- as.numeric(R_mat^2 %*% (1/D))   # length n
    omg   <- rgamma(n, shape = (nu + p) / 2,
                    rate = pmax((nu + quad) / 2, 1e-8))
    omg   <- pmax(omg, 1e-6)                 # keep WX from blowing up

    if (t > burnin) {
      s <- t - burnin
      L_store[s, , ]    <- L
      Omega             <- t(L) %*% diag(1/D) %*% L
      Omega_store[s, , ] <- Omega
      ## edge selection: count posterior draws where |L_jk| exceeds a small
      ## threshold (Li-Craig-Bhadra 2019 convention).  edge_prob[j,k] is then
      ## the posterior probability that the entry is materially non-zero.
      edge_freq <- edge_freq + (abs(L) > 0.10)
    }
    if (verbose && t %% 200 == 0) cat("iter", t, "\n")
  }

  list(
    L_mean     = apply(L_store, c(2, 3), mean),
    Omega_mean = apply(Omega_store, c(2, 3), mean),
    edge_prob  = edge_freq / n_post,
    L_store    = L_store
  )
}

###############################################################################
## 4. Baseline competitor: Gaussian-only Cholesky horseshoe (no mixture)
###############################################################################

rdach_gaussian <- function(Y, n_iter = 1500, burnin = 500) {
  n <- nrow(Y); p <- ncol(Y)
  L <- diag(p); D <- rep(1, p)
  for (j in 2:p) {
    idx_k <- seq_len(j - 1)
    X <- Y[, idx_k, drop = FALSE]
    fit_ols <- tryCatch(
      solve(crossprod(X) + diag(1e-2, length(idx_k)),
            crossprod(X, Y[, j])),
      error = function(e) rep(0, length(idx_k))
    )
    L[j, idx_k] <- -as.numeric(fit_ols)
    resid <- Y[, j] + X %*% L[j, idx_k]
    D[j]  <- max(mean(resid^2), 1e-3)
  }
  lam2 <- matrix(1, p, p); eta <- matrix(1, p, p)
  tau2 <- 1; xi <- 1
  alpha_d <- 1e-3; beta_d <- 1e-3
  n_post  <- n_iter - burnin
  L_store     <- array(0, dim = c(n_post, p, p))
  Omega_store <- array(0, dim = c(n_post, p, p))
  edge_freq   <- matrix(0, p, p)

  for (t in seq_len(n_iter)) {
    for (j in 2:p) {
      idx_k   <- seq_len(j - 1)
      X       <- Y[, idx_k, drop = FALSE]
      lam_loc <- pmax(tau2 * lam2[j, idx_k], 1e-8)
      Lam_inv <- diag(1 / lam_loc, length(idx_k))
      M       <- crossprod(X) + Lam_inv
      m       <- as.numeric(crossprod(X, Y[, j]))
      sc      <- solve_chol(M, m)
      mu_post <- -sc$mu; R <- sc$R
      z   <- rnorm(length(idx_k))
      L_j <- mu_post + sqrt(D[j]) * backsolve(R, z)
      L[j, idx_k] <- L_j
      r       <- Y[, j] + X %*% L_j
      d_rate  <- (beta_d + sum(r^2)) / 2
      d_shape <- (n + alpha_d) / 2
      D[j]    <- 1 / rgamma(1, shape = d_shape, rate = max(d_rate, 1e-8))
      for (kk in idx_k) {
        rate_lam <- 1/eta[j, kk] + L[j, kk]^2 / (2 * tau2)
        lam2[j, kk] <- 1 / rgamma(1, shape = 1, rate = max(rate_lam, 1e-8))
        lam2[j, kk] <- max(lam2[j, kk], 1e-8)
        rate_eta <- 1 + 1/lam2[j, kk]
        eta[j, kk]  <- 1 / rgamma(1, shape = 1, rate = max(rate_eta, 1e-8))
        eta[j, kk]  <- max(eta[j, kk], 1e-8)
      }
    }
    lt    <- lower.tri(L)
    sumL2 <- sum(L[lt]^2 / pmax(lam2[lt], 1e-8))
    n_off <- p * (p - 1) / 2
    tau2  <- 1 / rgamma(1, shape = (n_off + 1) / 2,
                        rate = max(1/xi + 0.5 * sumL2, 1e-8))
    tau2  <- max(tau2, 1e-8)
    xi    <- 1 / rgamma(1, shape = 1, rate = 1 + 1/tau2)
    xi    <- max(xi, 1e-8)

    if (t > burnin) {
      s <- t - burnin
      L_store[s, , ]    <- L
      Omega             <- t(L) %*% diag(1/D) %*% L
      Omega_store[s, , ] <- Omega
      edge_freq <- edge_freq + (abs(L) > 0.10)
    }
  }
  list(L_mean = apply(L_store, c(2, 3), mean),
       Omega_mean = apply(Omega_store, c(2, 3), mean),
       edge_prob = edge_freq / n_post)
}

###############################################################################
## 5. Evaluation metrics
###############################################################################

eval_metrics <- function(fit, dag) {
  p <- nrow(dag$L)
  lt_mask    <- lower.tri(dag$L)
  true_edges <- (abs(dag$L) > 1e-6) & lt_mask
  pred_edges <- (fit$edge_prob > 0.5) & lt_mask
  TP <- sum(true_edges & pred_edges)
  FP <- sum(!true_edges & pred_edges & lt_mask)
  FN <- sum(true_edges & !pred_edges)
  TN <- sum(!true_edges & !pred_edges & lt_mask)
  tpr <- TP / max(TP + FN, 1)
  fpr <- FP / max(FP + TN, 1)
  f1  <- 2 * TP / max(2*TP + FP + FN, 1)
  err_L <- sqrt(sum((fit$L_mean - dag$L)^2))
  err_O <- sqrt(sum((fit$Omega_mean - dag$Omega)^2))
  op_O  <- max(svd(fit$Omega_mean - dag$Omega)$d)
  list(TPR = tpr, FPR = fpr, F1 = f1,
       errL = err_L, errOmega = err_O, opOmega = op_O,
       TP = TP, FP = FP)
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
    cat(sprintf(
      "Done %d/%d (n=%d, p=%d, dist=%s, c=%.2f, rep=%d)  RDACH F1=%.2f  Gauss F1=%.2f  t=%.1fs\n",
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
