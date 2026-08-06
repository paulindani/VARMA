#!/usr/bin/env Rscript
# ==================================================================================================
#  Classical Gaussian conditional-MLE VARMA(p,q) via MTS::VARMA, for the synthetic benchmark.
#
#      Rscript mts_varma.R <dir> [p] [q]
#
#  Reads  <dir>/z.csv     the training window, T x d, already standardized by the Python driver
#  Writes <dir>/Phi.csv   d x (d*p) fitted AR blocks  [Phi_1 ... Phi_p]
#         <dir>/Theta.csv d x (d*q) fitted MA blocks  [Theta_1 ... Theta_q]
#         <dir>/status.txt  ok | error:<message>
#
#  Sign convention matches the paper and the simulator:
#      z_t = sum_j Phi_j z_{t-j} + a_t - sum_k Theta_k a_{t-k}
#  which is the convention MTS::VARMA itself uses, so its Phi/Theta are written through unchanged.
#
#  No mean is fitted (include.mean=FALSE): the driver hands over standardized data.
#  This is deliberately the plain, out-of-the-box call. The point of the experiment is what the
#  standard package does on data a user would hand it, not how well it can be coaxed.
# ==================================================================================================
suppressMessages(library(MTS))

args <- commandArgs(trailingOnly = TRUE)
dir  <- args[1]
p    <- if (length(args) > 1) as.integer(args[2]) else 2L
q    <- if (length(args) > 2) as.integer(args[3]) else 2L

z <- as.matrix(read.csv(file.path(dir, "z.csv"), header = FALSE))
storage.mode(z) <- "double"
d <- ncol(z)

status <- "ok"
fit <- NULL
t0 <- proc.time()[["elapsed"]]
res <- try({
  # details=FALSE keeps the iteration log quiet; everything else is the package default
  fit <- MTS::VARMA(z, p = p, q = q, include.mean = FALSE, details = FALSE)
}, silent = TRUE)
elapsed <- proc.time()[["elapsed"]] - t0

if (inherits(res, "try-error") || is.null(fit)) {
  status <- paste0("error:", gsub("[\r\n]+", " ", as.character(res)))
  write(status, file.path(dir, "status.txt"))
  quit(status = 0)
}

# MTS returns Phi as d x (d*p) and Theta as d x (d*q); absent when the order is zero.
Phi   <- if (!is.null(fit$Phi))   matrix(fit$Phi,   nrow = d) else matrix(0, d, d * p)
Theta <- if (!is.null(fit$Theta)) matrix(fit$Theta, nrow = d) else matrix(0, d, d * q)

write.table(Phi,   file.path(dir, "Phi.csv"),   sep = ",", row.names = FALSE, col.names = FALSE)
write.table(Theta, file.path(dir, "Theta.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
write(paste0(status, " elapsed=", round(elapsed, 1)), file.path(dir, "status.txt"))
cat("MTS VARMA(", p, ",", q, ") d=", d, " T=", nrow(z), " done in ", round(elapsed, 1), "s\n", sep = "")
