## bigtime sparse VARX for the Dominick's units~price panel (d=5 endogenous log-unit growth,
## d_x=5 exogenous SHIFTED log-price growth so that bigtime's lag-1 exogenous term is the
## contemporaneous / target-week price -- the "known future prices" convention, matching the VARMAX).
##
## bigtime fits ONLY lagged exogenous (no contemporaneous X_t), which is why the price series is
## pre-shifted in Python (Xs[t]=Xe[t+1]).  We return the 1-step VARX coefficients; Python builds the
## recursive known-future-price forecast (_hstep_varmax) and the Z-space MSE, exactly as the other rows.
##
## Two modes (one R process each):
##   cvpath  <dir> : fit the sparseVARX lambda PATH (selection="none") on the W0 cv-train, for each p in
##                   P_LIST (s tied to p); dump per-p Phihat/Bhat paths (stacked over lambda).
##   rollfit <dir> : per rolling window (windows.csv = R 1-indexed lo,hi), fit the path at p=P and extract
##                   the coefficients at lambda index LI (clamped to the window's path length); dump them
##                   stacked over windows.
suppressWarnings(suppressMessages(library(bigtime)))
args <- commandArgs(TRUE); d <- args[1]; mode <- args[2]
Y  <- as.matrix(read.csv(file.path(d, "Yfull.csv"), header = FALSE))   # full standardized endo (T x k)
X  <- as.matrix(read.csv(file.path(d, "Xfull.csv"), header = FALSE))   # full standardized SHIFTED exo (T x m)
mt <- strsplit(readLines(file.path(d, "meta.txt")), ";")[[1]]

dump_path <- function(arr, f) {                       # arr: k x cols x nlam -> rbind nlam (k-row) blocks
  if (length(dim(arr)) == 2) arr <- array(arr, c(dim(arr), 1))
  nl <- dim(arr)[3]
  write.table(do.call(rbind, lapply(seq_len(nl), function(l) arr[, , l])),
              f, sep = ",", row.names = FALSE, col.names = FALSE)
  nl
}

if (mode == "cvpath") {
  cvf <- as.integer(mt[1]); P_LIST <- as.integer(strsplit(mt[2], ",")[[1]])   # cvf = R 1-indexed cv-train end
  Ycv <- Y[1:cvf, ]; Xcv <- X[1:cvf, ]
  for (p in P_LIST) {
    f <- sparseVARX(Y = Ycv, X = Xcv, p = p, s = p, VARXpen = "HLag", selection = "none", check_std = FALSE)
    nl <- dump_path(f$Phihat, file.path(d, sprintf("cv_p%d_phi.csv", p)))
    dump_path(f$Bhat,         file.path(d, sprintf("cv_p%d_B.csv", p)))
    cat(sprintf("cvpath p=%d done (nlam=%d, Phihat %s, Bhat %s)\n", p, nl,
                paste(dim(f$Phihat), collapse = "x"), paste(dim(f$Bhat), collapse = "x")))
  }
} else if (mode == "rollfit") {
  P <- as.integer(mt[1]); LI <- as.integer(mt[2])     # LI = 0-indexed lambda index chosen by Python CV
  W <- as.matrix(read.csv(file.path(d, "windows.csv"), header = FALSE))   # rows: lo,hi (R 1-indexed train range)
  if (is.null(dim(W))) W <- matrix(W, nrow = 1)
  phi_blocks <- list(); B_blocks <- list()
  for (w in seq_len(nrow(W))) {
    lo <- W[w, 1]; hi <- W[w, 2]
    f <- sparseVARX(Y = Y[lo:hi, ], X = X[lo:hi, ], p = P, s = P, VARXpen = "HLag", selection = "none", check_std = FALSE)
    nl  <- if (length(dim(f$Phihat)) == 3) dim(f$Phihat)[3] else 1
    idx <- min(LI + 1, nl)                              # 0-indexed LI -> 1-indexed, clamp to this path length
    Ph  <- if (length(dim(f$Phihat)) == 3) f$Phihat[, , idx] else f$Phihat
    Bh  <- if (length(dim(f$Bhat))  == 3) f$Bhat[, , idx]  else f$Bhat
    phi_blocks[[w]] <- Ph; B_blocks[[w]] <- Bh
  }
  write.table(do.call(rbind, phi_blocks), file.path(d, "roll_phi.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
  write.table(do.call(rbind, B_blocks),   file.path(d, "roll_B.csv"),   sep = ",", row.names = FALSE, col.names = FALSE)
  cat(sprintf("rollfit p=%d li=%d done (%d windows)\n", P, LI, nrow(W)))
} else stop("unknown mode")
