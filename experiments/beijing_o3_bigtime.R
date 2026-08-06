# beijing_o3_bigtime.R <window_dir>
# One INDEPENDENT R process per test period. Reads z.csv (n x k) + meta.txt ("T0,val_n,VARLAGS,VARMApq")
# from <window_dir>. For each candidate lag, fits the bigtime no-CV lambda PATH (selection="none") of
# sparseVAR and sparseVARMA on BOTH the cv-train (rows 1:T0-val_n) and the full train (rows 1:T0), and
# dumps the sparse coefficient paths + lambdas. Python does the (lag x lambda) validation-tail CV,
# builds A_eff, and scores the test. Also dumps a directforecast(h=1) value per config for validation.
#
# PARALLEL: the candidate fits are mutually independent and each writes its OWN file, so they run
# concurrently via parallel::mclapply instead of two sequential for-loops (R is single-threaded,
# so sequential fits would leave a multicore machine idle).
# Scheduling is LONGEST-FIRST with mc.preschedule=FALSE (dynamic), because p=96 dominates p=24.
# Output filenames, formats and semantics are byte-for-byte what the sequential version produced.
#   BT_CORES  cap on concurrent fits (default: one per task, 11)
suppressWarnings(suppressMessages(library(bigtime)))
suppressWarnings(suppressMessages(library(parallel)))
d  <- commandArgs(TRUE)[1]
z  <- as.matrix(read.csv(file.path(d, "z.csv"), header = FALSE))
mt <- strsplit(readLines(file.path(d, "meta.txt")), ";")[[1]]
T0 <- as.integer(mt[1]); val_n <- as.integer(mt[2])
VAR_LAGS <- as.integer(strsplit(mt[3], ",")[[1]])
PQ <- lapply(strsplit(strsplit(mt[4], "\\|")[[1]], ","), as.integer)   # list of c(VARMAp,VARMAq)
VARP <- as.integer(mt[5])
cvT <- T0 - val_n; k <- ncol(z)
stamp <- function(s) cat(sprintf("[w=%s] %s\n", basename(d), s))

dump_path <- function(arr, f) {                          # arr: k x (k*lag) x nlam -> stack nlam (k-row) blocks
  if (length(dim(arr)) == 2) arr <- array(arr, c(dim(arr), 1))
  nl <- dim(arr)[3]
  write.table(do.call(rbind, lapply(seq_len(nl), function(l) arr[, , l])),
              f, sep = ",", row.names = FALSE, col.names = FALSE)
  nl
}

# ---- build the independent task list (cost-descending: big lags first) ------------------------------
tasks <- list()
for (p in sort(VAR_LAGS, decreasing = TRUE)) {
  tasks[[length(tasks) + 1]] <- list(kind = "var", p = p, n = T0,  out = sprintf("var%d_full.csv", p), cost = p * 2)
  tasks[[length(tasks) + 1]] <- list(kind = "var", p = p, n = cvT, out = sprintf("var%d_cv.csv",  p), cost = p)
}
for (pq in PQ) {
  vp <- pq[1]; vq <- pq[2]; pf <- sprintf("varma%d_%d", vp, vq)
  tasks[[length(tasks) + 1]] <- list(kind = "varma", vp = vp, vq = vq, n = T0,  pf = pf, tag = "full", cost = vp * 3)
  tasks[[length(tasks) + 1]] <- list(kind = "varma", vp = vp, vq = vq, n = cvT, pf = pf, tag = "cv",   cost = vp * 2)
}
tasks[[length(tasks) + 1]] <- list(kind = "valid", cost = 50)
tasks <- tasks[order(-sapply(tasks, function(t) t$cost))]

run_task <- function(tk) tryCatch({
  t0 <- proc.time()[3]
  if (tk$kind == "var") {
    f  <- sparseVAR(z[1:tk$n, ], p = tk$p, selection = "none", check_std = FALSE)
    nl <- dump_path(f$Phihat, file.path(d, tk$out))
    sprintf("sparseVAR p=%d n=%d -> %s (nlam=%d, nnz=%d, %.0fs)", tk$p, tk$n, tk$out, nl,
            sum(f$Phihat != 0), proc.time()[3] - t0)
  } else if (tk$kind == "varma") {
    f  <- sparseVARMA(z[1:tk$n, ], VARp = VARP, VARMAp = tk$vp, VARMAq = tk$vq,
                      VARselection = "bic", VARMAselection = "none", check_std = FALSE)
    nl <- dump_path(f$Phihat,   file.path(d, sprintf("%s_%s_phi.csv",   tk$pf, tk$tag)))
    dump_path(f$Thetahat,       file.path(d, sprintf("%s_%s_theta.csv", tk$pf, tk$tag)))
    sprintf("sparseVARMA (%d,%d) %s n=%d (nlam=%d, %.0fs)", tk$vp, tk$vq, tk$tag, tk$n, nl,
            proc.time()[3] - t0)
  } else {
    # one clean BIC sparseVARMA (2D coefs) + its native directforecast(h=1) at train-end, so Python can
    # validate its VAR(inf) A_eff(h=1) reconstruction of bigtime's VARMA matches.
    fb <- sparseVARMA(z[1:T0, ], VARp = VARP, VARMAp = 24, VARMAq = 2,
                      VARselection = "bic", VARMAselection = "bic", check_std = FALSE)
    write.table(fb$Phihat,   file.path(d, "valid_phi.csv"),   sep = ",", row.names = FALSE, col.names = FALSE)
    write.table(fb$Thetahat, file.path(d, "valid_theta.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
    fb$Y <- z[1:T0, ]
    write.table(as.numeric(directforecast(fb, h = 1)), file.path(d, "valid_dfc1.csv"),
                row.names = FALSE, col.names = FALSE)
    sprintf("validation BIC VARMA(24,2) dumped (%.0fs)", proc.time()[3] - t0)
  }
}, error = function(e) paste("TASK FAILED:", tk$kind, conditionMessage(e)))

NC <- as.integer(Sys.getenv("BT_CORES", unset = as.character(length(tasks))))
NC <- max(1L, min(NC, length(tasks)))
stamp(sprintf("running %d independent fits on %d cores", length(tasks), NC))
res <- mclapply(tasks, run_task, mc.cores = NC, mc.preschedule = FALSE)
for (r in res) stamp(as.character(r))
bad <- grep("TASK FAILED|^Error", unlist(lapply(res, as.character)))
if (length(bad)) { stamp(sprintf("%d TASK(S) FAILED", length(bad))); quit(status = 1) }
stamp("ALL DONE")
