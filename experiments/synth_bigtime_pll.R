## bigtime sparse VAR(p) lambda PATH (selection="none") for the synthetic units-only orchestrator.
## Reads <DIR>/<prefix>.csv (standardized training data, T x k), fits the sparseVAR lambda path at the
## max lag p (from meta.txt), and dumps the per-lambda Phihat stacked over lambda to <DIR>/<prefix>_phi.csv.
## Python selects the lambda index by out-of-sample PLL.  Two prefixes are used: 'cv' (cv-train) and
## 'full' (full training window).
suppressWarnings(suppressMessages(library(bigtime)))
args <- commandArgs(TRUE); d <- args[1]; prefix <- args[2]
p <- as.integer(strsplit(readLines(file.path(d, "meta.txt")), ";")[[1]][1])
Z <- as.matrix(read.csv(file.path(d, sprintf("%s.csv", prefix)), header = FALSE))

dump_path <- function(arr, f) {                       # arr: k x k*p x nlam -> rbind nlam (k-row) blocks
  if (length(dim(arr)) == 2) arr <- array(arr, c(dim(arr), 1))
  nl <- dim(arr)[3]
  write.table(do.call(rbind, lapply(seq_len(nl), function(l) arr[, , l])),
              f, sep = ",", row.names = FALSE, col.names = FALSE)
  nl
}

f <- sparseVAR(Y = Z, p = p, selection = "none", check_std = FALSE)
nl <- dump_path(f$Phihat, file.path(d, sprintf("%s_phi.csv", prefix)))
cat(sprintf("%s p=%d nlam=%d Phihat %s\n", prefix, p, nl, paste(dim(f$Phihat), collapse = "x")))
