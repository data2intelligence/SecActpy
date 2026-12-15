#!/usr/bin/env Rscript
# Generate the SecAct R goldens used by tests/test_secact_r_parity.py.
#
# Run ONCE (the outputs are committed); pytest then needs no R. Usage, from the repo root:
#   Rscript scripts/generate_secact_r_goldens.R [OUTDIR]      # default tests/data/secact_r_parity
# Requires the SecAct R package (github.com/data2intelligence/SecAct). Only its pure-R path
# is used (backend = "cpu-pure", rng_method = "mt19937", SecAct R's default generator), so no
# RidgeFast/RidgeCuda accelerator is needed and the result does not depend on libc rand().
#
# Fixture: a seeded subset of the SecAct signature (the same SecAct.tsv.gz secactpy bundles)
# and a synthetic expression matrix (seeded rnorm plus a planted signal), so no third-party
# data is redistributed. Outputs are written with 17 significant digits (exact round trip);
# both sides read the same input files, so the inputs' precision is immaterial.
suppressPackageStartupMessages(library(SecAct))
args <- commandArgs(trailingOnly = TRUE)
outdir <- if (length(args) >= 1) args[[1]] else "tests/data/secact_r_parity"
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

N_GENES <- 1500; N_SIGS_RANDOM <- 40; N_SAMPLES <- 6; NRAND <- 100; LAMBDA <- 5e5

X0 <- read.table(file.path(system.file(package = "SecAct"), "extdata/SecAct.tsv.gz"),
                 sep = "\t", check.names = FALSE)
set.seed(20261215)
genes <- sort(rownames(X0)[sample(nrow(X0), N_GENES)])
# Random signatures plus every member of a few highly correlated groups, so that
# is.group.sig = TRUE (the default) actually merges columns in the fixture.
C <- cor(as.matrix(X0[genes, ]))
diag(C) <- 0
hub <- names(sort(apply(C, 2, max), decreasing = TRUE))[1:4]
grouped <- unique(unlist(lapply(hub, function(s) head(names(sort(C[, s], decreasing = TRUE)), 2))))
sigs <- sort(unique(c(sample(colnames(X0), N_SIGS_RANDOM), hub, grouped)))
X <- as.matrix(X0[genes, sigs])

# Synthetic expression: 6 samples, the first three carry a planted signal from two signatures.
expr <- matrix(rnorm(N_GENES * N_SAMPLES, sd = 1), N_GENES, N_SAMPLES,
               dimnames = list(genes, paste0("S", seq_len(N_SAMPLES))))
planted <- sigs[c(1, 2)]
expr[, 1:3] <- expr[, 1:3] + 0.8 * as.vector(scale(X[, planted[1]])) -
  0.6 * as.vector(scale(X[, planted[2]]))

# R table convention (header has one field fewer than the rows), as SecAct.tsv.gz itself.
wtab <- function(m, f, fmt = "%.17g") {
  con <- gzfile(f, "w")
  writeLines(paste(colnames(m), collapse = "\t"), con)
  body <- apply(m, 1, function(r) paste(sprintf(fmt, r), collapse = "\t"))
  writeLines(paste(rownames(m), body, sep = "\t"), con)
  close(con)
}
sig_file <- file.path(outdir, "signature.tsv.gz")
wtab(X, sig_file, "%.8g")
wtab(expr, file.path(outdir, "expression.tsv.gz"), "%.8g")

# Re-read what was written, so R and Python start from byte-identical inputs.
expr_in <- as.matrix(read.table(file.path(outdir, "expression.tsv.gz"), sep = "\t",
                                check.names = FALSE))
run <- function(nrand) SecAct.activity.inference(
  expr_in, sigMatrix = sig_file, lambda = LAMBDA, nrand = nrand,
  backend = "cpu-pure", rng_method = "mt19937")

r <- run(NRAND)
for (k in c("beta", "se", "zscore", "pvalue")) wtab(r[[k]], file.path(outdir, sprintf("nrand%d_%s.tsv.gz", NRAND, k)))

# nrand = 0: SecAct R's pure-R kernel divides by nrand, so se/zscore/pvalue are not defined
# there; only beta is a golden (secactpy runs an analytic t-test for n_rand = 0).
r0 <- run(0)
wtab(r0$beta, file.path(outdir, "nrand0_beta.tsv.gz"))

# For a source install, pass the SecAct commit: SECACT_COMMIT=$(git -C SecAct rev-parse HEAD)
sha <- tryCatch(packageDescription("SecAct")$RemoteSha, error = function(e) NULL)
if (is.null(sha) && nzchar(Sys.getenv("SECACT_COMMIT"))) sha <- Sys.getenv("SECACT_COMMIT")
writeLines(c(
  sprintf("SecAct %s%s", as.character(packageVersion("SecAct")),
          if (is.null(sha)) "" else paste0(" (github.com/data2intelligence/SecAct@", sha, ")")),
  R.version.string,
  sprintf("call: SecAct.activity.inference(expression, sigMatrix = signature.tsv.gz, lambda = %g, nrand = {%d, 0}, backend = \"cpu-pure\", rng_method = \"mt19937\"); other arguments default (is.differential = FALSE, is.group.sig = TRUE, is.group.cor = 0.9)", LAMBDA, NRAND),
  sprintf("fixture: %d genes x %d signatures (%d after grouping), %d samples; planted: %s",
          N_GENES, length(sigs), length(unique(r$beta[, 1])), N_SAMPLES, paste(planted, collapse = ", ")),
  sprintf("nrand = 0 se finite: %s", any(is.finite(r0$se)))
), file.path(outdir, "PROVENANCE.txt"))
cat("wrote", outdir, "\n")
