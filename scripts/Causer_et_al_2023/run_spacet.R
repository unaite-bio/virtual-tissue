#!/usr/bin/env Rscript
# SpaCET deconvolution of the store's Visium spots, as fixed in configs/causer2023_concordance_spec.yaml
# (deconvolution.primary): cancerType = "HNSC", default parameters, then malignant-state deconvolution.
# Inputs are written by scripts/Causer_et_al_2023/run_spacet.py (raw counts as MatrixMarket + spot coordinates).
# Usage: Rscript scripts/Causer_et_al_2023/run_spacet.R <work_dir> <out_prefix>

suppressMessages({ library(SpaCET); library(Matrix) })
args <- commandArgs(trailingOnly = TRUE)
work <- args[1]; out <- args[2]
set.seed(123)

counts <- readMM(file.path(work, "counts.mtx"))           # genes x spots
rownames(counts) <- readLines(file.path(work, "genes.txt"))
colnames(counts) <- readLines(file.path(work, "barcodes.txt"))
coords <- read.csv(file.path(work, "spots.csv"), row.names = 1, check.names = FALSE)
stopifnot(identical(colnames(counts), rownames(coords)))
cat("input:", nrow(counts), "genes x", ncol(counts), "spots\n")

obj <- create.SpaCET.object(counts = as(counts, "CsparseMatrix"), spotCoordinates = coords,
                            imagePath = NA, platform = "Visium")
obj <- SpaCET.quality.control(obj)                         # default min.genes = 1
cat("after QC:", ncol(obj@input$counts), "spots\n")

t0 <- Sys.time()
obj <- SpaCET.deconvolution(obj, cancerType = "HNSC", coreNo = 4)
obj <- SpaCET.deconvolution.malignant(obj, coreNo = 4)
cat("runtime:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")

prop <- t(obj@results$deconvolution$propMat)             # spots x cell types
write.csv(prop, paste0(out, "_spacet_props.csv"))
saveRDS(obj, paste0(out, "_spacet.rds"))
cat("malignant reference:", if (!is.null(obj@results$deconvolution$Ref$malRef)) "set" else "n/a", "\n")
cat("cell types:", ncol(prop), "\n")
cat("SpaCET", as.character(packageVersion("SpaCET")), packageDescription("SpaCET")$RemoteSha, "| R", R.version.string, "\n")
