#!/usr/bin/env Rscript
# Export pseudobulked raw RNA counts and group metadata from a Seurat v5 .rds
# object into Matrix Market + gzipped TSV files using low-RAM layer-by-layer
# sparse aggregation (avoids JoinLayers memory spikes on 12 GB Colab VMs).
#
# Usage:
#   Rscript scripts/export_seurat_v5.R <input_rds> <output_dir> [donor_col] [cell_type_col] [treatment_col]

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L || length(args) > 5L) {
  stop(
    "Usage: Rscript scripts/export_seurat_v5.R <input_rds> <output_dir> ",
    "[donor_col] [cell_type_col] [treatment_col]"
  )
}

input_rds <- args[[1L]]
output_dir <- args[[2L]]
donor_col <- if (length(args) >= 3L) args[[3L]] else "donor"
cell_type_col <- if (length(args) >= 4L) args[[4L]] else "minor_label_short"
treatment_col <- if (length(args) >= 5L) args[[5L]] else "stim"

if (!file.exists(input_rds)) {
  stop(sprintf("Input RDS file not found: %s", input_rds))
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
})

message("Loading Seurat object: ", input_rds)
obj <- readRDS(input_rds)

meta_cols <- colnames(obj@meta.data)
message("Metadata columns (", length(meta_cols), "): ", paste(meta_cols, collapse = ", "))
if ("stim" %in% meta_cols) {
  message("stim counts:")
  print(table(obj@meta.data$stim))
}
if ("minor_label_short" %in% meta_cols) {
  message("minor_label_short counts:")
  print(table(obj@meta.data$minor_label_short))
}

required_cols <- c(donor_col, cell_type_col, treatment_col)
missing_cols <- setdiff(required_cols, meta_cols)
if (length(missing_cols) > 0L) {
  stop("Missing required metadata columns: ", paste(missing_cols, collapse = ", "))
}

# Drop reductions/graphs before extracting count layers to minimize peak RAM.
obj@reductions <- list()
obj@graphs <- list()

assay_name <- if ("RNA" %in% names(obj@assays)) "RNA" else DefaultAssay(obj)
assay_obj <- obj[[assay_name]]
meta <- obj@meta.data[, required_cols, drop = FALSE]
layer_names <- Layers(assay_obj)
message("Assay: ", assay_name, " | Layers: ", paste(layer_names, collapse = ", "))

count_layers <- grep("^counts", layer_names, value = TRUE)
if (length(count_layers) == 0L) {
  stop("No counts layer found. Available layers: ", paste(layer_names, collapse = ", "))
}

mats <- lapply(count_layers, function(ly) LayerData(assay_obj, layer = ly))
names(mats) <- count_layers
rm(obj, assay_obj)
invisible(gc())

all_genes <- Reduce(union, lapply(mats, rownames))
if (length(all_genes) == 0L) {
  stop("Exported counts matrix has zero genes.")
}

grp_key_all <- paste(
  as.character(meta[[donor_col]]),
  as.character(meta[[cell_type_col]]),
  as.character(meta[[treatment_col]]),
  sep = "|||"
)
names(grp_key_all) <- rownames(meta)
grp_levels <- sort(unique(grp_key_all))

pb_genes_by_groups <- NULL

for (ly in count_layers) {
  m <- mats[[ly]]
  if (ncol(m) == 0L) {
    mats[[ly]] <- NULL
    next
  }
  keys_ly <- unname(grp_key_all[colnames(m)])
  if (any(is.na(keys_ly))) {
    stop("Cell barcodes missing from meta.data in layer ", ly)
  }
  j_idx <- match(keys_ly, grp_levels)
  ind <- sparseMatrix(
    i = seq_along(j_idx),
    j = j_idx,
    x = 1,
    dims = c(length(j_idx), length(grp_levels))
  )
  part <- m %*% ind
  if (identical(rownames(m), all_genes)) {
    part_aligned <- part
  } else {
    row_map <- sparseMatrix(
      i = match(rownames(m), all_genes),
      j = seq_len(nrow(m)),
      x = 1,
      dims = c(length(all_genes), nrow(m))
    )
    part_aligned <- row_map %*% part
  }
  pb_genes_by_groups <- if (is.null(pb_genes_by_groups)) {
    part_aligned
  } else {
    pb_genes_by_groups + part_aligned
  }
  mats[[ly]] <- NULL
  invisible(gc())
}

if (is.null(pb_genes_by_groups)) {
  stop("Exported pseudobulk matrix is empty.")
}

pb_counts <- as(t(pb_genes_by_groups), "CsparseMatrix")
if (nrow(pb_counts) == 0L || ncol(pb_counts) == 0L) {
  stop("Exported pseudobulk matrix is empty.")
}

mtx_path <- file.path(output_dir, "counts.mtx")
writeMM(pb_counts, file = mtx_path)
if (nzchar(Sys.which("gzip"))) {
  gz_status <- system2("gzip", args = c("-f", mtx_path))
  if (gz_status != 0L) {
    stop(sprintf("gzip failed with exit code %d on %s", gz_status, mtx_path))
  }
}

genes_df <- data.frame(gene_symbol = all_genes, stringsAsFactors = FALSE)
genes_con <- gzfile(file.path(output_dir, "genes.tsv.gz"), open = "wt")
write.table(genes_df, file = genes_con, sep = "\t", quote = TRUE, row.names = FALSE)
close(genes_con)

first_idx <- match(grp_levels, grp_key_all)
pb_meta <- meta[first_idx, , drop = FALSE]
pb_meta$cell_barcode <- paste0("pb_", seq_len(nrow(pb_meta)))
pb_meta <- pb_meta[, c("cell_barcode", required_cols), drop = FALSE]
cells_con <- gzfile(file.path(output_dir, "cells.tsv.gz"), open = "wt")
write.table(pb_meta, file = cells_con, sep = "\t", quote = TRUE, row.names = FALSE)
close(cells_con)

message("Exported ", nrow(pb_counts), " pseudobulk groups x ", ncol(pb_counts), " genes.")
