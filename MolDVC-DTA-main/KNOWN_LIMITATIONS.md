# Reproducibility notes

The original source ZIP contains code only. The repository also provides
[processed features, labelled samples and splits](data/) for Davis, KIBA,
Human (five folds), LBA30 and LBA60, plus a [Davis checkpoint](../README.md#pretrained-davis-checkpoint).
See the [data guide](data/README.md) for unpacking instructions and the
[checks performed](data/README.md#checks-performed).

## Interpreting the original results

- **Checkpoint selection.** The original regression scripts select the epoch
  with the lowest test MSE or RMSE. The Human script uses the highest test-fold
  AUROC. Because the test scores guide selection, they may be optimistic.
- **Repeated predictions.** Feature perturbations remain active in
  `model.eval()`, so predictions can vary between runs.
- **Benchmark splits.** The original training and test files share some
  identical SMILES and protein sequence pairs (577 on Davis and 139 on KIBA).
  These splits therefore include both seen and unseen pairs.

## Working with the code

- **Batching.** The loader uses PyG `Data` objects. Check that
  `line_graph_edge_index` uses directed bond counts for offsets. Using atom
  counts instead can link bonds from different molecules in a batch.
- **Preprocessing.** The supplied features are ready to use after unpacking.
  If rebuilding them, adjust local paths and use a separate output directory
  because LBA preprocessing can replace feature files and filter split CSVs.
