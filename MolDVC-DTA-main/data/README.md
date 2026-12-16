# Processed Representations And Splits

The authors provide molecular and protein representations for Davis, KIBA,
Human CPI, LBA30 and LBA60. The split files include the sample keys and labels:

```text
data/
  davis/mol_data_M.pkl
  davis/pro_data_M.pkl
  davis/train.csv
  davis/test.csv
  kiba/mol_data_M.pkl
  kiba/pro_data_M.pkl
  kiba/train.csv.gz
  kiba/test.csv
  Human/mol_data_M.pkl
  Human/pro_data_M.pkl
  Human/train1.csv ... train5.csv
  Human/test1.csv  ... test5.csv
  LBA30/  mol_data_M.pkl.gz, pro_data_M.pkl.gz, train.csv, valid.csv, test.csv
  LBA60/  mol_data_M.pkl.gz, pro_data_M.pkl.gz, train.csv, valid.csv, test.csv
```

Davis, KIBA and Human use `compound_iso_smiles` and `target_sequence` as the
input keys. LBA uses `id` (lowercase complex ID). For all five directories,
the label is in `affinity`: continuous values for regression and binary
interaction labels for Human. The original training-code ZIP contains no data.

## Use And Integrity

Clone the repository or download the individual files while preserving their
names and dataset folders. Run trainers from `MolDVC-DTA-main/`. The exact
capitalization of `Human` and lowercase spelling of `davis` and `kiba` matter on
case-sensitive filesystems.

From `MolDVC-DTA-main/data/`, check the files with:

```bash
sha256sum -c SHA256SUMS
```

From `MolDVC-DTA-main/`, unpack the files needed for your task once:

```bash
gzip -dk data/kiba/train.csv.gz
gzip -dk data/LBA30/*.pkl.gz data/LBA60/*.pkl.gz
```

Keep the `.gz` files for integrity checks. The manifest records compressed and
uncompressed hashes. No loader changes are needed after decompression.

`FEATURE_CACHE_MANIFEST.json` records byte sizes, SHA-256 hashes, and Git blob
identifiers for all 30 files, plus CSV row counts and columns.
Matching these values verifies file
identity, not scientific performance, compatibility with every dependency
version, or the provenance of a historical training run.

Use both the PKLs and the included split CSVs as described in
[`DATA_LAYOUT.md`](../DATA_LAYOUT.md). The current regression trainer reads
`data/<dataset>/train.csv` and `test.csv`; the Human trainer reads all five
`trainN.csv`/`testN.csv` pairs. Additional cold-start directories and the alternative
Davis `5 fold/` directory are not part of this default-input release. Source
dataset links are in the [repository README](../../README.md#data-availability).
Do not alter CSV SMILES or sequence keys independently of the caches. The Human
CSV pairs each contain 5,821 rows (not the 6,728-pair source-benchmark count); row
counts per file are recorded without inferring an unverified filtering rule.

Pickle deserialization can execute code. Only load trusted files, preserve the
original cached class imports, and use a compatible PyTorch/PyG environment.
This release does not change the training or preprocessing code to adapt old
cache formats.

## LBA30 and LBA60

| Dataset | train.csv | valid.csv | test.csv | Total |
| --- | ---: | ---: | ---: | ---: |
| LBA30 | 3,507 | 466 | 490 | 4,463 |
| LBA60 | 3,563 | 448 | 452 | 4,463 |

CSV columns: `num` (row number), `id` (lookup key), `affinity` (regression
target). The original split CSVs are unchanged. Both settings use the same
4,463 complexes and labels, with different partitions. IDs are disjoint
across the three partitions within each setting. The two complete sets of
feature caches are identical, not two different sources of labels.

We retained all original training and test features. For validation coverage
we reused features from the other split where available, verifying exact
tensor agreement for overlapping keys. For the 61 IDs in validation in both
settings, we generated features with the project's preprocessing routines
and local PDBbind v2020 refined-set structures. The study CSV labels agree
with the project's affinity table. These processed study inputs should not be
confused with an unmodified archive of the upstream ATOM3D dataset.

The original `training_for_DTA_LBA.py` reads train and test only. We include
validation records for transparency. The earlier trainer does not use them
for checkpoint selection. See [commands](../../README.md#running-lba30-and-lba60).

## Checks performed

All split keys had the required molecular and protein features and finite
labels. We ran the original trainers on CPU for one epoch on small subsets
of Davis, KIBA, all five Human folds and both LBA settings. For LBA30 and
LBA60 we also ran one full epoch on each complete training split and evaluated
each test split (batch size 64, no loader workers). Both produced a checkpoint
and finite metrics. These are execution checks, not full retraining or
confirmation of published performance. The checks used Python 3.8.18,
PyTorch 2.0.1 and PyG 2.4.0. See [original evaluation limitations](../KNOWN_LIMITATIONS.md).

## Sources And Scope

- Davis: [DeepDTA benchmark distribution](https://github.com/hkmztrk/DeepDTA/tree/master/data/davis).
- KIBA: [DeepDTA benchmark distribution](https://github.com/hkmztrk/DeepDTA/tree/master/data/kiba).
- Human CPI: [CPI_prediction benchmark distribution](https://github.com/masashitsubaki/CPI_prediction/tree/master/dataset/human/original).
- LBA: [ATOM3D LBA](https://www.atom3d.ai/lba.html), [benchmark and split indices](https://doi.org/10.5281/zenodo.4914718).
- PDBbind: [official download page](https://www.pdbbind-plus.org.cn/download). For the separate PDBbind benchmark select the original v2020 general set minus refined set, not v2020.R1.

Cite the original data sources. The authors have confirmed permission to
publish these processed LBA representations, split assignments and labels.
The repository's MIT software license does not relicense third-party data.
No raw PDBbind structures, separate PDBbind benchmark files, DrugBank source
exports or training logs are included.
