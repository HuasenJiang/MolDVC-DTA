# MolDVC-DTA

The project source is in [`MolDVC-DTA-main/`](MolDVC-DTA-main/).

The repository includes the original MolDVC-DTA training code, model, local
dependencies and [processed inputs with labels](MolDVC-DTA-main/data/) for
Davis, KIBA, Human CPI, LBA30 and LBA60. For LBA, use the
[unpacking and training instructions](#running-lba30-and-lba60).
Obtain [PDBbind v2020](https://www.pdbbind-plus.org.cn/download) separately.

The original training entry points are:

- `training_for_DTA.py`: Davis and KIBA affinity prediction.
- `training_for_DTA_LBA.py`: LBA30 and LBA60 affinity prediction.
- `training_for_DTA_PDBbind.py`: PDBbind affinity prediction.
- `training_for_CPI.py`: Human interaction classification.

See the [current training instructions](MolDVC-DTA-main/README.md),
[data requirements](MolDVC-DTA-main/DATA_LAYOUT.md),
[dependency notes](MolDVC-DTA-main/ENVIRONMENT.md), and
[prediction stability and benchmark splits](MolDVC-DTA-main/KNOWN_LIMITATIONS.md).

The original source ZIP contains code only. Clone the repository for the
processed inputs described below. For raw-data preparation, see the
[preprocessing notes](MolDVC-DTA-main/README.md#preprocessing).

### Original training and evaluation protocol

The original regression scripts select checkpoints by test MSE or RMSE.
The Human script uses test-fold AUROC. Selection on test performance can
lead to optimistic estimates. The parameter-matched comparisons described
in the response letter used validation MSE instead and are separate from
these original training scripts.

The loader constructs PyG `Data` objects. When batching molecules, check
that offsets for `line_graph_edge_index` use the number of directed bonds.
Offsets based on atom counts can connect bonds across molecules.

On GitHub, the dedicated source archive is in [`code_snapshots/`](code_snapshots/).
The snapshot manifest, verification report, and SHA-256 checksums are under
`MolDVC-DTA-main/`. The existing [MIT license](MolDVC-DTA-main/LICENSE) is retained.

## Pretrained Davis Checkpoint

The author-designated Davis checkpoint is available as
[`MolDVC_DTA_davis`](MolDVC-DTA-main/results/davis/MolDVC_DTA_davis)
(with no filename extension). It was trained with `training_for_DTA.py` and
replaces the previously published Davis file. The old KIBA checkpoint has been
removed from the current branch.

The published file is an unchanged copy of the author-selected checkpoint,
renamed only for distribution. It contains a PyTorch model state dictionary.

- Size: 9,732,027 bytes.
- SHA-256: `bd913fe7d3fc26502085d56bfdf8e2c1d5f87de5057660b0943b689d5de7c651`.

The metrics supplied by the author for this individual checkpoint are:

| MSE | RMSE | MAE | CI | r_m^2 |
| --- | --- | --- | --- | --- |
| 0.20485835 | 0.4526128 | 0.22435944 | 0.901940030627468 | 0.7208173259653013 |

These values describe one checkpoint, not a five-seed mean. Publication checks
confirmed file integrity and strict state-dictionary loading into the current
four-layer MolDVC-DTA architecture on CPU, with no missing or unexpected keys.
No training or benchmark inference was performed as part of this upload.

From `MolDVC-DTA-main/`, load the trusted checkpoint into an instantiated,
matching model using:

```python
state = torch.load("results/davis/MolDVC_DTA_davis",
                   map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)
```

The existing `test_for_DTA.py` has a legacy hard-coded checkpoint path and is
unchanged in this update. Its old path should not be used as the download
location for the newly published model.

## Data Availability

Use the study's [processed inputs and split files](#processed-representations-and-splits)
to rerun the original trainers. The upstream links below provide context and
access to the underlying benchmarks, not a replacement for the study splits.
See the [required file layout](MolDVC-DTA-main/DATA_LAYOUT.md).

### Public Benchmark Downloads

| Dataset | Public source and download | Study setting |
| --- | --- | --- |
| Davis | [DeepDTA benchmark files](https://github.com/hkmztrk/DeepDTA/tree/master/data/davis) | Drug-target affinity regression; 30,056 pairs |
| KIBA | [DeepDTA benchmark files](https://github.com/hkmztrk/DeepDTA/tree/master/data/kiba) | Drug-target affinity regression; 118,254 pairs |
| Human CPI | [CPI_prediction original data](https://github.com/masashitsubaki/CPI_prediction/tree/master/dataset/human/original) | Compound-protein interaction classification; the manuscript reports 6,728 pairs |
| LBA30 and LBA60 | [ATOM3D task description](https://www.atom3d.ai/lba.html); [dataset and split indices, DOI: 10.5281/zenodo.4914718](https://doi.org/10.5281/zenodo.4914718) | Two sequence-identity split protocols derived from PDBbind v2019, distinct from the PDBbind v2020 evaluation |

The ATOM3D deposit provides the 30% and 60% split datasets and their original
train/validation/test indices. Follow its supplied license; an upstream public
download is not permission to redistribute modified data under this project's
MIT license. Cite the original datasets and the upstream distribution used.

### Processed Representations And Splits

Each dataset folder contains two feature caches and labelled CSVs. The
`affinity` column stores continuous scores for regression and binary labels
for Human CPI. KIBA's training CSV and the LBA caches are stored with lossless
gzip compression. Decompress these files before running the trainers.

| Dataset | Molecular representation | Protein representation | Labelled splits |
| --- | --- | --- | --- |
| Davis | [mol_data_M.pkl](MolDVC-DTA-main/data/davis/mol_data_M.pkl) | [pro_data_M.pkl](MolDVC-DTA-main/data/davis/pro_data_M.pkl) | [train.csv](MolDVC-DTA-main/data/davis/train.csv) / [test.csv](MolDVC-DTA-main/data/davis/test.csv) |
| KIBA | [mol_data_M.pkl](MolDVC-DTA-main/data/kiba/mol_data_M.pkl) | [pro_data_M.pkl](MolDVC-DTA-main/data/kiba/pro_data_M.pkl) | [train.csv.gz](MolDVC-DTA-main/data/kiba/train.csv.gz) / [test.csv](MolDVC-DTA-main/data/kiba/test.csv) |
| Human CPI | [mol_data_M.pkl](MolDVC-DTA-main/data/Human/mol_data_M.pkl) | [pro_data_M.pkl](MolDVC-DTA-main/data/Human/pro_data_M.pkl) | [All five train/test fold pairs](MolDVC-DTA-main/data/Human/) |
| LBA30 | [mol_data_M.pkl.gz](MolDVC-DTA-main/data/LBA30/mol_data_M.pkl.gz) | [pro_data_M.pkl.gz](MolDVC-DTA-main/data/LBA30/pro_data_M.pkl.gz) | [train.csv](MolDVC-DTA-main/data/LBA30/train.csv) / [valid.csv](MolDVC-DTA-main/data/LBA30/valid.csv) / [test.csv](MolDVC-DTA-main/data/LBA30/test.csv) |
| LBA60 | [mol_data_M.pkl.gz](MolDVC-DTA-main/data/LBA60/mol_data_M.pkl.gz) | [pro_data_M.pkl.gz](MolDVC-DTA-main/data/LBA60/pro_data_M.pkl.gz) | [train.csv](MolDVC-DTA-main/data/LBA60/train.csv) / [valid.csv](MolDVC-DTA-main/data/LBA60/valid.csv) / [test.csv](MolDVC-DTA-main/data/LBA60/test.csv) |

Keep these filenames under `MolDVC-DTA-main/data/<dataset>/` when downloading
individual files. A normal repository clone also retrieves them. See the
[cache release notes](MolDVC-DTA-main/data/README.md),
[file manifest](MolDVC-DTA-main/data/FEATURE_CACHE_MANIFEST.json), and
[SHA-256 checksums](MolDVC-DTA-main/data/SHA256SUMS).

From `MolDVC-DTA-main/`, expand KIBA's training input without deleting the archive:

```bash
gzip -dk data/kiba/train.csv.gz
```

The released Human fold CSVs each contain 5,821 rows in total; their training and
test counts are recorded in the manifest. These processed-fold counts should
be distinguished from the 6,728-pair source-benchmark statistic in the manuscript.

Feature caches and split CSVs are separate inputs; both are required. This
release includes the default Davis/KIBA partitions and all five Human folds,
not the additional cold-start directories or alternative Davis five-fold files.
Preserve the exact SMILES/sequence keys and the original cached class imports;
use a compatible PyTorch/PyG environment. Only deserialize trusted pickle files,
since loading a pickle can execute code. Byte checksums establish file integrity,
not a new validation of training results or all feature-key coverage.

### Running LBA30 and LBA60

From `MolDVC-DTA-main/`, verify the [data checksums](MolDVC-DTA-main/data/README.md)
and run the following commands. The first command is needed only once.
The unpacked cache names are the same as for Davis.

```bash
gzip -dk data/LBA30/*.pkl.gz data/LBA60/*.pkl.gz
python training_for_DTA_LBA.py --dataset LBA30 --device 0 --num_workers 0 --epochs 2000 --batch 512 --LR 0.0001
python training_for_DTA_LBA.py --dataset LBA60 --device 0 --num_workers 0 --epochs 2000 --batch 512 --LR 0.0001
```

| Setting | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| LBA30 | 3,507 | 466 | 490 | 4,463 |
| LBA60 | 3,563 | 448 | 452 | 4,463 |

The two settings use the same complexes and feature dictionaries but different
split assignments. LBA uses complex IDs, not SMILES/protein strings, as lookup
keys. Each CSV contains `num`, `id` and `affinity`. Both caches cover all
three splits. The original trainer consumes only `train.csv` and `test.csv`;
including `valid.csv` does not change its selection rule. Do not run the
raw preprocessing scripts over these files. Dataset attribution, processing
details and the scope of the rerun checks are in the
[data notes](MolDVC-DTA-main/data/README.md#lba30-and-lba60).

### Provider-Managed Data

| Resource | Official access | Access and version notes |
| --- | --- | --- |
| PDBbind v2020 | [Official download page](https://www.pdbbind-plus.org.cn/download) and [licence](https://www.pdbbind-plus.org.cn/licenseagreement) | Select **PDBbind v2020** (not the reprocessed **v2020.R1** demo), then **Index files** and **Protein-ligand complexes: The general set minus refined set** (14,127 complexes). Registration and acceptance of the provider's terms may be required. |
| DrugBank approved-drug screening library | [DrugBank releases](https://go.drugbank.com/releases); [academic access](https://go.drugbank.com/academic_research); [license FAQ](https://dev.drugbank.com/guides/faqs) | The study screened 2,639 drugs against 88 eligible targets. Confirm the historical source release and its license. The official download page reported academic downloads temporarily paused when checked on 2026-11-16; these are not currently advertised here as anonymous direct downloads. |

The separate PDBbind benchmark and DrugBank source files are not mirrored
here. The PDBbind download provides the upstream structures and labels, not
the authors' train/test files. The LBA release covers only the processed
representations, labels and split assignments for LBA30 and LBA60, not raw
PDBbind structures. Third-party data are not relicensed under the software
MIT license.

### Study-Generated Outputs And Zenodo

Study-generated results are being prepared for a separate Zenodo deposit. The
initial local package contains the reported result cells, figure source tables,
Grad-AAM perturbation outputs, target-level enrichment results, LBA split counts,
analysis scripts, and the author-confirmed Davis checkpoint. It also records
checksums of locally available inputs without bundling the upstream datasets.
It is not a complete raw-data or five-run training-log deposit.

**Deposit status: not yet uploaded; no Zenodo DOI has been assigned.** The DOI
and public download link will be added here after the record is deposited and
published. Do not interpret an archive preparation or a reserved DOI as an
already public data release.
