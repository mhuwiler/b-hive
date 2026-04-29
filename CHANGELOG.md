# Changelog

All notable changes to the b-hive machine learning framework will be documented in this file.

## [1.1.3] - Parquet data format support - 2026-04

#### Added
- **Parquet dataset input**: `DatasetConstructorTask` can now load parquet files via the `data_format` setting in the dataset config alongside ROOT input.
- **Format-aware field resolution**: Structured array helpers now resolve nested parquet fields explicitly, allowing inputs such as `Jet_is_B4`, `Jet_pt`, and `MET_pt` to be read from nested parquet schemas, when being seperated by an "_".
- **Data format handling**: Improved handling of different data formats with [DataFormatLoader.py](utils/dataset/DataFormatLoader.py) allows for easier extension to new formats in the future.
- New data formats can be added in [`data_formats.py`](utils/dataset/data_formats.py) by extending `DataFormatName` and  adding a corresponding `get_field` function.

#### Changed
- **Default format**: `root` is now the default `data_format` when no explicit format is configured.
- **Input validation**: Dataset construction now validates that a filelist contains a single supported format and rejects mixed ROOT/parquet inputs early.


---
## [1.1.2] - JetClass - 2026-01

#### Added
- **JetClass dataset**: Added code `Download_JetClass.py` to download [JetClass: A Large-Scale Dataset for Deep Learning in Jet Physics](https://zenodo.org/records/6619768).
- **Config for JetClass**: New configuration file `config/jet_class.yml` following the decription in the article [ParticleTransformer](https://arxiv.org/abs/2202.03772).
- **ParticleTransformer2_JetClass**: An adaptation of ParT_v2 to work with `jet_class` config.
- **Validation dataset**: When needed the validation dataset could be explicitly specified by setting `--val_dataset_version`. Otherwise it will be constructed from `--train_dataset_version` applying `--train-val-split` ratio.
- **Iterations**: Instead of running validation and saving the model each epoch, it can be done with custom frequency set as number of iterations (batches) proceed between saves. The feature is turned on by `--use-iterations True` and controlled by setting `--total-iterations` and `--n-iters-per-save`. Resuming training with this options is not yet implemented. To test the feature, run `tests/test_iterations.sh`.
- **batch_exp_decay**: Added batch exponential decay option for the learning rate scheduler.
- **One test to rule them all**: A grand test to run one-by-one all tests and report results: `tests/run_all_tests.sh`.
- **Speed of training**: Added a metric of speed (batches per second) to the training progress bar to easily check the timing performance of model through training.

#### Changed
- **Inference metrics**: Instead of saving just inference time in `inference_time.npy` now time, loss, and accuracy are saved in `inference_metrics.npz`.
- **datasetClass arguments**: `datasetClass` now accepts only `model_classes` instead of passing whole `model`. All required additional arguments can be passed as kwargs (see an example with the "PAIReD" model).
- **Mixing of files**: Training files are now mixed before splitting in train and validation dataset. This may bring small volatility in final results but ensure robustness and convergence.

---
## [1.1.1] - MLflow for b-hive
#### Added
- **MLflow Integration**: Added MLflow tracking support for model training.
- Available both with and without torch compilation
- Automatically logs system metrics and model performance metrics with a default directory `MLflow_output` in the bhive output folder or at Vanderbilt's MLTF server if a token is exported.
- See [`README.md`](README.md) for details on usage.

---

## [1.1.0] - AN Status, LZ4 Integration & Advanced Features - 2025

Details of this version are described in the CMS Analysis Note [coming soon]().

#### Added
- **Classifier base class**: New base class [`Classifier_base`](utils/models/base_model.py) and abstract base class [`Classifier`](utils/models/abstract_base_models.py) to standardize the b-hive API and improve model consistency
- **torch.compile Support**: PyTorch 2.0 compilation for improved training performance (use `--use-torch-compile True`)
- **LZ4 data format**: Full support for LZ4-compressed data in `DatasetConstructorTask` for smaller file sizes and faster I/O
- **UParTv2 Model**: Implementation of UParT version 2 model
- **Lost Tracks inputs**: New "lost tracks" (lt) feature category for improved jet characterization
- **Adversarial Attacks**: Framework for testing model robustness (PGD, FGSM, JetFool, Optimizer-based attacks) in the [`adversarial_attacks`](utils/adversarial_attacks) module

#### Changed
- **Data Format**: LZ4 compression is now the default format for dataset processing (previously NumPy)
- **Model Interface**: All models now inherit from standardized base classes for consistent API

---

## [1.0.0] - Initial Release - 2023-12

The initial release version for the b-hive machine learning framework documented in DP note [CMS-DP-2024-020](https://cds.cern.ch/record/2896100?ln=de).

#### Added
- **Core Framework**: Law-based task orchestration system
- **Data Processing**: `DatasetConstructorTask` with `coffea_processor` for converting ROOT files to `numpy structured arrays`
- **Training Pipeline**: `TrainingTask` with reweighting and multi-epoch support
- **Inference**: `InferenceTask` for model evaluation on test datasets
- **Evaluation**: `ROCCurveTask` and `WorkingPointTask` for performance assessment
- **Model Architectures**: DeepJet, ParticleNet, ParticleTransformer implementations
- **Configuration System**: YAML-based configs for HLT, offline (and L1T) scenarios
- **Coffea Processors**: ROOT file processors for NanoAOD and DeepNTuple formats
- **Reweighting**: pT/η-based sample reweighting for balanced training


---
---

# How to Write Changelog Entries

When adding a new entry, follow these guidelines:

**What to Include:**
- **New Features**: New models, tasks, utilities, or capabilities
- **Behavior Changes**: Modifications to existing functionality that users should know about
- **Breaking Changes**: Changes that require user action (config updates, API changes, etc.)
- **Moved/Reorganized**: Files or modules relocated to different directories
- **Performance**: Significant speed or memory improvements
- **Bug Fixes**: Only notable fixes that affect user workflows

**What to Exclude:**
- Internal refactoring that doesn't affect users
- Minor code cleanup or formatting
- Documentation typos (unless they fix critical misunderstandings)

**Format:**
Use the following categories as appropriate:
- `#### Added` - New features, models, tasks
- `#### Changed` - Behavior modifications, moved files
- `#### Deprecated` - Features that will be removed in future versions
- `#### Removed` - Features that have been removed
- `#### Fixed` - Bug fixes
- `#### Performance` - Speed or memory improvements
- `#### Breaking Changes` - Changes requiring user action

---

## Template for Future Entries

```markdown
## [X.Y.Z] - Short Description - YYYY-MM

#### Added
- **Feature Name**: Brief description of what was added and how to use it

#### Changed
- **Component Name**: What changed and how it affects users
- **File Location**: If files moved, note old → new location

#### Breaking Changes
- **What broke**: Clear description of what users need to update

#### Fixed
- **Issue**: What bug was fixed and its impact

#### Performance
- **Optimization**: What was improved and expected speedup
```

