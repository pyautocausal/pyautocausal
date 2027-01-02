# Changelog

## 0.2.2 — 2027-01-01 unbalanced staggered DiD & notebook export fixes

### Callaway & Sant'Anna unbalanced panel & routing fixes
- Preserved `pre_process_did`'s resolved `dp['panel']` flag in `ATTgt.__init__` and checked whether panels are actually balanced before switching to the unbalanced repeated-cross-section path, fixing unbalanced staggered panels while retaining balanced-panel estimation.
- Fixed the pre-period outcome-regression influence-function sign error in `drdid_rc` (`inf_treat_or_post - inf_treat_or_pre` and `inf_cont_or_post - inf_cont_or_pre`).
- Replaced `data.groupby(idname).mean().reset_index()` in `compute_aggte` with `data.drop_duplicates(subset=[idname]).reset_index(drop=True)`, preventing pandas 2.x crashes on non-numeric columns in unbalanced panels.
- Added `na_rm: Optional[bool] = None` to `CallawaySantAnnaEstimator` (defaulting to `False` on balanced panels and `True` on unbalanced panels) and surfaced `is_balanced_panel`, `never_treated_effective_units`, `na_rm`, and `dropped_gt_cells` in `diagnostics`.
- Exposed `min_never_treated_units(n_controls)` (`n_controls + 6`) and aligned `CallawaySantAnnaEstimator`, `has_sufficient_never_treated_units`, and `create_panel_graph()` (`_has_never_treated_spec`) so panels with fewer than `n_controls + 6` effective never-treated units cleanly route to `not_yet_treated` with an informative error citing `control_group='not_yet_treated'`.

### Notebook & artifact export fixes
- Fixed `export_outputs()` snapshot naming so `data_filename="data.csv"` writes `data.csv` + `data.parquet` (instead of `data.csv.parquet`) and `data_filename="*.parquet"` writes only Parquet without overwriting it with CSV.
- Updated `NotebookExporter` Executive Summary rendering to list all non-event-study arm/comparison effects (up to 15 rows per node with a `... and N more` note) while keeping event-study / group-time panels concise with `primary_effect` and a dynamic/group effect count note.

## 0.2.1 — 2027-01-01 panel/SynthDID fixes & notebook export overhaul

### Panel & Synthetic Control fixes
- Fixed SynthDID Algorithm 4 placebo SE weight leakage (donor/time weights are now re-estimated per placebo draw) and added small-donor `InferenceStatus.PARTIAL` warnings.
- Preserved explicit empty control lists (`controls=[]`) across panel DiD and Synthetic Control estimators without auto-sweeping post-treatment columns.
- Validated Callaway & Sant'Anna `control_group` handling and automatically routed single-never-treated panels to `not_yet_treated` when needed.

### Notebook export & result presentation
- Added `functools.partial`, `Path`, `Enum`/`Flag`, and portable dataclass serialization in `NotebookExporter`, plus configurable `portable_packages` for clean imports instead of source inlining.
- Added Executive Summary Markdown tables, dynamic CI-level headers (`_uniform_ci_pct`), Markdown/HTML escaping, rich `EstimationResult.to_markdown()` / `_repr_html_()`, and deduplicated collapsible `<details>` provenance output.
- Hardened Parquet replay dtype verification, `.parquet` `data_path` loading, `__main__` AST bound-name hygiene, and cycle detection during context serialization.

## 0.2.0 — 2026-12-31 architecture refactor & extensibility release

### Breaking changes

- Removed deprecated legacy shims and scaffolding: `pyautocausal.orchestration.simple_graph`, `pyautocausal.persistence.yaml_codec`, `pyautocausal.persistence.parameter_mapper` (`@make_transformable`), `@expose_in_notebook`, `pyautocausal.data_validation`, `pyautocausal.data_cleaning`, `pyautocausal.data_cleaner_interface`, and `pyautocausal.causal_methods.double_ml`.
- Renamed `pyautocausal.pipelines.example_graph` to modular `pyautocausal.pipelines` (`base`, `cross_sectional`, `panel`); use `from pyautocausal import create_panel_graph, create_cross_sectional_graph`.
- `ExecutableGraph` now composes an internal `nx.DiGraph` (`graph.networkx_graph`) instead of inheriting from `nx.DiGraph`.
- Moved `nbformat` into the optional `notebooks` extra (`pip install 'pyautocausal[notebooks]'`). Base installs support estimation, artifact sinks, and headless export (`export_outputs(..., headless=True)`).

### New architecture & extensibility

- **Core contracts & registries (`pyautocausal.core`):** Added `DatasetSchema`, `CausalSpec`, canonical `EstimationResult` / `EffectEstimate` / `InferenceStatus`, and extensible `PluginRegistry` instances (`ESTIMATOR_REGISTRY`, `PIPELINE_REGISTRY`, `SINK_REGISTRY`, `DATA_STEP_REGISTRY`) with `importlib.metadata` entry-point discovery.
- **Consolidated data preparation (`pyautocausal.data`):** Unified validation and cleaning into composable `DataStep` / `DataPrepPipeline` stages alongside the `AutoCleaner` facade.
- **Modular estimators & isolated backends (`pyautocausal.estimators`, `pyautocausal._backends`):** Split monolithic estimators into dedicated modules (`ols`, `panel`, `staggered_did`, `dml`, `uplift`, `synthetic`) returning canonical `EstimationResult` objects, with capability-driven summary formatting (`format_estimation_summary`) and plotting (`plot_estimation_result`).
- **Decoupled orchestration & persistence:** Added `RunResult` snapshots (`graph.run(...)`), multi-way `RouterNode`, `ExecutionHook` / `BaseExecutionHook`, `RetryPolicy` (exponential backoff with `on_node_retry` hook callbacks and provenance `retry_count`), consumer-settled memory eviction (`retain_result=False` with provenance `result_released`), `ArtifactSink` (`LocalFileSink`, `MemorySink`, `CompositeSink`), `ExecutableGraph.replace_node()`, headless `export_outputs()`, and lazy `pyautocausal.datasets` loaders (`load_*()`).
- **Packaging & runtime support:** Expanded supported Python versions to **3.10–3.14** and widened upper dependency bounds (`pyarrow`, `scikit-learn`, `doubleml`, `statsmodels`, `linearmodels`) for compatibility with modern scientific Python environments.

## 0.1.2 — 2026-10-12 correctness release

Correction notes, the wheel and source archive are available in the [GitHub release](https://github.com/pyautocausal/pyautocausal/releases/tag/v0.1.2). GitHub and PyPI publication are separate; use the installation instructions in the [README](README.md#installation) to obtain this corrected version.

Re-run affected analyses produced with 0.1.0 or 0.1.1. Both versions were already published before these corrections; key estimator files in the published 0.1.1 source distribution match the reviewed baseline. Existing test success did not rule out the numerical and export errors corrected here. Saved reports are not automatically rewritten.

### Results that can change

- Cross-sectional treatment coding preserves 0/1 meaning instead of reversing it based on the first row. Other encodings require an explicit treated value.
- Default cleaning retains numeric controls, including binary covariates. IDs, time and conventional design metadata are excluded from automatic control selection. Unsupported automatic categorical-control inference fails explicitly, and generated design columns cannot overwrite selected controls.
- Synthetic DiD consistently uses the count of pretreatment periods. Panel validation, weighting, uncertainty calculations and plotted effect paths have been reviewed against the reference implementation. Artificial random plot variation is removed.
- Synthetic-control predictors are scaled across units, and the fitting loss compares matching predictor dimensions. Outcome-only specifications now work; balance diagnostics explicitly report when no adjustment covariates are available.
- Synthetic control sorts the panel before constructing matrices, honors the selected predictor list and retains fractional treatment times. Placebos retain the best feasible fit and raise an explicit error if every optimization attempt fails.
- Callaway–Sant’Anna receives requested covariates and retains the requested comparison-group mode. Explicit empty control lists are respected. Multiplier-bootstrap inference uses a recorded local seed, so repeated runs and notebook exports reproduce the same uncertainty estimates without changing global random state.
- Callaway–Sant’Anna retains point estimates for zero-variance effects and labels unavailable uncertainty in summaries, plots and provenance. It does not report zero-width bands as valid inference.
- Never-treated units no longer receive a spurious event-period-zero treatment dummy.
- Event-study plots distinguish the actual reference period from estimated zero effects, retaining confidence intervals for the latter.
- Uplift models no longer balance away arm-specific probability differences or manufacture heterogeneity. Unsupported meta-learner intervals are explicitly unavailable. Average-effect inference is distinguished from CATE predictions.
- Time cleaning preserves intraday precision and records the original mapping. Cleaning failures propagate; changed samples are audited and revalidated.
- Missingness thresholds use each column's original sample denominator consistently. Direct specification validation detects Boolean and unsigned treatment reversals.

### Execution and output

- Graph merges preserve branch classifications and argument bindings; joins made ready by skipped paths execute deterministically. Conditions are evaluated once. Graph reuse requires an explicit reset.
- Alternative predecessor arguments and branch prerequisites are validated.
- Explicit optional-argument bindings cannot overwrite required run-context inputs. Notebook replay preserves supported scientific data types and rejects ambiguous single-file loading for multiple external inputs.
- Figure persistence saves the requested figure. Scalar/list/NumPy JSON values are handled consistently, with explicit non-finite-value behavior.
- Notebook exports include execution diagnostics and provenance and use the intended interpreter for execution. Experimental or unavailable inference remains visible.
- Compact HTML hides tagged implementation inputs while executing the code and retaining its results. Export failures propagate and record their stage separately from estimation status.
- DataFrame notebook exports use a verified typed snapshot, preventing CSV inference from collapsing distinct identifiers or changing timestamps/categories. Aware datetime replay preserves the original instant and timezone offset.

### Installation and maintenance

- Notebook execution and DoubleML have documented installation extras. The DoubleML wrapper uses proper data objects, fold-local preprocessing, reproducible cross-fitting and the library’s confidence-interval API.
- Dependency bounds exclude scikit-learn versions incompatible with the selected DoubleML API; fresh installed wheels exercise an actual fit.
- The advertised PENN dataset loads correctly.
- CI covers Python 3.10–3.12, base/all-extra installed wheels and separate scientific benchmarks.
- Quickstarts, example data paths, data policies and issue acceptance criteria are documented. Examples no longer fill missing covariates with an arbitrary sentinel.

This release remains alpha software. Passing the included benchmarks supports the tested designs; it does not establish identification or statistical validity for every application. See [methods and limitations](docs/causal-methods.md).
