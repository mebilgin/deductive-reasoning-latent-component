# Predicting withheld cortical responses across set-inclusion and transitive reasoning tasks

Analysis V2.1 • packaging revision R1 • prepared for local review, not a public deposit.

The scientific specification and numerical references are those of V2.1. This code archive contains **no trial-level data, subject list, image volumes or demographics table**. It requires a separately authorized derivative directory. The original dataset DOI is https://doi.org/10.18112/openneuro.ds003076.v1.0.1 . A source download alone cannot replace the processed inputs. Nothing in the scripts uploads data or contacts a repository.

## Run from a new directory

Unpack the code and the separately held `inputs` as siblings. From the code folder, use a fresh environment (tested: Python 3.14.9, macOS arm64). Keep outputs private: they include unlabeled paired gains. Do not run Python with optimization (`-O`).

```sh
python3.14 -m venv ../analysis-env
PY=../analysis-env/bin/python
"$PY" -m pip install -r requirements.txt
"$PY" -B run.py ../inputs ../replay --check-only
"$PY" -B run.py ../inputs ../replay
```

`../replay` must not exist and must be outside the inputs and code folders. The runner checks the hashes in `inputs.json` twice, starts without generated results, refits the four core analyses and runs all three suites. `verified.json` is written only at the end. Check the process exit code, `tests` (9 core + 6 later analyses + 2 network checks), `locked_endpoints`, `matched_tex`, `artifact_match` and `exact_json_values`. For optional runner regression tests use `"$PY" -B test_runner.py ../inputs` (includes a full replay in a temporary directory).

- The two follow-up reports **are** fixed references (`followup/results.json`, `followup/network.json`). Both are required by the runner. Their analyses run again inside `test_report` and `test_release` and are compared at rtol 1e-7 and atol 1e-9. The package keeps the original Turkish decision notes; these were sequential exploratory analyses of the same data, not a preregistration. In particular, the matched-rank model followed the network result. To write new, separate follow-up JSONs, use `python -B followup/followup.py ../inputs ../new-results.json` and `python -B followup/netcheck.py ../inputs ../new-network.json` in the same environment with a single numerical thread. Neither destination may already exist.
- The locked numerical check uses V2.1 `expected.json` (absolute and relative tolerance 1e-7). `outputs.lock.json` holds **original file** digests. `json.lock.json` holds digests of those same references serialized with sorted keys and no whitespace, retaining array order. The old `transfer.json` ended at `}` whereas the original writer appends a final newline. This byte difference alone does not change any value. Inspect any other difference; do not reset reference files to new values. Small numerical or font differences on other platforms can change exact digests. No digest asserts scientific validity.
- `replay/generated/` contains the four JSONs, eleven LaTeX fragments and three PDF figures. Compare or copy the `.tex` and `.pdf` files to a **copy** of the manuscript's `generated/` directory. The prose and the later supplemental tables are not live formulas.

## Rebuild inputs privately, when the original derivatives are available

From this folder, set `V2` to the local processed V2 directory; do not use other versions. `../inputs-new` must not exist. The builder never changes V2 or saves a crosswalk.

```sh
"$PY" -B test_inputs.py "$V2"
"$PY" -B make_inputs.py "$V2" ../inputs-new
"$PY" -B run.py ../inputs-new ../new-replay --check-only
```

The builder verifies 29 files against `v2.lock.json`, the original matrix checksum and the combined affine/voxel digest of 67 float32 LS-S series. It re-extracts 100 parcel means per trial and compares them to the original matrix. The reduced directory contains 29 files, **not** the original 29: the atlas is omitted; `regions.npz` replaces the need for the atlas and the 67 series at replay. It stores only numeric trial-by-region means in 6, 8 and 10 mm spheres, coverage, extraction errors and a digest. `additional()` recalculates regional contrasts from these means. Under this route, `n_files`, `maximum_error` and `image_aggregate` describe the earlier extraction, not a new scan of images. The image checks require the full V2 tree and `make_inputs.py`.

The copy contains selected fields, only reasoning events and only the used three-factor score rows. Stimulus text is replaced by total character length and a digest of the four strings, retaining equality and length checks. File paths and original participant labels are not retained. New labels are order-preserving so that sorted folds, tensor indices and regression contrasts do not change. Unchanged trial values and order make linkage possible. **Pseudonymization is not anonymization or permission to distribute.** The code-only archive, local input copy and private replay directory serve different purposes.

## Sample description (separate from model fitting)

The public age table is not bundled or used in fitting. To verify the aggregate age summary with V2, download the unmodified `participants.tsv` for snapshot 1.0.1 (https://raw.githubusercontent.com/OpenNeuroDatasets/ds003076/1.0.1/participants.tsv). The field is age at the first study session, per `participants.json`. Run `"$PY" -B sample.py "$V2" /path/to/participants.tsv` or `test_sample.py` with the same arguments. The check requires exact release hashes, one public row per participant and exact set equality with the retained sample. It reports only the range, mean and sample SD for the full group.

## Scope and interpretation

* `compute.py` recomputes the four aggregate JSON files. `transfer.json` holds the main outer folds, selection sensitivities, deletion intervals and anonymous paired gains. `secondary.json` holds fixed score contrasts, associations, rank diagnostics and tensor checks. `additional.json` holds direct voxel-sphere comparisons, metric reconciliation, matched within-task and four-factor checks. `sensitivity.json` holds training-only exclusions, PCA1, omission prediction and crossed log-RT fits, including warnings.
* `test_release.py` includes hidden-column isolation, eligibility, keyed numerical agreement, regression, imaging, sensitivity and rendering checks. `render.py` writes the figure PDFs and LaTeX fragments used by `main.tex`. Generated values are not pooled over participants unless explicitly stated. Positive gains favor FA3, including the reversed sign for Brier loss. `S_T` means training on S and testing on T. The 16-row paired graph uses a separate fit, not a subset of the 17-person fits.
* Full reconstruction in original beta units is not conditional prediction. The former sees every parcel. In `transfer.json`, `gain` means the increment in hidden-half R² over the calibrated mean; `over1` compares it to FA1 instead. `ntrials`, `nrt` are totals; `ntest`, `rt_n` are per-person averages. `accplus` averages Brier loss over people, whereas `pooled_accplus` averages over trials. AUC is missing for a person with no evaluable strata (counts recorded in `*_n`); all main participants have all strata. No accuracy endpoint is computed for the correct-only subset.

## Boundaries and provenance

The earlier full article used an obsolete matrix. Do not merge its numbers, whole-run joint scaling, stimulus coding claims or figures into this version. `old70` in the code is a bridge that uses the current float32 inputs with the earlier no-FAIL-person and 70-item selection; it is **not** a reference to old images. First-level preprocessing, trial beta estimation, actual presentation logs and an independent cohort are outside this reproduction. Missing input files for those stages are not imputed.

Run-wise likelihood/reconstruction and the 52-split/500-bootstrap summaries use archived tables, not a fresh search. The pooled score fit is recomputed and compared up to sign. Tucker cell means and reconstruction scores are recalculated against the archived predictions, not reoptimized. To reconstruct the archived upstream specification only, the V2 script `scripts/10_tucker_decomposition.py` needs the following arguments (the original batch launcher omitted the final flag):

```text
--run-name tucker_secondary_convergent_final --tensor-types load validity polarity
--min-trials-per-cell 2 --rank-grid small --n-random-inits 20 --max-iter 1000
--random-state 42 --drop-subjects-missing-task
```

That upstream step is not invoked by this package. Run it only in a disposable copy of the original environment, not on the locked inputs. The mixed-model diagnostics are sensitivities, not a rule for replacing the clustered model. Optimizer warnings are retained in the aggregate output and discussed in the Supplement.

