# Predicting withheld cortical responses across set-inclusion and transitive reasoning tasks

**Analysis V2.1 · reproducibility code**

Muhammed Bilgin, Independent Researcher, Istanbul, Türkiye

This directory accompanies the manuscript. The computational release remains V2.1 (code package R1); R2 concerns authorship, ethical context and access statements. No new model was selected. The numerical reference files in `code/` are checks, not the raw or processed trial data.

The `code/` directory is the unchanged, checksum-verified review package. The local-review wording inside its README describes how that package was prepared. Only the code and aggregate references are shared here; the processed inputs are separate.

## Which files belong to the paper?

- Source: [OpenNeuro ds003076, version 1.0.1](https://doi.org/10.18112/openneuro.ds003076.v1.0.1), *Brain Correlates of Deductive Reasoning in Adults*. See the [release record](https://raw.githubusercontent.com/OpenNeuroDatasets/ds003076/1.0.1/dataset_description.json) for the CC0 dedication and citation request.
- This version uses 1,149 of 1,206 trials from 17 adults. The primary outcome is the gain in prediction of **hidden** parcels over a calibrated visible-parcel mean. The training task and the target task differ. The analysis of task attributes and behavior uses all target parcels. A positive spatial gain does not establish the presence of a shared logical code.
- The repository root at [the earlier revision](https://github.com/mebilgin/deductive-reasoning-latent-component/tree/569ef6e471b90a7e760e179ae4ad0ef860582277) contains a different workflow. In particular, its `metadata_schaefer100_qc.csv` retains 1,187 trials under `usable_main`. Its compatibility matrix is not the input used here, even after accounting for simple standardization. Do not substitute those files, rename a matrix or reset the checksums to bypass the input checks.

## Access and checks

The source dataset is public. The processed inputs are not bundled in this code directory. A direct OpenNeuro download or the legacy repository alone does **not** suffice for a numerical refit. The controlled input manifest is [`code/inputs.json`](code/inputs.json); [`code/v2.lock.json`](code/v2.lock.json) documents the full upstream derivatives used for image validation. See the accompanying manuscript for the scope of data availability. No participant-level data or crosswalk should be committed here.

For instructions, requirements, tests, and interpretation of individual outputs, see [`code/README.md`](code/README.md). In an environment matching [`code/requirements.txt`](code/requirements.txt), with the correct inputs outside the repository, run from the `paper-v2.1` folder:

```sh
python -B code/run.py "$INPUTS" "$NEW_OUTPUT_DIR" --check-only
python -B code/run.py "$INPUTS" "$NEW_OUTPUT_DIR"
```

Both variables must be set to explicit absolute paths. The output directory must be new and outside the code and data trees. Keep inputs and output trees private. Running the analysis does not re-estimate trial betas from raw scans. With the original derivatives, the builder re-extracts regional summaries from beta images. With the smaller package, the analysis recalculates contrasts from those summaries, not from images.
