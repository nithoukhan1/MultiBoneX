# Local, GitHub and Kaggle workflow

See the [dated protocol supplement](PROTOCOL_SUPPLEMENT.md) for the closest implementation, the additional comparator and checkpoint archiving.

Use this repository for code, protocols, small run records and notebooks. Keep downloaded image releases in the parent project workspace. The local planning copy is in the project subfolder `classification-study`. The suggested layout below shows the planned implementation directories as well as the current documents.

~~~text
README.md
docs/              study plan, literature, tracker and operations
configs/           versioned model and experiment YAMLs
src/               data, models, train, predict, evaluate, plot
scripts/           manifest verification, smoke checks and run packaging
notebooks/         thin Kaggle launch notebooks by experiment
runs/<run-id>/     config, receipt, metrics, executed notebook or its verified link
reports/           generated comparison tables and figures
~~~

**Source of truth.** GitHub is the shared history. For implementation establish a normal local clone of the existing repository in the workspace and sync before editing. Local radiographs and Kaggle credentials stay outside Git. Track compact summaries and reproducible source. Store large checkpoint archives in private, versioned Kaggle outputs with artifact hashes. Treat publication of medical images or reconstructable figure examples according to source terms.

### One experiment from start to finish

1. Create an entry in the tracker before training. State the scientific question, comparator, model, seed, data partition, metrics, stopping rule, expected output files, and status. Use IDs such as B5-S17. For a retry create a new attempt under the same ID and retain earlier evidence.
2. Implement and smoke-test locally, commit config, notebook and code to GitHub, and record the exact commit SHA. The notebook must check out this SHA. Record any outside initialization, pretrained weights, and dependency versions. Run the initial Kaggle preflight and compare its release fingerprint before fitting a model.
3. Attach the user's versioned Kaggle dataset to a notebook. Select a GPU for training and enable Internet if required for the public clone or pretrained weights. Pin the input dataset version, ideally through the saved notebook version metadata. V2 image root on the supplied mount is `/kaggle/input/datasets/nithoukhan1/multibonex/MultiBoneX_V2/dataset`. V1 is unnecessary for main V2 runs.
4. Launch via **Save Version → Save & Run All** so execution continues in the background. One saved version corresponds to one run or a documented, deterministic batch of run IDs. Run from a clean notebook session and write only under `/kaggle/working`. Capture the printed run ID and saved version URL. Keep a resumable checkpoint for interrupted training.
5. The notebook captures input hashes and counts; resolved config, Git SHA, dirty-tree check, command, random seeds and environment; loss/metric logs, best epoch, checkpoints, timing; validation or locked-test predictions, metrics and intervals; output manifest with sizes and SHA-256. Use stable relative image IDs and restrict private artifacts according to source terms. Never place API tokens or local machine paths in published logs.
6. Download the executed notebook and run archive. Verify archive readability, required members, SHA-256 and agreement of counts/seed/config with the run entry. Recompute summary metrics from saved predictions. Record failed and interrupted runs and diagnosis. Promote to verified only after this check. Commit the notebook or a scrubbed copy with the immutable original link, compact summaries, and ledger entry. Archive large binaries outside Git.
7. Select models using development results, then make a dated freeze record with checkpoint IDs, threshold values, exclusion lists and scoring script SHA. Kaggle final-test notebooks load frozen checkpoints and write new evaluation receipts. Generate tables and figures from those prediction files. Any post-freeze change gets a dated amendment and an exploratory label.

### Planned Kaggle launcher interface

The following illustrates the interface to implement in the code milestone. The training command becomes runnable when the CLI and configs are committed.

~~~bash
git clone https://github.com/nithoukhan1/MultiBoneX.git /kaggle/working/repo
cd /kaggle/working/repo
git checkout --detach "$COMMIT_SHA"
git rev-parse HEAD
python -m src.train --config configs/B5.yaml --seed 17 --data-root /kaggle/input/datasets/nithoukhan1/multibonex/MultiBoneX_V2/dataset --output /kaggle/working/B5-S17
~~~

Set COMMIT_SHA to the recorded immutable SHA in the launcher settings. Commit a clean launcher first; inject the chosen training SHA as a visible run parameter to avoid embedding a commit's own hash in itself. Use subprocess with failure checking in notebook cells. Record versioned Kaggle source snapshots if platform connectivity or dependency availability changes.

### Receipt fields

`run_id, attempt, question, comparator, stage, model, config_path, code_sha, dataset_version, manifest_sha, split_sha, seed, software, accelerator, weights_sha, start_utc, end_utc, best_epoch, validation_metric, threshold, output_manifest_sha, kaggle_version_url, executed_notebook, metrics_file, verification, disposition`.

Status vocabulary: **planned → running → downloaded → verified**. Also use **failed**, **interrupted**, or **superseded**, each with a reason. A completed Kaggle execution verifies execution only. The scientific conclusion is recorded separately.
