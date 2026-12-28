# Go2 World-Model Reliability Dashboard

A read-only Streamlit app for inspecting saved Go2 world-model artifacts. It does not train models, start MuJoCo, or modify the research dataset.

## Included views

- Saved ensemble ID/OOD evaluation metrics.
- Ensemble and Visual JEPA MPC decision logs.
- Candidate predicted costs and twist-command sequences.
- Per-candidate uncertainty proxies and their limitations.
- MuJoCo oracle costs and finite-set regret only when complete replay results exist.
- Dataset and experiment provenance.

This first web prototype visualizes saved decisions; it does not perform live model inference. That keeps the app small and avoids uploading the multi-gigabyte HDF5 dataset or model checkpoints.

## 1. Package the existing Kaggle run

In the Kaggle notebook, after restoring the repository and defining ROOT and OUT:

~~~python
from pathlib import Path
import subprocess, sys

ROOT = Path("/kaggle/working/go2-wm")
OUT = ROOT / "outputs/research/poc_20261227T102259Z"
assert OUT.is_dir(), f"Missing experiment output: {OUT}"

subprocess.run([
    sys.executable,
    str(ROOT / "scripts/package_dashboard_artifacts.py"),
    "--source", str(OUT),
    "--output", str(ROOT / "dashboard_bundle"),
], check=True)
~~~

Inspect the bundle:

~~~bash
du -sh dashboard_bundle
find dashboard_bundle -maxdepth 3 -type f -printf '%p %k KB\n'
cat dashboard_bundle/run_metadata.json
~~~

The packager copies only small decision JSONL files and JSON reports into a separate folder. It does not copy, rewrite or delete the original HDF5 dataset, manifest, PPO checkpoint or model checkpoints. If the output folder contains oracle JSONL, those files are copied as optional evidence.

## 2. Test locally

~~~bash
python -m pip install -r dashboard/requirements.txt
GO2_WM_ARTIFACTS_DIR="$PWD/dashboard_bundle" streamlit run dashboard/app.py
~~~

## 3. Host the artifact bundle

Do not commit the HDF5 dataset, model checkpoints, PPO checkpoint or private simulator artifacts to this Git repository.

Create a separate Hugging Face Dataset repository, preferably private, and upload the contents of dashboard_bundle while preserving this structure:

~~~text
manifest.json
run_metadata.json
metrics/
  ensemble_metrics.json
decisions/
  ensemble_decisions_test_id.jsonl
  ensemble_decisions_test_ood.jsonl
  visual_jepa_decisions_test_id.jsonl
  visual_jepa_decisions_test_ood.jsonl
oracle/                       # optional
  ...
~~~

Upload through the Hugging Face web UI or CLI. Do not upload the original HDF5 shard or model checkpoints for this dashboard version. Restrict access if the decision records are not intended for public release.

## 4. Deploy on Streamlit Community Cloud

1. Open Streamlit Community Cloud and connect the GitHub account with access to jamiul-999/go2-wm.
2. Create an app from branch prototype/web-dashboard.
3. Set the app file path to dashboard/app.py.
4. Use dashboard/requirements.txt as the dependency file if prompted.
5. In app Settings → Secrets, add:

~~~toml
HF_DATASET_REPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_DATASET_REPO"
HF_TOKEN = "hf_..."
~~~

6. Deploy. The app downloads only the allowlisted dashboard files from the dataset repository. For a public dataset repository, HF_TOKEN can be omitted.

Never commit access tokens to Git.

## 5. Local artifact mode

If you do not want to use Hugging Face, put dashboard_bundle on the app host and set:

~~~text
GO2_WM_ARTIFACTS_DIR=/absolute/path/to/dashboard_bundle
~~~

Local artifacts take precedence over Hugging Face configuration.

## Scientific status and caveats

- The recorded ensemble metrics are preliminary: two episodes per test split.
- Visual JEPA training and decision generation are represented separately from the numeric Gaussian ensemble.
- Ensemble disagreement is an uncertainty proxy, not calibrated decision risk.
- Oracle replay/regret, risk-aware intervention and physical Go2 validation remain pending unless corresponding verified artifacts are added.
- Oracle regret is relative to the finite candidate set, not global optimality.

## Troubleshooting

- **No bundle:** package it and set GO2_WM_ARTIFACTS_DIR, or configure the Hugging Face dataset secrets.
- **No decisions:** check that the source folder contains the generated *_decisions_*.jsonl files.
- **No regret data:** expected until complete candidate costs exist for the same decision IDs.
- **Hugging Face access denied:** verify the dataset repo ID and read permission on the token.
