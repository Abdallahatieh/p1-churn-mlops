"""Day 6: copy churn@champion out of MLflow into models/champion for the API container.

Run: uv run python -m churn.export
"""

import json
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")

DST = Path("models/champion")


def main() -> None:
    client = MlflowClient()
    version = client.get_model_version_by_alias("churn", "champion")
    threshold = client.get_run(version.run_id).data.metrics["threshold"]

    if DST.exists():
        shutil.rmtree(DST)  # always a clean copy of the current champion
    mlflow.artifacts.download_artifacts("models:/churn@champion", dst_path=str(DST))

    # the API reads the threshold from here, so it is never hard-coded
    meta = {"model": "churn", "version": version.version, "threshold": threshold}
    (DST / "serving.json").write_text(json.dumps(meta, indent=2))
    print(f"exported churn v{version.version} to {DST}, threshold={threshold:.2f}")


if __name__ == "__main__":
    main()
