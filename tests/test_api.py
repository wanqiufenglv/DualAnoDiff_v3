import json
from pathlib import Path

from fastapi.testclient import TestClient

from api_service.app import create_app


def _write_config(tmp_path: Path) -> Path:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "sd_model_dir": str(tmp_path / "sd"),
                "u2net_root": str(tmp_path / "u2net"),
                "jobs_root": str(tmp_path / "jobs"),
                "python_executable": "python",
                "default_device": "cpu",
                "branch_roots": {
                    "dual": str(tmp_path / "dual"),
                    "bcm": str(tmp_path / "bcm"),
                },
            }
        ),
        encoding="utf-8",
    )
    for name in ["sd", "u2net", "dual", "bcm"]:
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    return cfg_file


def test_create_job_and_get_status(tmp_path: Path):
    cfg = _write_config(tmp_path)
    app = create_app(cfg, start_worker=False)

    client = TestClient(app)
    response = client.post(
        "/v1/jobs/generate",
        json={
            "branch": "dual",
            "mvtec_name": "hazelnut",
            "anomaly_name": "hole",
            "checkpoint_path": str(tmp_path / "checkpoint"),
            "num_images": 1,
            "num_inference_steps": 10,
            "guidance_scale": 2.5,
            "prompt_blend": "a vfx with sks",
            "prompt_fg": "sks",
        },
    )
    assert response.status_code == 200

    job_id = response.json()["job_id"]
    status_response = client.get(f"/v1/jobs/{job_id}")
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "queued"


def test_upload_job_accepts_files(tmp_path: Path):
    cfg = _write_config(tmp_path)
    app = create_app(cfg, start_worker=False)
    client = TestClient(app)

    files = [
        (
            "files",
            ("pytorch_lora_weights.bin", b"fake", "application/octet-stream"),
        )
    ]
    data = {
        "branch": "dual",
        "mvtec_name": "hazelnut",
        "anomaly_name": "hole",
        "num_images": "1",
        "num_inference_steps": "10",
        "guidance_scale": "2.5",
        "prompt_blend": "a vfx with sks",
        "prompt_fg": "sks",
    }

    response = client.post("/v1/jobs/generate/upload", data=data, files=files)
    assert response.status_code == 200
