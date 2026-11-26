from pathlib import Path

from api_service.config import load_config


def test_load_config(tmp_path: Path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        """
{
  "sd_model_dir": "./sd",
  "u2net_root": "./u2net",
  "jobs_root": "./jobs",
  "python_executable": "python",
  "default_device": "cpu",
  "branch_roots": {
    "dual": "./dual",
    "bcm": "./bcm"
  }
}
""".strip(),
        encoding="utf-8",
    )

    runtime = load_config(cfg_file)

    assert runtime.paths.jobs_root.exists()
    assert runtime.paths.branch_roots["dual"].name == "dual"
    assert runtime.paths.branch_roots["bcm"].name == "bcm"
