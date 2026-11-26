from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from pydantic import BaseModel, Field, validator


class BranchRoots(BaseModel):
    dual: str
    bcm: str


class AppConfig(BaseModel):
    sd_model_dir: str
    u2net_root: str
    jobs_root: str
    python_executable: str = "python"
    default_device: str = "cuda:0"
    image_response_mode: str = "base64"
    image_response_include_data_uri: bool = False
    branch_roots: BranchRoots

    @validator("sd_model_dir", "u2net_root", "jobs_root")
    def non_empty_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("path cannot be empty")
        return value

    @validator("image_response_mode")
    def valid_image_response_mode(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"path", "base64"}:
            raise ValueError("image_response_mode must be one of: path, base64")
        return normalized


class RuntimePaths(BaseModel):
    project_root: Path
    sd_model_dir: Path
    u2net_root: Path
    jobs_root: Path
    branch_roots: Dict[str, Path]


class RuntimeConfig(BaseModel):
    app: AppConfig
    paths: RuntimePaths


def load_config(config_path: Path) -> RuntimeConfig:
    # Use utf-8-sig so files with BOM and without BOM are both supported.
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    app_cfg = AppConfig(**raw)

    project_root = config_path.resolve().parent
    branch_roots = {
        "dual": _resolve_path(project_root, app_cfg.branch_roots.dual),
        "bcm": _resolve_path(project_root, app_cfg.branch_roots.bcm),
    }

    runtime = RuntimeConfig(
        app=app_cfg,
        paths=RuntimePaths(
            project_root=project_root,
            sd_model_dir=_resolve_path(project_root, app_cfg.sd_model_dir),
            u2net_root=_resolve_path(project_root, app_cfg.u2net_root),
            jobs_root=_resolve_path(project_root, app_cfg.jobs_root),
            branch_roots=branch_roots,
        ),
    )
    runtime.paths.jobs_root.mkdir(parents=True, exist_ok=True)
    return runtime


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()
