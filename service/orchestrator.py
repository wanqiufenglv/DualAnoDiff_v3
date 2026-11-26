from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List

from .config import RuntimeConfig
from .job_store import JobStore
from .schemas import Branch, JobStatus


class JobOrchestrator:
    def __init__(self, config: RuntimeConfig, store: JobStore):
        self._config = config
        self._store = store
        self._sync_logs: Dict[str, List[str]] = {}

    def process(self, job_id: str) -> None:
        job = self._store.get(job_id)
        if not job:
            return

        try:
            self._store.set_status(job_id, JobStatus.running)
            self._prepare_dirs(job_id)

            req = job.request
            branch = Branch(req["branch"])
            task_type = req.get("task_type", "generate")

            if task_type == "img2img":
                output_image_dir = self._store.job_dir(job_id) / "outputs" / "image"
                self._run_img2img_generation(
                    job_id=job_id,
                    branch=branch,
                    output_image_dir=output_image_dir,
                    req=req,
                )
            else:
                checkpoint_path = self._resolve_user_path(req["checkpoint_path"])
                if not checkpoint_path.exists():
                    raise FileNotFoundError(f"checkpoint_path not found: {checkpoint_path}")

                output_image_dir = self._store.job_dir(job_id) / "outputs" / "image"
                output_fg_dir = self._store.job_dir(job_id) / "outputs" / "fg"
                output_mask_dir = self._store.job_dir(job_id) / "outputs" / "mask"

                self._run_generation(
                    job_id=job_id,
                    branch=branch,
                    checkpoint_path=checkpoint_path,
                    output_image_dir=output_image_dir,
                    output_fg_dir=output_fg_dir,
                    req=req,
                )
                self._run_u2net(job_id=job_id, input_dir=output_fg_dir, output_dir=output_mask_dir, req=req)

            manifest = self._build_manifest(job_id)
            (self._store.job_dir(job_id) / "result_manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            self._store.set_status(job_id, JobStatus.succeeded)
        except Exception as exc:
            self._store.append_log(job_id, f"[ERROR] {exc}")
            self._store.set_error(job_id, str(exc))
            self._store.set_status(job_id, JobStatus.failed)

    def run_sync_generate(self, req: Dict[str, Any]) -> Dict[str, Any]:
        request_id = req.get("request_id") or uuid.uuid4().hex
        self._sync_logs[request_id] = []
        self._prepare_dirs(request_id)

        branch = Branch(req["branch"])
        checkpoint_path = self._resolve_user_path(req["checkpoint_path"])
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"checkpoint_path not found: {checkpoint_path}")

        output_image_dir = self._store.job_dir(request_id) / "outputs" / "image"
        output_fg_dir = self._store.job_dir(request_id) / "outputs" / "fg"
        output_mask_dir = self._store.job_dir(request_id) / "outputs" / "mask"

        self._run_generation(
            job_id=request_id,
            branch=branch,
            checkpoint_path=checkpoint_path,
            output_image_dir=output_image_dir,
            output_fg_dir=output_fg_dir,
            req=req,
        )
        self._run_u2net(job_id=request_id, input_dir=output_fg_dir, output_dir=output_mask_dir, req=req)

        manifest = self._build_manifest(request_id)
        manifest["request_id"] = request_id
        manifest["logs"] = self._sync_logs.pop(request_id, [])
        return manifest

    def run_sync_img2img(self, req: Dict[str, Any]) -> Dict[str, Any]:
        request_id = req.get("request_id") or uuid.uuid4().hex
        self._sync_logs[request_id] = []
        self._prepare_dirs(request_id)

        branch = Branch(req["branch"])
        output_image_dir = self._store.job_dir(request_id) / "outputs" / "image"
        self._run_img2img_generation(
            job_id=request_id,
            branch=branch,
            output_image_dir=output_image_dir,
            req=req,
        )

        manifest = self._build_manifest(request_id)
        manifest["request_id"] = request_id
        manifest["logs"] = self._sync_logs.pop(request_id, [])
        return manifest

    def _prepare_dirs(self, job_id: str) -> None:
        job_dir = self._store.job_dir(job_id)
        for relative in [
            "inputs",
            "work",
            "logs",
            "outputs/image",
            "outputs/fg",
            "outputs/mask",
        ]:
            (job_dir / relative).mkdir(parents=True, exist_ok=True)

    def _run_generation(
        self,
        job_id: str,
        branch: Branch,
        checkpoint_path: Path,
        output_image_dir: Path,
        output_fg_dir: Path,
        req: Dict[str, Any],
    ) -> None:
        python_executable = self._config.app.python_executable
        runner_name = "dual_runner.py" if branch == Branch.dual else "bcm_runner.py"
        runner_path = self._config.paths.project_root / "service" / "runners" / runner_name
        branch_root = self._config.paths.branch_roots[branch.value]

        cmd = [
            python_executable,
            str(runner_path),
            "--branch-root",
            str(branch_root),
            "--sd-model-dir",
            str(self._config.paths.sd_model_dir),
            "--checkpoint-path",
            str(checkpoint_path),
            "--output-image-dir",
            str(output_image_dir),
            "--output-fg-dir",
            str(output_fg_dir),
            "--num-images",
            str(req["num_images"]),
            "--num-inference-steps",
            str(req["num_inference_steps"]),
            "--guidance-scale",
            str(req["guidance_scale"]),
            "--prompt-blend",
            req["prompt_blend"],
            "--prompt-fg",
            req["prompt_fg"],
            "--device",
            req.get("device") or self._config.app.default_device,
        ]
        if req.get("seed") is not None:
            cmd.extend(["--seed", str(req["seed"])])

        self._run_subprocess(job_id=job_id, cmd=cmd, cwd=branch_root, stage=f"generate-{branch.value}")

    def _run_img2img_generation(
        self,
        job_id: str,
        branch: Branch,
        output_image_dir: Path,
        req: Dict[str, Any],
    ) -> None:
        python_executable = self._config.app.python_executable
        runner_path = self._config.paths.project_root / "service" / "runners" / "img2img_runner.py"
        branch_root = self._config.paths.branch_roots[branch.value]

        input_image_path = self._resolve_user_path(req["input_image_path"])
        if not input_image_path.exists():
            raise FileNotFoundError(f"input_image_path not found: {input_image_path}")

        cmd = [
            python_executable,
            str(runner_path),
            "--branch-root",
            str(branch_root),
            "--sd-model-dir",
            str(self._config.paths.sd_model_dir),
            "--input-image",
            str(input_image_path),
            "--output-image-dir",
            str(output_image_dir),
            "--prompt",
            req["prompt"],
            "--strength",
            str(req["strength"]),
            "--guidance-scale",
            str(req["guidance_scale"]),
            "--num-inference-steps",
            str(req["num_inference_steps"]),
            "--num-images",
            str(req["num_images"]),
            "--device",
            req.get("device") or self._config.app.default_device,
        ]

        if req.get("negative_prompt"):
            cmd.extend(["--negative-prompt", str(req["negative_prompt"])])
        if req.get("seed") is not None:
            cmd.extend(["--seed", str(req["seed"])])

        checkpoint_path_value = req.get("checkpoint_path")
        if checkpoint_path_value:
            checkpoint_path = self._resolve_user_path(checkpoint_path_value)
            if checkpoint_path.exists():
                cmd.extend(["--checkpoint-path", str(checkpoint_path)])
            else:
                self._safe_append_log(
                    job_id,
                    f"[WARN] checkpoint_path not found, fallback to base model: {checkpoint_path}",
                )

        self._run_subprocess(job_id=job_id, cmd=cmd, cwd=branch_root, stage=f"img2img-{branch.value}")

    def _run_u2net(self, job_id: str, input_dir: Path, output_dir: Path, req: Dict[str, Any]) -> None:
        python_executable = self._config.app.python_executable
        runner_path = self._config.paths.project_root / "service" / "runners" / "u2net_mask_runner.py"
        model_name = "u2net"
        model_path = self._config.paths.u2net_root / "saved_models" / model_name / f"{model_name}.pth"
        if not model_path.exists():
            self._safe_append_log(
                job_id,
                f"[WARN] U2Net model not found, skip mask generation: {model_path}",
            )
            return

        cmd = [
            python_executable,
            str(runner_path),
            "--u2net-root",
            str(self._config.paths.u2net_root),
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--model-name",
            model_name,
        ]
        if (req.get("device") or self._config.app.default_device).startswith("cuda"):
            cmd.extend(["--device", req.get("device") or self._config.app.default_device])

        self._run_subprocess(job_id=job_id, cmd=cmd, cwd=self._config.paths.u2net_root, stage="u2net-mask")

    def _run_subprocess(self, job_id: str, cmd: List[str], cwd: Path, stage: str) -> None:
        self._safe_append_log(job_id, f"[RUN] {stage}: {' '.join(cmd)}")
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        assert process.stdout is not None
        for line in process.stdout:
            text = line.rstrip("\n")
            if text:
                self._safe_append_log(job_id, f"[{stage}] {text}")

        rc = process.wait()
        if rc != 0:
            raise RuntimeError(f"{stage} failed with exit code {rc}")

    def _build_manifest(self, job_id: str) -> Dict[str, Any]:
        outputs_root = self._store.job_dir(job_id) / "outputs"
        return {
            "job_id": job_id,
            "status": "succeeded",
            "image": self._collect_files(job_id, outputs_root / "image", "image"),
            "fg": self._collect_files(job_id, outputs_root / "fg", "fg"),
            "mask": self._collect_files(job_id, outputs_root / "mask", "mask"),
        }

    def _collect_files(self, job_id: str, directory: Path, kind: str) -> List[Dict[str, str]]:
        if not directory.exists():
            return []

        entries = []
        for file in sorted(directory.glob("*.png")):
            entries.append(
                {
                    "filename": file.name,
                    "path": str(file),
                    "url": f"/v1/files/{job_id}/{kind}/{file.name}",
                }
            )
        return entries

    def _resolve_user_path(self, value: str) -> Path:
        raw = Path(value)
        if raw.is_absolute():
            return raw
        return (self._config.paths.project_root / raw).resolve()

    def _safe_append_log(self, job_id: str, message: str) -> None:
        print(message, flush=True)
        # Sync mode doesn't create job records in JobStore.
        if self._store.get(job_id) is None:
            self._sync_logs.setdefault(job_id, []).append(message)
            return
        self._store.append_log(job_id, message)

    def pop_sync_logs(self, request_id: str) -> List[str]:
        return self._sync_logs.pop(request_id, [])
