from __future__ import annotations

import base64
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import load_config
from .job_store import JobStore
from .orchestrator import JobOrchestrator
from .schemas import (
    Branch,
    GenerateRequest,
    Img2ImgUploadRequest,
    JobCreateResponse,
    JobResultResponse,
    JobStatus,
    JobStatusResponse,
    SyncGenerateResponse,
    SyncImg2ImgResponse,
)
from .task_manager import JobTaskManager


def create_app(config_path: Optional[Path] = None, start_worker: bool = True) -> FastAPI:
    app = FastAPI(title="DualAnoDiff API", version="0.1.0")

    resolved_config = config_path or (Path(__file__).resolve().parents[1] / "config.json")
    runtime_config = load_config(resolved_config)
    store = JobStore(runtime_config.paths.jobs_root)
    orchestrator = JobOrchestrator(runtime_config, store)
    task_manager = JobTaskManager(store, orchestrator)

    app.state.runtime_config = runtime_config
    app.state.job_store = store
    app.state.task_manager = task_manager

    @app.on_event("startup")
    async def on_startup() -> None:
        if start_worker:
            await task_manager.start()

    @app.on_event("shutdown")
    async def on_shutdown() -> None:
        if start_worker:
            await task_manager.stop()

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    # Kept for backward compatibility with existing async clients.
    @app.post("/v1/jobs/generate", response_model=JobCreateResponse)
    async def create_generate_job(payload: GenerateRequest) -> JobCreateResponse:
        job = store.create(branch=payload.branch, request=payload.dict())
        await task_manager.submit(job.job_id)
        return JobCreateResponse(job_id=job.job_id, status=job.status)

    @app.post("/v1/jobs/generate/upload", response_model=SyncGenerateResponse)
    async def create_upload_job(
        branch: Branch = Form(...),
        mvtec_name: str = Form(...),
        anomaly_name: str = Form(...),
        num_images: int = Form(1),
        num_inference_steps: int = Form(50),
        guidance_scale: float = Form(2.5),
        seed: Optional[int] = Form(None),
        device: Optional[str] = Form(None),
        prompt_blend: str = Form("a vfx with sks"),
        prompt_fg: str = Form("sks"),
        checkpoint_path: Optional[str] = Form(None),
        files: Optional[List[UploadFile]] = File(None),
    ) -> SyncGenerateResponse:
        request_payload = GenerateRequest(
            branch=branch,
            mvtec_name=mvtec_name,
            anomaly_name=anomaly_name,
            checkpoint_path=checkpoint_path or "",
            num_images=num_images,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            device=device,
            prompt_blend=prompt_blend,
            prompt_fg=prompt_fg,
        ).dict()
        request_payload["task_type"] = "generate"

        request_id = _new_request_id()
        request_payload["request_id"] = request_id
        request_dir = runtime_config.paths.jobs_root / request_id

        upload_dir = request_dir / "inputs" / "checkpoint_upload"
        upload_dir.mkdir(parents=True, exist_ok=True)

        if files:
            for file in files:
                target = upload_dir / Path(file.filename).name
                contents = await file.read()
                target.write_bytes(contents)
            request_payload["checkpoint_path"] = str(upload_dir)
        elif checkpoint_path:
            request_payload["checkpoint_path"] = checkpoint_path
        else:
            raise HTTPException(status_code=400, detail="Either files or checkpoint_path is required")

        try:
            manifest = orchestrator.run_sync_generate(request_payload)
            response_payload = _build_sync_response_payload(manifest, runtime_config)
            return SyncGenerateResponse(status="succeeded", logs=manifest.get("logs", []), **response_payload)
        except Exception as exc:
            logs = orchestrator.pop_sync_logs(request_id)
            raise HTTPException(status_code=500, detail={"message": f"sync generate failed: {exc}", "logs": logs})

    @app.post("/v1/jobs/img2img/upload", response_model=SyncImg2ImgResponse)
    async def create_img2img_upload_job(
        branch: Branch = Form(...),
        mvtec_name: str = Form(...),
        anomaly_name: str = Form(...),
        input_image: UploadFile = File(...),
        num_images: int = Form(1),
        num_inference_steps: int = Form(50),
        guidance_scale: float = Form(7.5),
        strength: float = Form(0.8),
        seed: Optional[int] = Form(None),
        device: Optional[str] = Form(None),
        prompt: str = Form("an anomaly object photo"),
        negative_prompt: Optional[str] = Form(None),
        checkpoint_path: Optional[str] = Form(None),
        files: Optional[List[UploadFile]] = File(None),
    ) -> SyncImg2ImgResponse:
        request_id = _new_request_id()
        request_dir = runtime_config.paths.jobs_root / request_id

        source_dir = request_dir / "inputs" / "source"
        source_dir.mkdir(parents=True, exist_ok=True)
        input_image_path = source_dir / Path(input_image.filename).name
        input_image_path.write_bytes(await input_image.read())

        request_payload = Img2ImgUploadRequest(
            branch=branch,
            mvtec_name=mvtec_name,
            anomaly_name=anomaly_name,
            input_image_path=str(input_image_path),
            checkpoint_path=checkpoint_path,
            num_images=num_images,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            strength=strength,
            seed=seed,
            device=device,
            prompt=prompt,
            negative_prompt=negative_prompt,
        ).dict()
        request_payload["task_type"] = "img2img"
        request_payload["request_id"] = request_id

        upload_dir = request_dir / "inputs" / "checkpoint_upload"
        upload_dir.mkdir(parents=True, exist_ok=True)
        if files:
            for file in files:
                target = upload_dir / Path(file.filename).name
                target.write_bytes(await file.read())
            request_payload["checkpoint_path"] = str(upload_dir)

        try:
            manifest = orchestrator.run_sync_img2img(request_payload)
            response_payload = _build_sync_response_payload(manifest, runtime_config)
            return SyncImg2ImgResponse(status="succeeded", image=response_payload["image"], logs=manifest.get("logs", []))
        except Exception as exc:
            logs = orchestrator.pop_sync_logs(request_id)
            raise HTTPException(status_code=500, detail={"message": f"sync img2img failed: {exc}", "logs": logs})

    @app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job_status(job_id: str) -> JobStatusResponse:
        job = store.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        payload = store.as_dict(job_id)
        return JobStatusResponse(**payload)

    @app.get("/v1/jobs/{job_id}/results", response_model=JobResultResponse)
    async def get_job_results(job_id: str) -> JobResultResponse:
        job = store.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        if job.status != JobStatus.succeeded:
            raise HTTPException(status_code=409, detail="job not succeeded")

        manifest_file = store.job_dir(job_id) / "result_manifest.json"
        if not manifest_file.exists():
            raise HTTPException(status_code=404, detail="result manifest not found")
        return JobResultResponse(**json.loads(manifest_file.read_text(encoding="utf-8")))

    @app.get("/v1/files/{job_id}/{kind}/{filename}")
    async def get_file(job_id: str, kind: str, filename: str):
        if kind not in {"image", "fg", "mask"}:
            raise HTTPException(status_code=400, detail="invalid kind")

        file_path = store.job_dir(job_id) / "outputs" / kind / filename
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="file not found")
        return FileResponse(file_path)

    return app


def _new_request_id() -> str:
    return uuid.uuid4().hex


def _build_sync_response_payload(manifest: Dict[str, Any], runtime_config) -> Dict[str, Any]:
    mode = runtime_config.app.image_response_mode
    include_data_uri = runtime_config.app.image_response_include_data_uri

    return {
        "image": _convert_items(manifest.get("image", []), mode, include_data_uri),
        "fg": _convert_items(manifest.get("fg", []), mode, include_data_uri),
        "mask": _convert_items(manifest.get("mask", []), mode, include_data_uri),
    }


def _convert_items(items: List[Dict[str, Any]], mode: str, include_data_uri: bool) -> List[Dict[str, Any]]:
    if mode == "base64":
        converted = []
        for item in items:
            path = Path(item["path"])
            raw = path.read_bytes()
            b64 = base64.b64encode(raw).decode("utf-8")
            mime_type = "image/png"
            if include_data_uri:
                b64 = f"data:{mime_type};base64,{b64}"
            converted.append(
                {
                    "filename": item["filename"],
                    "mime_type": mime_type,
                    "image_base64": b64,
                }
            )
        return converted

    return [
        {
            "filename": item["filename"],
            "path": item["path"],
            "url": item["url"],
        }
        for item in items
    ]


app = create_app()
