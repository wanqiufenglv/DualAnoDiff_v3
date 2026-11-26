from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Branch(str, Enum):
    dual = "dual"
    bcm = "bcm"


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class GenerateRequest(BaseModel):
    branch: Branch
    mvtec_name: str
    anomaly_name: str
    checkpoint_path: str
    num_images: int = Field(default=1, ge=1, le=500)
    num_inference_steps: int = Field(default=50, ge=1, le=500)
    guidance_scale: float = Field(default=2.5, ge=0.1, le=50.0)
    seed: Optional[int] = None
    device: Optional[str] = None
    prompt_blend: str = "a vfx with sks"
    prompt_fg: str = "sks"


class Img2ImgUploadRequest(BaseModel):
    branch: Branch
    mvtec_name: str
    anomaly_name: str
    input_image_path: str
    checkpoint_path: Optional[str] = None
    num_images: int = Field(default=1, ge=1, le=500)
    num_inference_steps: int = Field(default=50, ge=1, le=500)
    guidance_scale: float = Field(default=7.5, ge=0.1, le=50.0)
    strength: float = Field(default=0.8, ge=0.0, le=1.0)
    seed: Optional[int] = None
    device: Optional[str] = None
    prompt: str = "an anomaly object photo"
    negative_prompt: Optional[str] = None


class JobCreateResponse(BaseModel):
    job_id: str
    status: JobStatus


class FileEntry(BaseModel):
    filename: str
    path: str
    url: str


class JobResultResponse(BaseModel):
    job_id: str
    status: JobStatus
    image: List[FileEntry]
    fg: List[FileEntry]
    mask: List[FileEntry]


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    branch: Branch
    created_at: str
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    error: Optional[str] = None
    logs: List[str] = Field(default_factory=list)
    request: Dict[str, Any]


class SyncGenerateResponse(BaseModel):
    status: str
    image: List[Dict[str, Any]]
    fg: List[Dict[str, Any]]
    mask: List[Dict[str, Any]]
    logs: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class SyncImg2ImgResponse(BaseModel):
    status: str
    image: List[Dict[str, Any]]
    logs: List[str] = Field(default_factory=list)
    error: Optional[str] = None
