# FastAPI Service for DualAnoDiff

## Run

```bash
uvicorn api_service.app:app --host 0.0.0.0 --port 8000
```

## Config

Edit `config.json` to set global paths:

- `sd_model_dir`
- `u2net_root`
- `jobs_root`
- `python_executable`
- `default_device`
- `branch_roots.dual`
- `branch_roots.bcm`

## APIs

- `POST /v1/jobs/generate`
- `POST /v1/jobs/generate/upload`
- `GET /v1/jobs/{job_id}`
- `GET /v1/jobs/{job_id}/results`
- `GET /v1/files/{job_id}/{kind}/{filename}`
