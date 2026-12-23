"""REST API. Audits run in the background; clients poll for the report.

    POST /audits            {"video_url": "..."} or {"fixture": "data/fixtures/vid01_supplement.json"}
    GET  /audits/{id}       status + report
    GET  /policies          rules the engine checks against
    GET  /health
"""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, model_validator

from .config import ROOT
from .graph import Pipeline, build_graph, run_audit
from .models import ComplianceReport, PolicyClause


class AuditRequest(BaseModel):
    video_url: Optional[str] = None
    fixture: Optional[str] = None
    name: Optional[str] = None

    @model_validator(mode="after")
    def one_source(self) -> "AuditRequest":
        if bool(self.video_url) == bool(self.fixture):
            raise ValueError("Provide exactly one of video_url or fixture")
        return self


class AuditJob(BaseModel):
    id: str
    status: str  # queued | running | done | failed
    created_at: datetime
    report: Optional[ComplianceReport] = None
    error: Optional[str] = None


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    if pipeline is None:
        from .config import get_settings
        from .factory import build_pipeline

        pipeline = build_pipeline(get_settings())
    graph = build_graph(pipeline)
    jobs: dict[str, AuditJob] = {}
    lock = threading.Lock()
    app = FastAPI(title="Multimodal Compliance Engine", version="0.1.0")

    def run_job(job_id: str, req: AuditRequest) -> None:
        with lock:
            jobs[job_id].status = "running"
        try:
            fixture = None
            if req.fixture:
                path = (ROOT / req.fixture).resolve()
                if ROOT.resolve() not in path.parents:  # only files inside the project
                    raise ValueError("fixture must be a path inside the project")
                fixture = str(path)
            report = run_audit(graph, video_url=req.video_url, fixture_path=fixture, name=req.name)
            with lock:
                jobs[job_id].report = report
                jobs[job_id].status = "done"
        except Exception as e:
            with lock:
                jobs[job_id].status = "failed"
                jobs[job_id].error = str(e)

    @app.post("/audits", response_model=AuditJob, status_code=202)
    def submit(req: AuditRequest, background: BackgroundTasks) -> AuditJob:
        job = AuditJob(id=uuid.uuid4().hex[:12], status="queued", created_at=datetime.now(timezone.utc))
        with lock:
            jobs[job.id] = job
        background.add_task(run_job, job.id, req)
        return job

    @app.get("/audits/{job_id}", response_model=AuditJob)
    def get_job(job_id: str) -> AuditJob:
        with lock:
            job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "audit not found")
        return job

    @app.get("/policies", response_model=list[PolicyClause])
    def policies() -> list[PolicyClause]:
        return pipeline.retriever.all_clauses()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "video_indexer": pipeline.indexer is not None}

    return app


def app_factory() -> FastAPI:  # for: uvicorn compliance_engine.api:app_factory --factory
    return create_app()
