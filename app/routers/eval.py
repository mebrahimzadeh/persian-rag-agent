import datetime as dt
import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..auth import current_user
from ..db import get_db
from ..evaluation import evaluate_all, evaluate_mode
from ..models import EvalRun
from ..schemas import EvalRunRequest

router = APIRouter(prefix="/api/eval", tags=["eval"])


@router.post("/run")
def run_eval(payload: EvalRunRequest, user: dict = Depends(current_user),
             db: Session = Depends(get_db)):
    if payload.mode == "hybrid_rerank":
        result = evaluate_all(db)
    else:
        result = {"synthetic": True, "modes": {payload.mode: evaluate_mode(db, payload.mode)}}
    run = EvalRun(
        config_json=json.dumps({"mode": payload.mode}),
        metrics_json=json.dumps(result, ensure_ascii=False),
        finished_at=dt.datetime.now(dt.UTC),
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return {"eval_run_id": run.id, **result}


@router.get("/runs")
def list_eval_runs(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.query(EvalRun).order_by(EvalRun.id.desc()).limit(20).all()
    return {"runs": [{"id": r.id, "config": json.loads(r.config_json or "{}")} for r in rows]}


@router.get("/runs/{run_id}")
def get_eval_run(run_id: int, user: dict = Depends(current_user),
                 db: Session = Depends(get_db)):
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="eval run not found")
    return {"id": run.id, "metrics": json.loads(run.metrics_json or "{}")}
