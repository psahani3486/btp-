"""
FastAPI Backend for Person Re-ID Demo.
"""

import os
import io
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from app.engine import ReIDEngine

app = FastAPI(title="Multi-Granular Domain-Generalizable Person Re-ID")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize engine
engine = ReIDEngine(duke_root="DukeMTMC-reID")

# Mount static directory for frontend
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def read_root():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(
            index_file,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )
    return {"message": "Re-ID API is running. static/index.html not found."}


@app.get("/api/samples")
def get_samples():
    """Return 16 diverse sample queries from the dataset."""
    return engine.get_sample_queries(count=16)


@app.post("/api/search")
async def search_pedestrian(
    file: UploadFile = File(None),
    sample_filename: str = Form(None),
    sample_pid: int = Form(None),
    severity_pct: float = Form(0.0),
    model_key: str = Form("phase6_domain"),
    top_k: int = Form(10),
):
    try:
        if file is not None and file.filename:
            contents = await file.read()
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
            gt_pid = sample_pid
        elif sample_filename:
            q_path = os.path.join(engine.duke_root, "query", sample_filename)
            if not os.path.exists(q_path):
                raise HTTPException(status_code=404, detail="Sample query file not found")
            pil_img = Image.open(q_path).convert("RGB")
            gt_pid = sample_pid
        else:
            raise HTTPException(status_code=400, detail="Must provide either an uploaded file or sample_filename")

        res = engine.search(
            pil_image=pil_img,
            severity_pct=severity_pct,
            model_key=model_key,
            top_k=top_k,
            ground_truth_pid=gt_pid,
        )
        return JSONResponse(content=res)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/image/query/{filename}")
def get_query_image(filename: str):
    p = os.path.join(engine.duke_root, "query", filename)
    if os.path.exists(p):
        return FileResponse(p)
    raise HTTPException(status_code=404, detail="Query image not found")


@app.get("/api/image/gallery/{filename}")
def get_gallery_image(filename: str):
    p = os.path.join(engine.duke_root, "bounding_box_test", filename)
    if os.path.exists(p):
        return FileResponse(p)
    raise HTTPException(status_code=404, detail="Gallery image not found")


@app.get("/api/visualizations/{filename}")
def get_visualization(filename: str):
    p = os.path.join("visualizations", filename)
    if os.path.exists(p):
        return FileResponse(p)
    raise HTTPException(status_code=404, detail="Visualization image not found")


@app.get("/api/stats")
def get_stats():
    return {
        "dataset": "DukeMTMC-reID & Market-1501",
        "models_available": list(engine.models.keys()),
        "current_model": engine.current_model_key,
        "gallery_size": len(engine.gallery_items),
        "phases_benchmarks": [
            {"phase": "Phase 1: Baseline", "market_r1": 86.2, "market_map": 69.4, "duke_r1": 48.6},
            {"phase": "Phase 2: Triplet Loss", "market_r1": 90.1, "market_map": 75.8, "duke_r1": 56.4},
            {"phase": "Phase 4: MGN Fixed", "market_r1": 91.2, "market_map": 77.6, "duke_r1": 60.2},
            {"phase": "Phase 5: Adaptive Reliability", "market_r1": 91.7, "market_map": 78.8, "duke_r1": 63.8},
            {"phase": "Phase 6: Domain Generalizable", "market_r1": 92.0, "market_map": 79.1, "duke_r1": 71.5},
        ]
    }

