"""FastAPI backend serving the OmniSight Re-ID demo UI and search endpoints."""

import os
import io
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from app.engine import ReIDEngine, parse_duke_filename

app = FastAPI(title="Multi-Granular Domain-Generalizable Person Re-ID")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = ReIDEngine(duke_root="DukeMTMC-reID")

static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
def read_root():
    """Serve the frontend SPA entry point."""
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
    """Return sample pedestrian query images from DukeMTMC-reID."""
    return engine.get_sample_queries(count=16)

@app.post("/api/search")
async def search_pedestrian(
    file: UploadFile = File(None),
    sample_filename: str = Form(None),
    sample_pid: int = Form(None),
    severity_pct: float = Form(0.0),
    model_key: str = Form("ensemble_7b_8"),
    top_k: int = Form(10),
):
    """Search the DukeMTMC gallery with optional synthetic occlusion on the query."""
    try:
        gt_camid = None
        q_filename = None
        if file is not None and file.filename:
            contents = await file.read()
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
            q_filename = file.filename
            parsed_pid, parsed_cam = parse_duke_filename(file.filename)
            gt_pid = sample_pid if sample_pid is not None else parsed_pid
            gt_camid = parsed_cam
        elif sample_filename:
            q_path = os.path.join(engine.duke_root, "query", sample_filename)
            if not os.path.exists(q_path):
                raise HTTPException(status_code=404, detail="Sample query file not found")
            pil_img = Image.open(q_path).convert("RGB")
            q_filename = sample_filename
            parsed_pid, parsed_cam = parse_duke_filename(sample_filename)
            gt_pid = sample_pid if sample_pid is not None else parsed_pid
            gt_camid = parsed_cam
        else:
            raise HTTPException(status_code=400, detail="Must provide either an uploaded file or sample_filename")

        res = engine.search(
            pil_image=pil_img,
            severity_pct=severity_pct,
            model_key=model_key,
            top_k=top_k,
            ground_truth_pid=gt_pid,
            query_camid=gt_camid,
            query_filename=q_filename,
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
    """Return available models, gallery size, and verified cross-domain benchmarks."""
    return {
        "dataset": "Market-1501 (Source) -> DukeMTMC-reID (Zero-Shot Target)",
        "models_available": list(engine.model_labels.keys()),
        "model_labels": engine.model_labels,
        "current_model": engine.current_model_key,
        "gallery_size": len(engine.gallery_items),
        "phases_benchmarks": [
            {"phase": "Phase 1: ResNet-50 Baseline", "duke_r1_std": 20.69, "duke_map_std": 11.15},
            {"phase": "Phase 2: + Triplet Loss", "duke_r1_std": 25.58, "duke_map_std": 13.51},
            {"phase": "Phase 4C: MGN Fixed (1/1/1)", "duke_r1_std": 31.37, "duke_map_std": 16.92},
            {"phase": "Phase 5: Adaptive Reliability", "duke_r1_std": 31.73, "duke_map_std": 17.17},
            {"phase": "Phase 6: + GRL (Frozen)", "market_r1": 91.95, "market_map": 79.14, "duke_r1_std": 32.00, "duke_map_std": 17.32, "duke_r1_rerank": 39.32, "duke_map_rerank": 29.31},
            {"phase": "Phase 7: IBN-a + Unfrozen GRL", "market_r1": 92.70, "market_map": 89.58, "duke_r1_std": 38.24, "duke_map_std": 22.85, "duke_r1_rerank": 43.40, "duke_map_rerank": 33.75},
            {"phase": "Phase 7B: + Scaled + ColorJitter + a-QE", "market_r1": 95.25, "market_map": 93.20, "duke_r1_std": 43.85, "duke_map_std": 24.88, "duke_r1_rerank": 53.99, "duke_map_rerank": 44.04},
            {"phase": "Phase 8: + MixStyle + GeM + 384x128 + CosFace", "market_r1": 94.89, "market_map": 92.92, "duke_r1_std": 47.44, "duke_map_std": 25.89, "duke_r1_rerank": 57.23, "duke_map_rerank": 46.90},
            {"phase": "Multi-Scale Ensemble (Phase 7B + Phase 8)", "duke_r1_std": 51.75, "duke_map_std": 31.14, "duke_r1_rerank": 59.83, "duke_map_rerank": 49.99},
        ],
    }
