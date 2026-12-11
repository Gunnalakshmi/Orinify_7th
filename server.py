import os
import io
import base64
import json
import random
import requests
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, File, UploadFile, Form, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

import orinify_core

UPLOAD_DIR = os.path.join("uploads", "videos")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="Orinify - Context-Aware Music Recommender", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Engine singleton
engine = orinify_core.OrinifyEngine()

class ContextRequest(BaseModel):
    scene: Optional[str] = "bedroom"
    people_count: Optional[int] = 0
    crowd_density: Optional[float] = 0.0
    time_period: Optional[str] = "day"
    weather_precipitation: Optional[float] = 0.0
    weather_temperature: Optional[float] = 22.0
    audio_rms: Optional[float] = 0.2
    top_k: Optional[int] = 6
    genre_filter: Optional[str] = None
    custom_features: Optional[Dict[str, float]] = None

class ImageAnalyzeRequest(BaseModel):
    image_base64: str
    scene_override: Optional[str] = None
    time_period: Optional[str] = "day"
    weather_precipitation: Optional[float] = 0.0
    weather_temperature: Optional[float] = 22.0
    audio_rms: Optional[float] = 0.2
    top_k: Optional[int] = 6
    genre_filter: Optional[str] = None

class ResampleRequest(BaseModel):
    video_id: str
    target_timestamp: Optional[float] = None
    time_period: Optional[str] = "day"
    weather_precipitation: Optional[float] = 0.0
    weather_temperature: Optional[float] = 22.0
    audio_rms: Optional[float] = 0.2
    genre_filter: Optional[str] = "all"
    top_k: Optional[int] = 6

class TransitionRequest(BaseModel):
    current_features: Optional[Dict[str, float]] = None
    current_track_id: Optional[str] = None
    target_context: Optional[Dict[str, Any]] = None
    target_features: Optional[Dict[str, float]] = None
    steps: Optional[int] = 5

@app.get("/api/status")
async def get_status():
    return {
        "status": "online",
        "engine": "Orinify V2 (ConvNeXt-Tiny + KNN)",
        "model_loaded": engine.model is not None,
        "classes_count": len(engine.id_to_class),
        "yolo_loaded": engine.person_model is not None,
        "dataset_tracks": len(engine.df) if engine.df is not None else 0
    }

@app.get("/api/scenes")
async def get_scenes():
    classes = [engine.id_to_class[i] for i in sorted(engine.id_to_class.keys())] if engine.id_to_class else []
    scenes = [{"id": c, "label": orinify_core.format_scene_label(c)} for c in classes]
    return {"scenes": scenes}

@app.post("/api/recommend")
async def recommend(req: ContextRequest):
    if req.custom_features:
        target_features = req.custom_features
    else:
        ctx = {
            "scene": req.scene,
            "people_count": req.people_count,
            "crowd_density": req.crowd_density,
            "time_period": req.time_period,
            "weather_precipitation": req.weather_precipitation,
            "weather_temperature": req.weather_temperature,
            "audio_rms": req.audio_rms
        }
        target_features = engine.context_to_features(ctx)

    recs = engine.recommend(
        target_features,
        top_k=req.top_k or 6,
        genre_filter=req.genre_filter
    )

    return {
        "target_features": target_features,
        "recommendations": recs
    }

@app.post("/api/analyze_image")
async def analyze_image_endpoint(req: ImageAnalyzeRequest):
    try:
        raw_b64 = req.image_base64
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        img_bytes = base64.b64decode(raw_b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        extra_ctx = {
            "time_period": req.time_period or "day",
            "weather_precipitation": req.weather_precipitation or 0.0,
            "weather_temperature": req.weather_temperature or 22.0,
            "audio_rms": req.audio_rms or 0.2
        }

        result = engine.analyze_frame(
            img,
            extra_context=extra_ctx,
            top_k=req.top_k or 6,
            genre_filter=req.genre_filter or "all"
        )

        # Allow scene override if requested
        if req.scene_override and req.scene_override in engine.class_to_id:
            result["context"]["scene"] = req.scene_override
            result["target_features"] = engine.context_to_features(result["context"])
            result["recommendations"] = engine.recommend(result["target_features"], top_k=req.top_k or 6)

        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image processing failed: {str(e)}")

@app.post("/api/upload_image")
async def upload_image_endpoint(
    file: UploadFile = File(...),
    time_period: str = Form("day"),
    weather_precipitation: float = Form(0.0),
    weather_temperature: float = Form(22.0),
    audio_rms: float = Form(0.2),
    top_k: int = Form(6)
):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        extra_ctx = {
            "time_period": time_period,
            "weather_precipitation": weather_precipitation,
            "weather_temperature": weather_temperature,
            "audio_rms": audio_rms
        }
        result = engine.analyze_frame(
            img,
            extra_context=extra_ctx,
            top_k=top_k,
            genre_filter="all"
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image upload failed: {str(e)}")

@app.post("/api/extract_video_frames")
async def extract_video_frames_endpoint(
    video: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
    interval_sec: Optional[float] = Form(None),
    max_frames: int = Form(12)
):
    upload_file = video or file
    if upload_file is None:
        raise HTTPException(status_code=400, detail="No video file provided.")

    allowed_exts = {".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"}
    file_ext = os.path.splitext(upload_file.filename or "")[1].lower()
    if file_ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{file_ext or 'unknown'}'. Supported formats: MP4, MOV, AVI, WebM."
        )

    import uuid
    temp_name = f"tmp_{uuid.uuid4().hex[:12]}{file_ext}"
    save_path = os.path.join(UPLOAD_DIR, temp_name)

    try:
        contents = await upload_file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        with open(save_path, "wb") as f:
            f.write(contents)

        capped_max = max(1, min(int(max_frames), 24))
        result = engine.extract_video_frames(
            video_path=save_path,
            interval_sec=interval_sec,
            max_frames=capped_max
        )
        result["video_filename"] = upload_file.filename
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Video frame extraction failed: {str(e)}")
    finally:
        if os.path.exists(save_path):
            try:
                os.remove(save_path)
            except Exception:
                pass

@app.post("/api/analyze_video")
async def analyze_video_endpoint(
    video: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
    time_period: str = Form("day"),
    weather_precipitation: float = Form(0.0),
    weather_temperature: float = Form(22.0),
    audio_rms: float = Form(0.2),
    genre_filter: str = Form("all"),
    top_k: int = Form(6)
):
    try:
        upload_file = video or file
        if upload_file is None:
            raise HTTPException(status_code=400, detail="No video file provided.")

        # Generate safe filename and save to uploads
        import uuid
        file_ext = os.path.splitext(upload_file.filename or "video.mp4")[1].lower() or ".mp4"
        video_id = f"{uuid.uuid4().hex[:12]}{file_ext}"
        save_path = os.path.join(UPLOAD_DIR, video_id)

        contents = await upload_file.read()
        with open(save_path, "wb") as f:
            f.write(contents)

        extra_ctx = {
            "time_period": time_period,
            "weather_precipitation": weather_precipitation,
            "weather_temperature": weather_temperature,
            "audio_rms": audio_rms
        }

        result = engine.analyze_video(
            video_path=save_path,
            target_timestamp_sec=None, # pick random
            extra_context=extra_ctx,
            top_k=top_k,
            genre_filter=genre_filter
        )

        result["video_id"] = video_id
        result["video_filename"] = upload_file.filename
        result["video_url"] = f"/uploads/videos/{video_id}"
        result["frame_image_base64"] = result["extracted_frame"]["data_url"]
        result["timestamp_sec"] = result["extracted_frame"]["timestamp_sec"]
        result["timestamp_display"] = result["extracted_frame"]["formatted_timestamp"]
        result["duration_sec"] = result["video_metadata"]["duration_sec"]
        result["duration_display"] = result["video_metadata"]["formatted_duration"]
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Video analysis failed: {str(e)}")

@app.post("/api/resample_video")
async def resample_video_endpoint(req: ResampleRequest):
    try:
        save_path = os.path.join(UPLOAD_DIR, req.video_id)
        if not os.path.exists(save_path):
            raise HTTPException(status_code=404, detail="Video file not found. Please upload again.")

        extra_ctx = {
            "time_period": req.time_period or "day",
            "weather_precipitation": req.weather_precipitation or 0.0,
            "weather_temperature": req.weather_temperature or 22.0,
            "audio_rms": req.audio_rms or 0.2
        }

        result = engine.analyze_video(
            video_path=save_path,
            target_timestamp_sec=req.target_timestamp,
            extra_context=extra_ctx,
            top_k=req.top_k or 6,
            genre_filter=req.genre_filter or "all"
        )

        result["video_id"] = req.video_id
        result["video_url"] = f"/uploads/videos/{req.video_id}"
        result["frame_image_base64"] = result["extracted_frame"]["data_url"]
        result["timestamp_sec"] = result["extracted_frame"]["timestamp_sec"]
        result["timestamp_display"] = result["extracted_frame"]["formatted_timestamp"]
        result["duration_sec"] = result["video_metadata"]["duration_sec"]
        result["duration_display"] = result["video_metadata"]["formatted_duration"]
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Video resample failed: {str(e)}")

@app.post("/api/transition")
async def create_transition_endpoint(req: TransitionRequest):
    current_feats = req.current_features
    if not current_feats and req.current_track_id:
        row = engine.df[engine.df["track_id"] == req.current_track_id]
        if not row.empty:
            current_feats = {f: float(row.iloc[0][f]) for f in orinify_core.FEATURES}

    if not current_feats:
        # Default starting point (e.g. ambient acoustic bedroom)
        current_feats = engine.context_to_features({"scene": "bedroom", "time_period": "night"})

    target_feats = req.target_features
    if not target_feats and req.target_context:
        target_feats = engine.context_to_features(req.target_context)
    elif not target_feats:
        target_feats = engine.context_to_features({"scene": "bar", "time_period": "night", "crowd_density": 0.8})

    steps = req.steps or 5
    transition = engine.create_transition(current_feats, target_feats, steps=steps)

    return {
        "current_features": current_feats,
        "target_features": target_feats,
        "steps_count": steps,
        "journey": transition
    }

@app.get("/api/random_tracks")
async def get_random_tracks(limit: int = 5):
    if engine.df is None or engine.df.empty:
        return {"tracks": []}
    sample = engine.df.sample(min(limit, len(engine.df)))
    tracks = []
    for _, row in sample.iterrows():
        tracks.append({
            "track_id": str(row["track_id"]),
            "track_name": str(row["track_name"]),
            "artists": str(row["artists"]),
            "genre": str(row.get("track_genre", "")),
            "features": {f: round(float(row[f]), 3) for f in orinify_core.FEATURES}
        })
    return {"tracks": tracks}

@app.get("/api/weather")
async def get_weather_endpoint(lat: float = 28.6139, lon: float = 77.2090):
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,precipitation,weather_code"
    )
    try:
        res = requests.get(url, timeout=5)
        res.raise_for_status()
        data = res.json().get("current", {})
        return {
            "temperature": data.get("temperature_2m"),
            "humidity": data.get("relative_humidity_2m"),
            "precipitation": data.get("precipitation"),
            "weather_code": data.get("weather_code")
        }
    except Exception as e:
        return {
            "temperature": 22.0,
            "humidity": 50.0,
            "precipitation": 0.0,
            "weather_code": 0,
            "error": str(e)
        }

@app.get("/api/metrics")
async def get_metrics():
    metrics_path = "models/metrics_summary.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            data = json.load(f)
        return data
    return {"message": "Metrics file not found"}

# Serve static and uploads directories
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

@app.get("/")
async def root():
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store, must-revalidate"})

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
