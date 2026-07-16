from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import ee
import os
import shutil
import uuid
import torch
from datetime import datetime
from google.oauth2 import service_account

from model.architecture import ImprovedDeepLabV3Plus, UNet, SegFormerCloud
from model.inference import load_model, run_inference

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
cred_path = os.path.join(
    current_dir, '../server-credential/melodic-scarab-449316-q1-9b3b8126512a.json'
)
weights_path_deeplab = os.path.join(
    current_dir, '../ml-model/Cloud-Cover-DeepLabV3-Model/final1_model2.pth'
)
weights_path_unet = os.path.join(
    current_dir, '../ml-model/Cloud-Cover-DeepLabV3-Model/unettt.pth'
)
weights_path_segformer = os.path.join(
    current_dir, '../ml-model/Cloud-Cover-DeepLabV3-Model/best_segformer.pth'
)
uploads_dir = os.path.join(current_dir, 'uploads')
os.makedirs(uploads_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Initialize Earth Engine
# ---------------------------------------------------------------------------
try:
    credentials = service_account.Credentials.from_service_account_file(
        cred_path, scopes=['https://www.googleapis.com/auth/earthengine']
    )
    ee.Initialize(credentials)
    print("Earth Engine initialized successfully")
except Exception as e:
    print(f"Failed to initialize Earth Engine: {e}")

# ---------------------------------------------------------------------------
# App + CORS
# ---------------------------------------------------------------------------
app = FastAPI(title="Sentinel-2 Cloud Cover Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# ML Model — loaded once at startup, reused for every request
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ml_models = {
    "DeepLabV3+": None,
    "UNet": None,
    "Segformer": None
}

@app.on_event("startup")
async def startup_load_model():
    """Load the models once when the server starts."""
    global ml_models
    try:
        ml_models["DeepLabV3+"] = load_model(weights_path_deeplab, device, "DeepLabV3+")
        print(f"[OK] DeepLabV3+ model ready on {device}")
    except FileNotFoundError as e:
        print(f"[WARN] DeepLabV3+ weights not found: {e}")

    try:
        ml_models["UNet"] = load_model(weights_path_unet, device, "UNet")
        print(f"[OK] UNet model ready on {device}")
    except FileNotFoundError as e:
        print(f"[WARN] UNet weights not found: {e}")

    try:
        ml_models["Segformer"] = load_model(weights_path_segformer, device, "Segformer")
        print(f"[OK] Segformer model ready on {device}")
    except FileNotFoundError as e:
        print(f"[WARN] Segformer weights not found: {e}")
        print("   /api/predict will be unavailable for Segformer until weights are provided.")
    except Exception as e:
        print(f"[WARN] Failed to load ML model: {e}")


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class GeometryRequest(BaseModel):
    geometry: Dict[str, Any]
    year: int
    month: int


class DownloadBandRequest(BaseModel):
    geometry: Dict[str, Any]
    timestamp: int
    band: str
    locationName: Optional[str] = "AOI"


# ===========================================================================
# EARTH ENGINE ENDPOINTS (unchanged)
# ===========================================================================

@app.get("/api/map-id")
async def get_map_id(year: int = 2024, month: int = 1):
    try:
        start_date = f'{year}-{month:02d}-01'
        if month == 12:
            end_date = f'{year+1}-01-01'
        else:
            end_date = f'{year}-{month+1:02d}-01'

        collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
            .filterDate(start_date, end_date) \
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 100))

        composite = collection.median()

        vis_params = {
            'bands': ['B4', 'B3', 'B2'],
            'min': 0,
            'max': 3000,
            'gamma': 1.4
        }

        map_id_info = composite.getMapId(vis_params)

        url_format = map_id_info.get('tile_fetcher', {}).url_format
        if not url_format:
            url_format = (
                f"https://earthengine.googleapis.com/v1/projects/"
                f"earthengine-legacy/maps/{map_id_info.get('mapid')}"
                f"/tiles/{{z}}/{{x}}/{{y}}"
            )

        return {
            "urlFormat": url_format,
            "center": [26.1445, 91.7362],
            "bounds": {
                "southWest": [26.05, 91.60],
                "northEast": [26.25, 91.90]
            },
            "zoom": 11
        }
    except Exception as e:
        print("Error fetching Sentinel map ID:", e)
        raise HTTPException(status_code=500, detail="Failed to fetch Sentinel data")


@app.post("/api/scenes")
async def get_scenes(req: GeometryRequest):
    try:
        if not req.geometry:
            raise HTTPException(status_code=400, detail="Geometry is required")

        aoi = ee.Geometry(req.geometry)
        year = req.year
        month = req.month
        
        start_date = f'{year}-{month:02d}-01'
        if month == 12:
            end_date = f'{year+1}-01-01'
        else:
            end_date = f'{year}-{month+1:02d}-01'

        collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
            .filterBounds(aoi) \
            .filterDate(start_date, end_date) \
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 100))

        unique_timestamps = collection.aggregate_array('system:time_start').distinct().getInfo()

        date_map = {}
        for t in unique_timestamps:
            date_str = datetime.utcfromtimestamp(t / 1000.0).strftime('%Y-%m-%d')
            if date_str not in date_map or t < date_map[date_str]:
                date_map[date_str] = t

        dates = []
        for date_str, timestamp in date_map.items():
            if date_str.startswith(str(year)):
                dates.append({"timestamp": timestamp, "dateStr": date_str})

        dates.sort(key=lambda x: x['timestamp'], reverse=True)

        return {"dates": dates, "totalCount": len(date_map)}
    except Exception as e:
        print("Error fetching scenes:", e)
        raise HTTPException(status_code=500, detail="Failed to fetch available scenes")


@app.post("/api/download-band")
async def download_band(req: DownloadBandRequest):
    try:
        if not req.geometry or not req.band:
            raise HTTPException(status_code=400, detail="Geometry and Band are required")

        aoi = ee.Geometry(req.geometry)
        date_ee = ee.Date(req.timestamp)

        collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
            .filterBounds(aoi) \
            .filterDate(date_ee, date_ee.advance(1, 'day'))

        native_proj = collection.first().select(req.band).projection()

        centroid = aoi.centroid(1)
        export_region = centroid.transform(native_proj, 1).buffer(2560, 1).bounds(1)

        image = collection.mosaic().toUint16()
        single_band = image.select([req.band])

        date_str = datetime.utcfromtimestamp(req.timestamp / 1000.0).strftime('%Y%m%d')
        loc = req.locationName if req.locationName else 'AOI'
        band_labels = {'B2': 'Blue', 'B3': 'Green', 'B4': 'Red', 'B8': 'NIR'}
        label = band_labels.get(req.band, req.band)

        filename = f"S2_{loc}_{date_str}_{req.band}_{label}"

        download_url = single_band.getDownloadURL({
            'name': filename,
            'region': export_region,
            'dimensions': '512x512',
            'crs': native_proj,
            'format': 'GEO_TIFF'
        })

        return {"downloadUrl": download_url, "filename": filename}
    except Exception as e:
        print("Error generating band download URL:", e)
        raise HTTPException(status_code=500, detail=str(e))


# ===========================================================================
# ML INFERENCE ENDPOINT
# ===========================================================================

@app.post("/api/predict")
async def predict(
    B2: UploadFile = File(..., description="Blue band GeoTIFF"),
    B3: UploadFile = File(..., description="Green band GeoTIFF"),
    B4: UploadFile = File(..., description="Red band GeoTIFF"),
    B8: UploadFile = File(..., description="NIR band GeoTIFF"),
    model: str = Form("DeepLabV3+"),
):
    """
    Run cloud cover detection on 4 uploaded Sentinel-2 band TIFFs.

    Accepts multipart/form-data with fields: B2, B3, B4, B8.
    Each must be a single-band GeoTIFF file.

    Returns JSON:
      - cloudCover (float): percentage of cloud pixels
      - irradiance (float): estimated solar irradiance (W/m²)
      - maskBase64 (str): base64-encoded PNG of the binary cloud mask
      - dimensions (dict): {"width": int, "height": int}
    """
    # 3. Check that at least one ML model is loaded
    if not any(m is not None for m in ml_models.values()):
        raise HTTPException(
            status_code=503, 
            detail="No ML models are currently loaded on the server."
        )

    # Create a unique temp directory for this request
    request_id = str(uuid.uuid4())
    temp_dir = os.path.join(uploads_dir, request_id)
    os.makedirs(temp_dir, exist_ok=True)

    saved_paths = []
    try:
        # Save uploaded files to disk
        for upload, band_name in [(B2, "B2"), (B3, "B3"), (B4, "B4"), (B8, "B8")]:
            if not upload.filename:
                raise HTTPException(status_code=400, detail=f"Missing file for band {band_name}")

            file_path = os.path.join(temp_dir, f"{band_name}.tif")
            with open(file_path, "wb") as f:
                content = await upload.read()
                f.write(content)
            saved_paths.append(file_path)

        # Run inference for all loaded models to allow side-by-side comparison
        all_results = {}
        for m_name, m_instance in ml_models.items():
            if m_instance is not None:
                try:
                    all_results[m_name] = run_inference(saved_paths, m_instance, device, m_name)
                    all_results[m_name]['model'] = m_name
                except Exception as e:
                    print(f"Error running {m_name}: {e}")

        # Log results to console
        print(f"\n[ANALYSIS RESULT]")
        for m_name, res in all_results.items():
            print(f"  Model: {m_name} | Cloud Cover: {res['cloudCover']}% | Irradiance: {res['irradiance']} W/m²")
        print(f"===================\n")

        return all_results

    except HTTPException:
        raise
    except Exception as e:
        print(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    finally:
        # Clean up temp files
        shutil.rmtree(temp_dir, ignore_errors=True)


# ===========================================================================
# HEALTH CHECK
# ===========================================================================

@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "eeInitialized": True,
        "modelLoaded": len(ml_models) > 0,
        "device": str(device)
    }
