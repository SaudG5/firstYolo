from fastapi import FastAPI
from ultralytics import YOLO
from pydantic import BaseModel

app = FastAPI()
model = YOLO("yolov8n.pt")

class ImageRequest(BaseModel):
    url: str

@app.post("/detect")
def detect(request: ImageRequest):
    results = model(request.url, conf=0.6)
    detected = [model.names[int(c)] for c in results[0].boxes.cls]

    counts = {}
    for obj in detected:
        counts[obj] = counts.get(obj, 0) + 1

    return {
        "image_url": request.url,
        "summary": counts,
        "total_objects": len(detected)
    }