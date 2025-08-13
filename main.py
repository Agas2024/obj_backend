from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import io, base64, uuid, os
import numpy as np
import cv2
from ultralytics import YOLO

app = FastAPI(title="Object Detection")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure weights exist
weights_path = "yolov8n.pt"
if not os.path.exists(weights_path):
    print("Downloading YOLOv8 weights...")
    os.system(f"wget https://ultralytics.com/assets/yolov8n.pt -O {weights_path}")

# Load model
model = YOLO(weights_path)
CLASS_NAMES = model.names

class FrameRequest(BaseModel):
    image_base64: str
    threshold: float = 0.5
    classes: Optional[List[str]] = None

def decode_base64_image(b64: str) -> np.ndarray:
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    img_bytes = base64.b64decode(b64)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img

def encode_image_to_base64(img: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

def draw_boxes(img: np.ndarray, detections, threshold: float, allowed: Optional[List[str]]):
    h, w = img.shape[:2]
    for det in detections:
        conf = float(det[4])
        if conf < threshold:
            continue
        cls_id = int(det[5])
        cls_name = CLASS_NAMES.get(cls_id, str(cls_id))
        if allowed and cls_name not in allowed:
            continue
        x1, y1, x2, y2 = map(int, det[:4])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{cls_name} {conf*100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_label = max(y1 - 8, 10)
        cv2.rectangle(img, (x1, y_label - th - 4), (x1 + tw + 6, y_label + 2), (0, 255, 0), -1)
        cv2.putText(img, label, (x1 + 3, y_label), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img

@app.get("/classes")
def get_classes():
    return {"classes": list(CLASS_NAMES.values())}

@app.post("/detect_frame")
def detect_frame(req: FrameRequest):
    img = decode_base64_image(req.image_base64)
    results = model.predict(source=img, verbose=False)
    boxes = results[0].boxes.data.cpu().numpy() if len(results) else np.empty((0, 6))
    vis = draw_boxes(img.copy(), boxes, req.threshold, req.classes)

    out = []
    for x1, y1, x2, y2, conf, cls_id in boxes:
        if float(conf) < req.threshold:
            continue
        name = CLASS_NAMES.get(int(cls_id), str(int(cls_id)))
        if req.classes and name not in req.classes:
            continue
        out.append({
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "class": name,
            "score": round(float(conf), 4)
        })

    data_url = encode_image_to_base64(vis)
    return JSONResponse({"image": data_url, "detections": out})

@app.post("/detect")
async def detect_upload(file: UploadFile = File(...), threshold: float = 0.5):
    content = await file.read()
    img_array = np.frombuffer(content, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    results = model.predict(source=img, verbose=False)
    boxes = results[0].boxes.data.cpu().numpy() if len(results) else np.empty((0, 6))
    vis = draw_boxes(img.copy(), boxes, threshold, None)

    data_url = encode_image_to_base64(vis)
    out = []
    for x1, y1, x2, y2, conf, cls_id in boxes:
        if float(conf) < threshold:
            continue
        name = CLASS_NAMES.get(int(cls_id), str(int(cls_id)))
        out.append({
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "class": name,
            "score": round(float(conf), 4)
        })
    return JSONResponse({"image": data_url, "detections": out})
