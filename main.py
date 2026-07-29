import base64
import json
import numpy as np
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from drowsiness_detector import DrowsinessDetector

app = FastAPI(title="Driver Drowsiness Detection System")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static and template directories
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize drowsiness detector instance
detector = DrowsinessDetector(ear_threshold=0.22, consecutive_frames=12, mar_threshold=0.6)

@app.get("/")
async def get_index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/api/reset")
async def reset_metrics():
    detector.reset_stats()
    return {"status": "success", "message": "Metrics reset successfully"}

@app.websocket("/ws/video")
async def websocket_video_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            # Receive base64 frame string from frontend
            data = await websocket.receive_text()
            
            # Remove data URI header if present (data:image/jpeg;base64,)
            if "," in data:
                header, encoded = data.split(",", 1)
            else:
                encoded = data
                
            # Decode base64 to numpy image
            image_bytes = base64.b64decode(encoded)
            np_arr = np.frombuffer(image_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
            if frame is None:
                await websocket.send_json({"error": "Invalid frame"})
                continue
                
            # Convert BGR (OpenCV) to RGB (MediaPipe)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame with MediaPipe Drowsiness Detector
            metrics = detector.process_frame(rgb_frame)
            
            # Send analysis results back to client
            await websocket.send_json(metrics)
            
    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.send_json({"error": str(e)})
        except:
            pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
