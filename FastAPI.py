from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi import WebSocket
import uvicorn
from ultralytics import YOLO
import io
from PIL import Image
import numpy as np
import cv2
import tempfile
import os
import base64

# 加载YOLO模型（假设使用yolo11n.pt，你可以根据需要更改）
model = YOLO('trash.pt')

app = FastAPI(title="YOLO模型后端", description="使用FastAPI封装Ultralytics YOLO模型")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    上传图像文件并进行YOLO检测
    """
    try:
        # 读取上传的文件
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(image)

        # 运行YOLO模型预测
        results = model(image_np)

        # 处理结果，返回检测到的对象
        detections = []
        for result in results:
            for box in result.boxes:
                detection = {
                    "class": int(box.cls.item()),
                    "confidence": float(box.conf.item()),
                    "bbox": box.xyxy.tolist()[0]  # [x1, y1, x2, y2]
                }
                detections.append(detection)

        return JSONResponse(content={"detections": detections})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/predict_video")
async def predict_video(file: UploadFile = File(...)):
    """
    上传视频文件并进行YOLO检测，返回逐帧检测结果
    """
    try:
        # 保存上传的视频到临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
            temp_file.write(await file.read())
            temp_path = temp_file.name

        # 使用OpenCV读取视频
        cap = cv2.VideoCapture(temp_path)
        frame_results = []
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 转换为RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 运行YOLO模型预测
            results = model(frame_rgb)

            # 处理结果
            detections = []
            for result in results:
                for box in result.boxes:
                    detection = {
                        "class": int(box.cls.item()),
                        "confidence": float(box.conf.item()),
                        "bbox": box.xyxy.tolist()[0]
                    }
                    detections.append(detection)

            frame_results.append({
                "frame": frame_count,
                "detections": detections
            })
            frame_count += 1

            # 限制帧数以避免过大响应（可选）
            if frame_count > 100:  # 例如，只处理前100帧
                break

        cap.release()
        os.unlink(temp_path)  # 删除临时文件

        return JSONResponse(content={"video_detections": frame_results})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            # 假设数据是base64编码的图像
            try:
                # 移除data:image/jpeg;base64,前缀如果有
                if ',' in data:
                    data = data.split(',')[1]
                image_data = base64.b64decode(data)
                image = Image.open(io.BytesIO(image_data)).convert("RGB")
                image_np = np.array(image)

                # 运行YOLO模型预测
                results = model(image_np)

                # 处理结果
                detections = []
                for result in results:
                    for box in result.boxes:
                        detection = {
                            "class": int(box.cls.item()),
                            "confidence": float(box.conf.item()),
                            "bbox": box.xyxy.tolist()[0]
                        }
                        detections.append(detection)

                await websocket.send_json({"detections": detections})
            except Exception as e:
                await websocket.send_json({"error": str(e)})
    except Exception as e:
        print(f"WebSocket error: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002) 