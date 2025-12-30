from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"yolo11n-cls.pt")
    model.train(
        data=r"datasets/garbage_classify_v2",
        epochs=5,
        imgsz=640,
        batch=16,
        workers=4,
        cache=False,
    )