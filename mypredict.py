from ultralytics import YOLO

modle = YOLO(r"trash.pt")
modle.predict(
    source=0,
    save=False,
    show=True,
)