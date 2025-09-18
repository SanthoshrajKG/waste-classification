from ultralytics import YOLO
from PIL import Image

model = YOLO("models/best_nano.pt")

# Run detection on an image
results = model("test_images/test2.jpg", save=True, imgsz=416)

results[0].show()
