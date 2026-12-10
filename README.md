# Real-Time Waste Classification Using Computer Vision

This project explores computer-vision methods for identifying waste. It includes a Flask web app for image-based object detection, a separate MobileNetV2 image-classification experiment, and the datasets and model weights used by those workflows.

## What is included

- **Flask web app:** Upload an image in a browser and view it with the waste detections drawn on it.
- **YOLO object detection:** The app loads `models/best_nano.pt` through Ultralytics. The notebook documents training from `yolov8s.pt` on the 42-class YOLO-Waste-Detection dataset.
- **MobileNetV2 classification experiment:** The notebook fine-tunes an ImageNet-pretrained MobileNetV2 for the six folders in `dataset-resized/dataset-resized` and saves the result as `waste_classifier.h5`.
- **Command-line inference:** `detect.py` runs the YOLO detector on a sample image.

The Flask app uses the YOLO detector, not the MobileNetV2 `.h5` classifier.

## Run the web app

Use Python 3 and run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install Flask ultralytics Pillow numpy
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), choose an image, and submit it. The app displays the detection result and writes the rendered image to `static/uploads/predicted.jpg`.

The first launch may take longer while PyTorch/Ultralytics initializes. The app expects the weights file at `models/best_nano.pt`; run it from the repository root so this relative path resolves. The included Flask server is for local development, not production deployment.

To stop the server, press **Ctrl+C** in the terminal.

## Run detection from the command line

With the same virtual environment active and dependencies installed:

```bash
python detect.py
```

This uses `models/best_nano.pt` on `test_images/test2.jpg`. Ultralytics saves prediction outputs under `runs/detect/`.

## Models and training

### YOLOv8 detector

The YOLO notebook workflow starts from `yolov8s.pt` and specifies 40 epochs at an image size of 416. The web app and `detect.py` use the checked-in `models/best_nano.pt` checkpoint instead. The detection dataset configuration lists 42 waste categories.

The paths in `YOLO-Waste-Detection-1/data.yaml` currently point to a Windows machine. To train on another computer, update its `train`, `val`, and `test` paths to the local dataset directories. Training also requires the Ultralytics package and a suitable compute environment.

### MobileNetV2 classifier

The notebook builds a classifier using ImageNet-pretrained MobileNetV2, followed by global average pooling, a 128-unit ReLU layer, and a softmax output. It trains at 224 × 224 image size and saves `waste_classifier.h5`. To run this notebook workflow, install TensorFlow as well as the packages needed to open `main.ipynb`; this classifier is not connected to the Flask app.

## Data and results notes

- `dataset-resized/dataset-resized` contains six image-class folders: cardboard, glass, metal, paper, plastic, and trash.
- `YOLO-Waste-Detection-1` contains train, validation, and test splits for object detection. Its dataset configuration identifies the Roboflow dataset as CC BY 4.0.
- The notebook's MobileNetV2 training log reaches about 95.6% training accuracy, but its final logged validation accuracy is about 19.1%. This does **not** establish 90% validation/test accuracy.
- The repository does not currently include a TensorFlow Lite export/runtime workflow or measured evidence for a 25% reduction in classification errors versus manual sorting.

## Main files

| Path | Purpose |
| --- | --- |
| `app.py` | Flask web app and YOLO inference |
| `templates/` | Upload and result pages |
| `detect.py` | YOLO inference on a sample image |
| `models/best_nano.pt` | Weights loaded by the app and detection script |
| `yolov8s.pt` | YOLOv8 starting weights referenced by the notebook |
| `waste_classifier.h5` | MobileNetV2 classifier saved by the notebook |
| `main.ipynb` | Classification and object-detection experiments |
| `dataset-resized/` | Six-category image-classification data |
| `YOLO-Waste-Detection-1/` | YOLO object-detection dataset and configuration |
