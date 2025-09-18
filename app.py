from flask import Flask, render_template, request, send_from_directory
import os
from ultralytics import YOLO
from PIL import Image
import numpy as np

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = YOLO("models/best_nano.pt")  # best.pt is in the same folder or provide path

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return 'No image uploaded', 400

    file = request.files['image']
    if file.filename == '':
        return 'No selected file', 400

    if file:
        # Save uploaded image
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # Run detection
        results = model(filepath)
        result_img = results[0].plot()  # returns ndarray

        # Save predicted image
        im = Image.fromarray(result_img)
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], 'predicted.jpg')
        im.save(output_path)

        return render_template('result.html', image_path='uploads/predicted.jpg')

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)
