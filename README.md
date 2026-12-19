# MIRSAD | مرصاد

### A Clearer Vision for Every Road

**King Abdulaziz University**  
Faculty of Computing and Information Technology  
CPCS432 - Artificial Intelligence II  
Final Project - First Semester 2026

## 1. Project Overview

MIRSAD is an AI-powered road inspection platform that uses
computer vision and deep learning to analyze road images.

The platform integrates multiple models for road damage
classification, severity assessment, object detection,
image segmentation, and feature-level and model-level fusion
through a unified web application.

## 2. Integrated AI Models

The application integrates 43 model options:

| Task | Models |
|---|---:|
| Road Damage Type Classification | 27 |
| Road Damage Severity Classification | 8 |
| Object Detection | 3 |
| Image Segmentation | 3 |
| Feature-Level Fusion | 1 |
| Model-Level Fusion | 1 |
| Total | 43 |

The integrated approaches include:

- Handcrafted features: HOG, Gabor, LBP, ORB and SIFT.
- Classical classifiers: KNN, SVM and ANN.
- Custom CNNs with and without dropout.
- ResNet50, MobileNetV2 and EfficientNetB0.
- YOLOv8n, RetinaNet and SSD300.
- MobileNetV2 U-Net, FCN-ResNet50 and U-Net ResNet34.
- Feature-level fusion and model-level fusion.

## 3. Application Features

- Road image upload in JPG or PNG format.
- Maximum image size of 10 MB.
- Flexible task and model selection.
- Classification labels and confidence scores.
- Object detection with bounding boxes.
- Segmentation overlays and individual masks.
- Feature fusion and model fusion predictions.
- Side-by-side model comparison.
- Individual model inference times.
- Inference time comparison charts.
- Downloadable JSON inspection results.
- Dataset descriptions and experimental results.

## 4. Datasets

The project uses four road damage datasets:

| Dataset | Task |
|---|---|
| Multiclass Road Surface Damage | Damage type classification |
| PavementSense | Damage severity classification |
| Road Damage Dataset | Object detection |
| Pothole Mix | Image segmentation |

Dataset descriptions, distributions, sources and evaluation
results are available on the About page.

## 5. Project Structure

```
MIRSAD_Web_App/
    app.py
    requirements.txt
    README.md
    backend/
    backend_optimized/
        classification.py
        detection.py
        segmentation.py
        fusion.py
        model_registry.py
        road_engine.py
        rd_settings.py
        startup.py
    data/
    static/
    templates/
        index.html
        inspect.html
        results.html
        about.html
    backup/
    backups/
```

The trained model files are stored separately in the shared
Road Damage - Team Workspace directory.

## 6. Technologies

- Python
- Flask
- HTML, CSS and JavaScript
- TensorFlow and Keras
- PyTorch and Torchvision
- Scikit-learn
- OpenCV
- Ultralytics
- Segmentation Models PyTorch
- Google Colab

## 7. Installation and Setup

The application was developed and tested in Google Colab
using a CPU runtime.

### Step 1: Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Step 2: Set the project directory

```python
%cd "/content/drive/MyDrive/MIRSAD_Web_App"
```

### Step 3: Install dependencies if needed

```python
%pip install -r requirements.txt
```

The dependency versions were recorded from the working
development environment. A fresh installation should be
verified before deployment.

### Step 4: Configure model paths

The default model directory is:

```
/content/drive/MyDrive/Road Damage - Team Workspace
```

The trained model files and their original directory
structure must be available.

For a different location, set the ROAD_TEAM_DIR environment
variable before starting the application.

```python
import os

os.environ["ROAD_TEAM_DIR"] = (
    "/content/drive/MyDrive/Road Damage - Team Workspace"
)
```

### Step 5: Start the application

```python
import subprocess
import sys

server = subprocess.Popen([sys.executable, "app.py"])
```

Allow the model initialization process to finish.

### Step 6: Open the website

```python
from google.colab import output

output.serve_kernel_port_as_window(5000)
```

The application uses port 5000.

The Colab runtime must remain active while using the website.

## 8. How to Use MIRSAD

1. Open the Home page.
2. Click Start Inspection.
3. Upload a JPG or PNG road image.
4. Select one or more analysis tasks.
5. Select the desired models.
6. Click Run Inspection.
7. Review the results and model comparisons.
8. Download the inspection results if needed.
9. Start a new inspection to analyze another image.

## 9. Model Serving and Optimization

The optimized backend initializes models at application
startup and reuses loaded model objects during inference.

This reduces repeated model-loading overhead.

The backend provides input validation, error handling,
model predictions and inference timing through a unified
inspection pipeline.

## 10. Functional Testing

The following functional tests were completed successfully:

- Access to all four application pages.
- Initialization of all 43 model options.
- Inspection using all 43 model options.
- Single-model inspection.
- Inspection using models from different tasks.
- Classification confidence visualization.
- Bounding box visualization.
- Segmentation overlay and mask visualization.
- Fusion result visualization.
- Inference time comparison.
- JSON result export.
- Invalid PDF rejection.
- Invalid image content rejection.
- Rejection of images larger than 10 MB.

## 11. Limitations

- Predictions depend on training data and model performance.
- Confidence scores are not equivalent to test accuracy.
- Different models may produce different predictions.
- Inference time depends on the available hardware.
- The current Colab website requires an active runtime.
- The exported JSON contains image references rather than
  embedded image files.

## 12. Educational Disclaimer

MIRSAD was developed for academic and educational purposes.
Its predictions do not replace professional road inspections
or engineering assessments.

---

King Abdulaziz University | Artificial Intelligence II
