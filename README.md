# Driver Distraction Detection

Real-time driver distraction classification from a webcam feed using TensorFlow Lite.  
Runs on any PC with a webcam — no Raspberry Pi or GPIO hardware required.

## Classes detected

| ID | Class |
|----|-------|
| 0  | safe driving |
| 1  | texting – right |
| 2  | talking on the phone – right |
| 3  | texting – left |
| 4  | talking on the phone – left |
| 5  | operating the radio |
| 6  | drinking |
| 7  | reaching behind |
| 8  | hair and makeup |
| 9  | talking to passenger |

---

## Requirements

- Python 3.8 – 3.11
- A webcam (built-in or USB)

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/ogfaraz/Driver-Distraction-Detection.git
cd Driver-Distraction-Detection
git checkout pc-compatible
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Then install **one** of the following for TFLite inference:

```bash
# Lightweight (recommended)
pip install tflite-runtime

# OR full TensorFlow
pip install tensorflow
```

> **Note:** If `tflite-runtime` wheels are not available for your Python version,  
> use `pip install tensorflow` instead. The detection script handles both automatically.

---

## Usage

```bash
# Default — webcam 0, 1280×720, MobileNetV2 model
python detect.py

# Custom camera index and resolution
python detect.py --camera 1 --resolution 640x480

# Different model or confidence threshold
python detect.py --model trained_models/model_mobinetv2_optimsize.tflite --threshold 0.6
```

### All options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `trained_models/model_mobinetv2_optimsize.tflite` | Path to `.tflite` model |
| `--labels` | `trained_models/labels.txt` | Path to labels file |
| `--resolution` | `1280x720` | Camera resolution (`WxH`) |
| `--camera` | `0` | Camera device index |
| `--threshold` | `0.5` | Minimum confidence to show a prediction |

Press **Q** to quit the detection window.

---

## Available models

| File | Architecture |
|------|--------------|
| `model_mobinetv2_optimsize.tflite` | MobileNetV2 (default, fastest) |
| `model_mobinet_optimsize.tflite` | MobileNetV1 |
| `model_inceptionv3.tflite` | InceptionV3 |
| `model_xception_optimsize.tflite` | Xception |
| `model_res50.tflite` | ResNet-50 |
| `model_dense.tflite` | DenseNet |

---

## Project structure

```
Driver-Distraction-Detection/
├── detect.py               ← main detection script
├── requirements.txt
├── README.md
└── trained_models/
    ├── labels.txt
    └── *.tflite            ← pre-trained model files
```

---

## Integration note

This module is designed to be integrated into a larger multi-module system  
that can be embedded on a Raspberry Pi.  The detection logic in `detect.py`  
is kept self-contained to make integration straightforward.

---

## Credits

Original Raspberry Pi implementation:  
[himasha0421/Driver-Distraction-Detection-With-Pi](https://github.com/himasha0421/Driver-Distraction-Detection-With-Pi)  
Webcam streaming based on Adrian Rosebrock / PyImageSearch.
