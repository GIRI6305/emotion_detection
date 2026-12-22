# Real-Time Facial Emotion Detection

A webcam-based computer-vision demo that detects faces in live video and displays an emotion label using DeepFace.

## How it works

1. Open the default webcam with OpenCV.
2. Detect face regions in each frame using OpenCV's Haar-cascade frontal-face detector.
3. When a face is present, pass the frame to `DeepFace.analyze` with the `emotion` action and OpenCV detector backend.
4. Display the dominant emotion label and face rectangles on the video window.
5. Press `q` to stop the webcam loop.

The emotion analysis uses DeepFace's available pretrained model pipeline; this repository does not contain a separate model-training workflow or a custom-trained emotion classifier.

## Requirements

- Python 3
- A working webcam
- The Python packages in `requirements.txt`

## Setup

```bash
git clone https://github.com/GIRI6305/emotion_detection.git
cd emotion_detection
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
python code.py
```

Allow camera access when prompted. Press `q` in the video window to exit. DeepFace may download model weights during the first run, so the initial launch can take longer and requires an internet connection.

## Implementation

- **OpenCV:** webcam capture, grayscale conversion, Haar-cascade face detection, drawing, and display.
- **NumPy:** frame arrays passed between image-processing functions.
- **DeepFace:** pretrained facial-emotion analysis.

## Limitations and responsible use

- Emotion labels are model estimates, not reliable measurements of a person's internal emotional state.
- Results can vary with lighting, camera quality, pose, occlusion, and model limitations.
- This demo is not intended for hiring, education, healthcare, surveillance, or other consequential decisions.
- Webcam images are processed locally by this script; review the behavior of installed dependencies and do not capture or store other people without their informed consent.
