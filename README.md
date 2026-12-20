# GestureFlow

**A research prototype for real-time Indian Sign Language (ISL) A-Z hand-sign detection.**

Live app: **https://gestureflow-sigma.vercel.app** (frontend on Vercel, backend API on Render: https://gestureflow-api.onrender.com)

GestureFlow reads your hand from a webcam, turns it into a compact set of engineered features, and predicts the ISL letter A-Z in real time. It is an early prototype built to study how far hand-crafted features alone can go. It recognises only the 26 ISL alphabet signs.

![Live demo](Frontend/screenshots/gestureflow_live_demo.png)

## The 122 engineered features

Every frame is reduced to 122 numbers, computed from the MediaPipe Hands landmarks of up to two hands:

| Group | Count | What it holds |
|---|---|---|
| Coordinates | 84 | x and y of the 21 landmarks for each of the two hands (2 x 21 x 2) |
| Signed offsets | 24 | signed distances of the fingertips relative to key points of the hand |
| Finger / palm states | 14 | open or closed state of each finger plus palm orientation, smoothed over the last 5 frames |

The authors are planning an IEEE conference paper on these features.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe Hands in the browser]
    B --> C[21 landmarks per hand]
    C -->|POST /api/predict| D[Backend API]
    D --> E[122 engineered features]
    E --> F[MLP classifier]
    F --> G[Letter A-Z + confidence]
    G --> H[Frontend: word builder + auto-correct]
```

![System architecture](docs/Image/gestureflow_system_architecture.png)

![Workflow](docs/Image/gestureflow_workflow_flowchart.png)

![MediaPipe landmarks](docs/Image/mediapipe_both_hands_landmarks.png)

## Dataset

The ISL landmark dataset is on Kaggle: https://www.kaggle.com/datasets/niladrisarkar2006/gestureflow-isl-dataset

## Folder structure

```
GestureFlow/
├── Backend/            API server, feature extraction, training and data-collection scripts
│   ├── gesture_api.py          HTTP API (/api/health, /api/predict, /api/reset)
│   ├── collection_data.py      feature maths and landmark collection
│   ├── merge_dataset.py        merges the per-user datasets
│   ├── model_train_test.py     trains and evaluates the classifier
│   └── app_model/              trained model used by the API
├── Frontend/           static web app (HTML, CSS, JS, bundled MediaPipe)
├── Result/             evaluation results and the merged dataset
├── docs/Image/         diagrams used in this README
├── .github/workflows/  keeps the hosted backend awake
├── requirements.txt    Python packages of the development environment
└── LICENSE
```

## Run locally

Python 3.11 with the pinned versions in `requirements.txt` (for example mediapipe 0.10.21, scikit-learn 1.6.1, numpy 1.26.4):

```
pip install -r requirements.txt
python Backend/gesture_api.py
```

Open http://127.0.0.1:8000. Leave `Frontend/config.js` pointing to the hosted API, or set `window.GF_API = ''` to use the local server.

## Notes

- Research prototype: accuracy depends on lighting, camera and signer.
- Hosted backend may take a moment to wake up; the page shows "Starting server..." until it answers.
