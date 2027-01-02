# GestureFlow

**Real-time Indian Sign Language (ISL) A-Z alphabet recognition from a webcam, built on 122 engineered hand features.**

<h2 align="center">Tech Stack</h2>

<p align="center">
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/python-dark.svg"><img src="docs/tech/python.svg" width="84" alt="Python"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/javascript-dark.svg"><img src="docs/tech/javascript.svg" width="84" alt="JavaScript"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/html-dark.svg"><img src="docs/tech/html.svg" width="84" alt="HTML"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/css-dark.svg"><img src="docs/tech/css.svg" width="84" alt="CSS"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/mediapipe-dark.svg"><img src="docs/tech/mediapipe.svg" width="84" alt="MediaPipe"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/scikitlearn-dark.svg"><img src="docs/tech/scikitlearn.svg" width="84" alt="scikit-learn"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/numpy-dark.svg"><img src="docs/tech/numpy.svg" width="84" alt="NumPy"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/pandas-dark.svg"><img src="docs/tech/pandas.svg" width="84" alt="pandas"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/scipy-dark.svg"><img src="docs/tech/scipy.svg" width="84" alt="SciPy"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/opencv-dark.svg"><img src="docs/tech/opencv.svg" width="84" alt="OpenCV"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/matplotlib-dark.svg"><img src="docs/tech/matplotlib.svg" width="84" alt="Matplotlib"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/seaborn-dark.svg"><img src="docs/tech/seaborn.svg" width="84" alt="seaborn"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/azure-dark.svg"><img src="docs/tech/azure.svg" width="84" alt="Azure"></picture></a>
<a href="#tools-and-versions"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/tech/vercel-dark.svg"><img src="docs/tech/vercel.svg" width="84" alt="Vercel"></picture></a>
</p>

> A mini project of the 3rd year (5th semester), B.Tech in Computer Science and Business Systems (CSBS), Department of CSBS, Techno India University, West Bengal, under the guidance of Subhajyoti Barman, Assistant Professor.

GestureFlow is a research prototype. It watches your hand through the webcam, turns the 21 MediaPipe hand landmarks of each hand into 122 engineered features, and a small neural network (MLP) predicts which of the 26 ISL alphabet signs you are making. Letters you hold are added to a word, and a built-in auto-correct fixes common slips when you finish the word.

- **Live demo:** https://gestureflow-sigma.vercel.app
- **Backend API:** https://gestureflow-api.centralindia.cloudapp.azure.com (a small always-on Azure server in Central India)
- **Dataset:** https://www.kaggle.com/datasets/niladrisarkar2006/gestureflow-isl-dataset

![GestureFlow web app](docs/ui.png)

> GestureFlow is an early prototype. It recognises only the 26 static A-Z ISL hand signs. It is not a full sign language translator.

---

## Table of contents

1. [Why this project](#why-this-project)
2. [How it works](#how-it-works)
3. [The 122 engineered features](#the-122-engineered-features)
4. [Preprocessing and model](#preprocessing-and-model)
5. [Dataset](#dataset)
6. [Results](#results)
7. [Web app](#web-app)
8. [Tools and versions](#tools-and-versions)
9. [Folder structure](#folder-structure)
10. [Run it locally](#run-it-locally)
11. [API](#api)
12. [Limitations](#limitations)
13. [Future work](#future-work)
14. [Project report](#project-report)
15. [Conclusion](#conclusion)
16. [Suggestions](#suggestions)
17. [Team](#team)
18. [License](#license)

---

## Why this project

Many recognisers for sign language letters feed raw landmark positions straight into a classifier and test on the same people they trained on. That makes the numbers look good but says little about a new signer. Some ISL letters also look almost the same in landmark positions and differ only in which fingers are bent or which way the palm faces.

GestureFlow was built to answer one question: **do hand-crafted descriptors of the hand (finger states, palm direction, signed offsets) help a model recognise ISL letters from signers it has never seen?** To test this honestly, the model is trained on one signer and tested only on four different signers.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe Hands in the browser]
    B --> C[21 landmarks per hand, up to 2 hands]
    C -->|POST /api/predict| D[Backend API]
    D --> E[122 engineered features]
    E --> F[Preprocessing: 141 model inputs]
    F --> G["MLP 141 → 128 → 64 → 32 → 26"]
    G --> H[Letter A-Z + confidence]
    H --> I[Frontend: word builder + auto-correct]
```

1. **Hand landmarks.** MediaPipe Hands finds up to two hands in each camera frame and returns 21 landmarks per hand (wrist, knuckles, joints and fingertips), both as image coordinates and as 3D "world" coordinates.
2. **Frame screening (during data collection).** A frame is only saved as a sample when the required hands are found (one or two, depending on the letter), the wrist has moved at least **0.025** (normalised units) on both axes since the last saved sample, and the RMS distance over the 84 coordinate values is at least **0.012** from each of the last **5** saved samples of the same signer and letter. This keeps near-identical frames out of the dataset. Rejected frames are skipped and the reason is shown on screen.
3. **Feature extraction.** The landmarks are turned into 122 features (explained below). The live API uses the *same* functions as the data collector, so training and live prediction cannot drift apart.
4. **Classification.** The features are preprocessed into 141 inputs and passed through the MLP, which outputs a probability for each of the 26 letters. The top letter is checked against the hand pattern seen for that letter in training, and a prediction that does not fit is rejected.

![System architecture](docs/Image/gestureflow_system_architecture.png)

![Workflow](docs/Image/gestureflow_workflow_flowchart.png)

![MediaPipe hand landmarks on both hands](docs/Image/mediapipe_both_hands_landmarks.png)

## The 122 engineered features

Every accepted frame becomes one row of 122 features in three groups:

| Group | Count | What it holds |
|---|---|---|
| Landmark coordinates | 84 | x and y of the 21 landmarks of the left and right hand (2 hands × 21 × 2) |
| Signed offsets | 24 | direction-keeping offsets inside each hand and between the two hands |
| Categorical descriptors | 14 | open/closed state of each finger, palm orientation and overall hand pose, for each hand |

### 1. Landmark coordinates (84)

For a landmark at pixel position (X, Y) in a frame of width W and height H, the stored values are `x = X / W` and `y = Y / H` (MediaPipe already returns them in these units). Each hand gives 21 × 2 = 42 values (`Lx0 … Ly20`, `Rx0 … Ry20`). When a hand is not in the frame, its values are set to zero. For one-hand letters the detected hand goes in the right-hand slot.

### 2. Signed offsets (24)

Unlike a plain distance, a signed offset keeps *direction*: whether one point is left, right, above or below another.

**Within each hand (6 per hand, 12 in total).** The thumb tip (landmark 4) is the reference point:

| Columns (left / right) | Offset from the thumb tip (4) to |
|---|---|
| `TILx, TILy` / `TIRx, TIRy` | index fingertip (8) |
| `LD45x, LD45y` / `RD45x, RD45y` | index base knuckle (5) |
| `LD46x, LD46y` / `RD46x, RD46y` | index middle joint (6) |

**Between the hands (12).** Each right-hand point is paired with the same left-hand point, offset = right − left:

| Columns | Landmark pair |
|---|---|
| `Wx, Wy` | wrists (0) |
| `DBTTx, DBTTy` | thumb tips (4) |
| `DBIIx, DBIIy` | index tips (8) |
| `DBMMx, DBMMy` | middle tips (12) |
| `DBRRx, DBRRy` | ring tips (16) |
| `DBLLx, DBLLy` | little-finger tips (20) |

These between-hand offsets are zero when either hand is missing.

### 3. Categorical descriptors (14, 7 per hand)

**Finger states (5 per hand, `T I M R L`): 0 = closed, 1 = open.** These use the 3D world landmarks, so they do not change when the hand is rotated.

- *Index, middle, ring and little finger:* reach ratio `ρ = d(wrist, tip) / d(wrist, base knuckle)`.
  - open if `ρ ≥ 1.45`
  - closed if `ρ ≤ 1.15`
  - in between (half bent): open only if the angle at the middle joint (MCP–PIP–DIP) is at least **135°**
- *Thumb:* open only when the angle at its tip joint (landmarks 2–3–4) is at least **130°** **and** the thumb tip is held away from the hand: its distance to the nearest index, middle or ring joint (landmarks 5, 6, 7, 9, 10, 11, 13, 14), divided by the palm width `d(5, 17)`, is at least **0.55**.
- Each finger state is smoothed by a majority vote over the last **5** valid frames (ties go to the most recent frame).

**Palm orientation (1 per hand): Front, Back or Side.** With `u` = wrist → index base knuckle (5) and `v` = wrist → little-finger base knuckle (17), the score is `c = η (uₓ·v_y − u_y·vₓ)`, where `η = +1` for the right hand and `−1` for the left. `c ≥ 0.015` → Front, `c ≤ −0.015` → Back, anything in between → Side (palm nearly edge-on to the camera).

**Hand pose (1 per hand):** 0 = all five fingers closed, 1 = all five open, 2 = mixed.

## Preprocessing and model

- **Numerical features (108 = 84 coordinates + 24 offsets):** missing values filled with the training median of each feature, then standardised with the training mean and standard deviation, `z = (x − μ) / σ`.
- **Categorical features (14):** one-hot encoded into **33** indicators (10 finger states → 20, 2 palm orientations → 7, 2 hand poses → 6).
- So each sample enters the network as **108 + 33 = 141 inputs**. All preprocessing values are learned from the training signer only and reused unchanged on the test signers.

**Classifier: multilayer perceptron (scikit-learn `MLPClassifier`)**

| Setting | Value |
|---|---|
| Layers | 141 inputs → 128 → 64 → 32 hidden → 26 outputs (softmax) |
| Activation | tanh |
| Optimiser | Adam, learning rate 0.001 |
| L2 penalty (alpha) | 0.0001 |
| Batch size | 32 |
| Max epochs | 500 (tolerance 0.00003, patience 10) |
| Random seed | 42 |

Nine classifier set-ups were compared on the same features and the same signer-wise split: MLP (tanh), MLP (ReLU), logistic regression, SVM (RBF kernel), Random Forest, Gradient Boosting, AdaBoost, Decision Tree and Gaussian Naive Bayes. The tanh MLP gave the highest mean accuracy and was chosen.

## Dataset

The landmark dataset is public on Kaggle: https://www.kaggle.com/datasets/niladrisarkar2006/gestureflow-isl-dataset

| Signer | Samples per letter | Total samples | Used for |
|---|---|---|---|
| Sayandeep | 300 | 7,800 | Training |
| Abhirup | 100 | 2,600 | Testing |
| Saumabrata | 100 | 2,600 | Testing |
| Adipsha | 100 | 2,600 | Testing |
| Niladri | 100 | 2,600 | Testing |
| **Total** | | **18,200** | |

- 26 letters (A-Z), five signers.
- **Signer-independent split:** the model is trained on one signer (7,800 samples) and tested on four signers it has never seen (10,400 samples).
- Each row holds the 122 features and the letter label. The merged per-signer CSVs are in `Result/merged_dataset/`.

### Get the dataset

1. Open the Kaggle link above: https://www.kaggle.com/datasets/niladrisarkar2006/gestureflow-isl-dataset
2. Sign in to Kaggle and click **Download**.
3. Unzip the download and put the per-signer CSV files (`<Signer>_merged.csv`) in `Result/merged_dataset/`.

The repository already ships these files in that folder, so this is only needed for a fresh copy or your own experiments. The server (`Backend/gesture_api.py`) reads the training file `Sayandeep(Train)_merged.csv` from `Result/merged_dataset/`, and `Backend/model_train_test.py` takes the training and test CSV paths as arguments, for example `python Backend/model_train_test.py "Result/merged_dataset/Sayandeep(Train)_merged.csv" Result/merged_dataset/Abhirup_merged.csv`.

## Results

**Mean accuracy on the four unseen signers: 98.70%** (10,265 of 10,400 test samples correct).

| Test signer | Accuracy |
|---|---|
| Abhirup | 98.77% |
| Adipsha | 99.58% |
| Niladri | 98.92% |
| Saumabrata | 97.54% |
| **Mean** | **98.70%** |

**Effect of the input representation** (same 10,400 test samples):

| Input | Correct | Mean accuracy |
|---|---|---|
| 84 raw coordinates | 1,443 | 13.88% |
| 84 normalised coordinates | 9,881 | 95.01% |
| **122 engineered features (final model)** | **10,265** | **98.70%** |

The 122 engineered features score **3.69 percentage points** above normalised coordinates alone. The coordinate-only models were controlled runs while the 122-feature result is the final model, so this compares the three set-ups rather than isolating the effect of the features alone.

The most confused pair is **M and N** (23 errors between them). C and N have the lowest recall, 383 of 400 correct each.

Confusion matrices, classification reports, predictions and the trained model for each test signer are in `Result/`.

## Web app

The app runs in the browser at https://gestureflow-sigma.vercel.app.

- **Live detection:** press **Start camera**. MediaPipe Hands runs in the browser and draws the hand skeleton on the video. The detected letter and its confidence are shown in the ring on the right.
- **Steady letters:** a letter is accepted when at least 2 of the last 3 frames agree, so a single wrong frame does not change the result.
- **Word builder:** hold a sign for about 200 ms to add the letter to the word. Only a letter read with more than 95% confidence is added. **Space** finishes the word, **Backspace** removes the last letter and **Clear** empties the word.
- **Auto-correct:** when a word is finished, a misspelt word is swapped for the closest real word (within 1 or 2 edits) from a built-in word list. Swaps between letters the model tends to mix up (M/N, R/T, U/V, C/O, E/F) count as only half an edit, and the app briefly shows what it fixed.
- **Server wake-up:** the page shows "Starting server…" until the backend answers. The backend runs on an always-on Azure server, so this is normally a moment.

## Tools and versions

| Part | Tools |
|---|---|
| Hand tracking | MediaPipe Hands (Python 0.10.21 for data collection; the JavaScript build is bundled in `Frontend/vendor/` for the browser) |
| Model and preprocessing | scikit-learn 1.6.1, NumPy 1.26.4, pandas 2.2.3, SciPy 1.17.1, joblib 1.4.2 |
| Data collection | OpenCV (opencv-contrib-python 4.11.0.86) |
| Charts and evaluation | Matplotlib 3.10.0, seaborn 0.13.2 |
| Backend | Python 3.11.9, standard-library HTTP server (`Backend/gesture_api.py`) |
| Frontend | HTML, CSS, JavaScript (no framework) |
| Hosting | Vercel (frontend), Microsoft Azure (backend) |

The full pinned list is in `requirements.txt`. The slim list used for hosting the API is in `Backend/requirements-server.txt`.

The logos at the top come from [Simple Icons](https://simpleicons.org/) (CC0) and [Devicon](https://devicon.dev/) (MIT, © 2015 konpa). The names and logos belong to their owners. The letters below them are [Inter](https://github.com/rsms/inter), SIL Open Font License 1.1.

## Folder structure

```
GestureFlow/
├── Backend/
│   ├── gesture_api.py            HTTP API and static file server (/api/health, /api/predict, /api/reset)
│   ├── collection_data.py        webcam / video data collection, frame screening and the 122-feature maths
│   ├── merge_dataset.py          merges each signer's per-letter CSVs into one file with the 122 columns
│   ├── model_train_test.py       trains the model on one signer and evaluates it on the others
│   ├── Initial_pipeline.py       first prototype of the landmark pipeline
│   ├── camera_test.py            quick webcam check
│   ├── handland_marks_test.py    quick hand-landmark check
│   ├── requirements-server.txt   slim dependencies for hosting the API
│   └── app_model/                trained model loaded by the API
├── Frontend/
│   ├── index.html, styles.css, app.js     the web app
│   ├── config.js                          where the app finds the API
│   ├── words.txt, names.txt, common.txt   word lists for auto-correct
│   └── vendor/mediapipe-hands/            bundled MediaPipe Hands for the browser
├── Result/
│   ├── merged_dataset/           one merged CSV per signer
│   └── GestureFlow_train(...)_test(...)_result/   per-signer confusion matrix, report, predictions, model
├── Report/                       the GestureFlow Encyclopedia, a guidebook of the whole project
├── docs/                         UI screenshot, diagrams and logos used in this README
├── requirements.txt              pinned Python packages of the development environment
└── LICENSE
```

## Run it locally

You need Python 3.11 and a webcam.

```bash
git clone https://github.com/CodingNIL/GestureFlow.git
cd GestureFlow
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

To use your own computer as the backend, open `Frontend/config.js` and set:

```js
window.GF_API = '';
```

Then start the server:

```bash
python Backend/gesture_api.py
```

Open http://127.0.0.1:8000 and press **Start camera**. The server loads the trained model from `Backend/app_model/`; add `--retrain` to train it again from the training CSV. Use `--host` and `--port` to change where it listens.

Leaving `config.js` as it is makes the page use the hosted backend on Azure instead.

**Collect your own data, merge it and train:**

```bash
python Backend/collection_data.py    # record samples for a signer and letter
python Backend/merge_dataset.py      # merge the per-letter CSVs of each signer
python Backend/model_train_test.py   # train on one signer and test on the others
```

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | none | model information and the hand pattern each letter was seen with |
| POST | `/api/predict` | `{"session": "...", "hands": [{"side", "landmarks", "world"}]}` | predicted letter, confidence and whether it was accepted |
| POST | `/api/reset` | `{"session": "..."}` | clears the finger-smoothing history for that session |

## Limitations

- **Few signers.** Five signers in total, and the model is trained on just one, so results on a wider population of ISL users are not yet measured.
- **Related samples.** Many samples of a signer and letter come from the same recording session, so the 10,400 test samples are not 10,400 fully independent tests.
- **Alphabet only.** Only the 26 static, isolated letters are recognised. Words signed as a whole, sentences and signs that involve movement are not covered.
- **Similar letters.** Visually similar letters, most often M and N, are still sometimes confused.
- **Screened frames.** Accuracy was measured on frames that passed the collection screening, not on every frame of an unrestricted live camera feed.
- **Single run per setting.** Each set-up was trained once with seed 42; results across several seeds are not yet reported.
- **Real-world conditions.** Live accuracy depends on lighting, camera quality, background and the signer.

## Future work

- Collect data from more signers with different signing styles, and from separate recording sessions.
- Extend recognition to dynamic ISL signs that involve movement, and to continuous signing.
- Add geometric features aimed at telling similar letters such as M and N apart.
- Keep a fully held-out group of signers and sessions for a final test, and repeat training with different seeds.
- Study how much each feature group contributes on its own.

The authors are working on an IEEE conference paper on these engineered features. An extended version for all of Indian Sign Language is planned after it, as the [conclusion](#conclusion) says.

## Project report

The full details of this project are in the [GestureFlow Encyclopedia](Report/GestureFlow%20Encyclopedia.pdf), a guidebook of 112 pages in the folder [`Report`](Report). It covers Indian Sign Language, the features, the model, the results and the web app.

## Conclusion

GestureFlow began with one question: do hand-crafted descriptors of the hand help a model to recognise ISL letters from signers it has never seen? On this dataset, the model with all 122 engineered features reached a mean accuracy of **98.70%** on four unseen signers, against 95.01% with normalised coordinates alone. [Results](#results) says how far these two numbers can be compared, and the [limitations](#limitations) are written down.

**This project is complete for what it covers: the 26 static hand signs of the ISL alphabet, A to Z.** The dataset, the features, the model, the web app and the guidebook are finished, and the app is live. It does not cover the rest of Indian Sign Language, such as whole words, sentences and signs that move.

**What comes next:** the authors plan to develop an extended version in the future, with the aim of covering all of Indian Sign Language. Right now, they are focusing on publishing an IEEE paper on this work. This README will be updated later to say whether the paper has been published. First ideas are under [Future work](#future-work).

## Suggestions

Did you find a problem, or do you have an idea? Please write it on the Issues page of this repository. The button opens a new one. You need a free GitHub account for it.

<a href="https://github.com/SAYANDEEP-2003/GestureFlow/issues/new"><img src="docs/suggest.svg" alt="Write a suggestion" width="230"></a>

This helps to understand it quickly:

- **Where:** the web app, the code, the dataset, or the part of this README
- **Which letter** you signed, with one hand or two, and what the app showed instead
- **With what:** a laptop, a tablet or a phone, and which browser
- **The light and the camera,** if the hand was not found

Everyone can read an issue, so please leave out anything private, such as a picture that shows your face. You can also read [what others have written](https://github.com/SAYANDEEP-2003/GestureFlow/issues).

## Team

Mini project, Department of Computer Science and Business Systems (CSBS), Techno India University, West Bengal. Guide: Subhajyoti Barman, Assistant Professor.

| Author | Role in the dataset |
|---|---|
| Niladri Sarkar | Test signer |
| Abhirup Aich | Test signer |
| Sayandeep Biswas | Training signer |
| Adipsha Debnath | Test signer |
| Saumabrata Saha | Test signer |

All five are both authors and signers.

## License

MIT License. See [LICENSE](LICENSE).
