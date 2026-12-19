"""GestureFlow data collection: webcam and imported-video gesture collection.

Records live camera video in selfie orientation. Imported videos are assumed
already mirrored and processed as saved. Uses 122 timestamp-free CSV features.
"""

import argparse
import csv
import re
import shutil
from pathlib import Path

if __package__:
    from .merge_dataset import (
        CROSS_HAND_COLUMNS, LEFT_EXTRA_COLUMNS, RIGHT_EXTRA_COLUMNS, get_csv_columns,
    )
else:
    from merge_dataset import (
        CROSS_HAND_COLUMNS, LEFT_EXTRA_COLUMNS, RIGHT_EXTRA_COLUMNS, get_csv_columns,
    )

import cv2
import math
import time
import os
from collections import deque
import mediapipe as mp
import pandas as pd

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# -------------------- SETTINGS --------------------
# Both axes must move by at least this normalized fraction of frame size,
# measured against the last ACCEPTED sample (or initial valid pose).
# At 640x480: 0.025 corresponds to about 16px horizontally and 12px vertically.
X_VARIATION_THRESHOLD = 0.025
Y_VARIATION_THRESHOLD = 0.025
DEFAULT_SAMPLE_TARGET = 100
SNAPSHOT_EVERY = 1          # exactly one image per accepted sample
START_DELAY_SECONDS = 3  # only for live camera; recorded video is processed from frame 1
DUPLICATE_RMS_THRESHOLD = 0.012  # normalized XY landmark RMS vs recent saved samples
DUPLICATE_HISTORY_SIZE = 5      # compare against the last 5 saved samples (per signer and letter)
VIDEO_FPS_FALLBACK = 30.0
BASE_FOLDER = Path(__file__).resolve().parent

# -------------------- HAND FUNCTIONS --------------------
def calculate_distance(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)

def calculate_angle(a, b, c):
    v1 = (a.x - b.x, a.y - b.y)
    v2 = (c.x - b.x, c.y - b.y)

    dot = sum(x * y for x, y in zip(v1, v2))
    magnitude = math.sqrt(sum(x ** 2 for x in v1)) * math.sqrt(sum(x ** 2 for x in v2))

    if magnitude == 0:
        return 0

    return math.degrees(math.acos(max(-1, min(1, dot / magnitude))))

def get_hand_orientation(hand, label):
    p = hand.landmark

    wrist = p[0]
    index = p[5]
    pinky = p[17]

    # Calculate the orientation of the palm using the hand landmark plane.
    cross_z = (
        (index.x - wrist.x) * (pinky.y - wrist.y)
        - (index.y - wrist.y) * (pinky.x - wrist.x)
    )

    sign = 1 if label == "Right" else -1
    oriented_cross = cross_z * sign

    # Front / Back threshold.
    # If the palm is almost parallel to the camera, it is treated as Side.
    SIDE_THRESHOLD = 0.015

    if abs(oriented_cross) < SIDE_THRESHOLD:
        return "Side"

    if oriented_cross > 0:
        return "Front"

    return "Back"

# -------------------- FINGER STATE DETECTION --------------------
# Finger encoding: 0 = Closed, 1 = Open.
#
# The old rule measured tip-to-knuckle distance in 2D (x, y only) and divided
# by palm width. That breaks as soon as the hand turns: a finger curled toward
# the camera looks short, and a bent finger seen from the side looks long, so
# closed fingers were often stored as open. The rule below uses the 3D world
# landmarks (x, y AND z), so the result does not depend on how the hand is
# rotated.
#
#   Index / Middle / Ring / Little
#     reach     = |wrist -> tip| / |wrist -> MCP knuckle|
#                 (about 1.6-2.2 when straight, about 0.6-0.9 when curled)
#     pip_angle = angle at the middle joint (MCP-PIP-DIP), about 160-180 when
#                 straight
#       reach >= FINGER_OPEN_REACH    -> open
#       reach <= FINGER_CLOSED_REACH  -> closed
#       in between (half bent)        -> the PIP angle decides
#
#   Thumb
#     open only if the tip joint is reasonably straight (IP angle) AND the tip
#     is held away from the hand. A closed thumb rests on the curled fingers or
#     on the palm, so its tip stays close to the index / middle / ring finger
#     joints (distance in palm widths). A thumb pressed flat against the side of
#     the hand therefore counts as closed; set THUMB_AWAY_FROM_HAND to 0 if you
#     want any straight thumb to count as open.
#
FINGER_OPEN_REACH = 1.45
FINGER_CLOSED_REACH = 1.15
FINGER_PIP_OPEN_ANGLE = 135        # degrees
THUMB_IP_OPEN_ANGLE = 130          # degrees
THUMB_AWAY_FROM_HAND = 0.55        # palm widths
THUMB_NEAR_JOINTS = (5, 6, 7, 9, 10, 11, 13, 14)   # index / middle / ring joints
SMOOTH_FRAMES = 5                  # majority vote over the last N frames

FINGER_JOINTS = {                  # (MCP, PIP, DIP, TIP) landmark indexes
    "Index": (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring": (13, 14, 15, 16),
    "Little": (17, 18, 19, 20)
}

def distance_3d(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)

def angle_3d(a, b, c):
    v1 = (a.x - b.x, a.y - b.y, a.z - b.z)
    v2 = (c.x - b.x, c.y - b.y, c.z - b.z)

    dot = sum(x * y for x, y in zip(v1, v2))
    magnitude = math.sqrt(sum(x ** 2 for x in v1)) * math.sqrt(sum(x ** 2 for x in v2))

    if magnitude == 0:
        return 0

    return math.degrees(math.acos(max(-1, min(1, dot / magnitude))))

def classify_fingers(world):
    # Single-frame classification. Returns {"Thumb": 0/1, ...} or None if the
    # hand geometry is unusable.
    p = world.landmark

    palm_width = distance_3d(p[5], p[17])

    if palm_width <= 0:
        return None

    status = {}

    # Thumb
    ip_angle = angle_3d(p[2], p[3], p[4])
    away_from_hand = min(distance_3d(p[4], p[i]) for i in THUMB_NEAR_JOINTS) / palm_width

    if ip_angle >= THUMB_IP_OPEN_ANGLE and away_from_hand >= THUMB_AWAY_FROM_HAND:
        status["Thumb"] = 1
    else:
        status["Thumb"] = 0

    # Index, Middle, Ring, Little
    for name, (mcp, pip, dip, tip) in FINGER_JOINTS.items():
        wrist_to_mcp = distance_3d(p[0], p[mcp])

        if wrist_to_mcp <= 0:
            return None

        reach = distance_3d(p[0], p[tip]) / wrist_to_mcp

        if reach >= FINGER_OPEN_REACH:
            status[name] = 1
        elif reach <= FINGER_CLOSED_REACH:
            status[name] = 0
        else:
            pip_angle = angle_3d(p[mcp], p[pip], p[dip])
            status[name] = 1 if pip_angle >= FINGER_PIP_OPEN_ANGLE else 0

    return status

def get_hand_position(status):
    # Full hand position: 0 = every finger closed, 1 = every finger open,
    # 2 = mixed.
    states = list(status.values())

    if all(state == 0 for state in states):
        return 0

    if all(state == 1 for state in states):
        return 1

    return 2

def get_finger_status(world):
    # Stateless version (no smoothing).
    status = classify_fingers(world)

    if status is None:
        return None, None

    return status, get_hand_position(status)

class FingerTracker:
    # One tracker per hand (Left / Right). Keeps the last few frames and
    # returns the majority vote for each finger, so a single noisy frame
    # cannot flip a stored finger state.

    def __init__(self, window=SMOOTH_FRAMES):
        self.history = deque(maxlen=window)

    def reset(self):
        self.history.clear()

    def update(self, world):
        raw = classify_fingers(world)

        if raw is None:
            return None, None

        self.history.append(raw)
        frames = len(self.history)

        status = {}

        for name in raw:
            open_votes = sum(frame_state[name] for frame_state in self.history)

            if open_votes * 2 > frames:
                status[name] = 1
            elif open_votes * 2 < frames:
                status[name] = 0
            else:
                status[name] = raw[name]     # tie: trust the newest frame

        return status, get_hand_position(status)

# -------------------- DISPLAY FUNCTIONS --------------------
def draw_landmark_numbers(frame, hand):
    h, w = frame.shape[:2]

    for i, point in enumerate(hand.landmark):
        x = int(point.x * w)
        y = int(point.y * h)

        cv2.putText(frame,str(i),(x + 4, y - 4),cv2.FONT_HERSHEY_SIMPLEX,0.35,(0, 0, 0),3,cv2.LINE_AA)    # Black outline
        cv2.putText(frame,str(i),(x + 4, y - 4),cv2.FONT_HERSHEY_SIMPLEX,0.35,(255, 255, 0),1,cv2.LINE_AA)  # Landmark number

def draw_text(frame,text,y,color=(45, 45, 45),outline=(235, 235, 235),thickness=1):

    cv2.putText(frame,text,(28, y),cv2.FONT_HERSHEY_SIMPLEX,0.72,outline,thickness + 3,cv2.LINE_AA)
    cv2.putText(frame,text,(28, y),cv2.FONT_HERSHEY_SIMPLEX,0.72,color,thickness,cv2.LINE_AA)

def save_snapshot(clean_frame, all_hands, path):
    # clean_frame is the camera image with no text on it. The hand landmarks
    # are drawn only now, when a snapshot is actually due, so normal frames
    # do not pay for the extra drawing.
    for hand in all_hands:
        mp_drawing.draw_landmarks(
            clean_frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )
        draw_landmark_numbers(clean_frame, hand)

    return cv2.imwrite(path, clean_frame)

# -------------------- CSV COLUMNS --------------------
TWO_HAND_ALPHABETS = (
    "A", "B", "D", "E", "F", "G", "H", "J", "K",
    "M", "N", "P", "Q", "R", "S", "T", "W", "X", "Y", "Z"
)

ONE_HAND_ALPHABETS = ("C", "O", "I", "L", "U", "V")

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Little"]

CROSS_HAND_TIP_LANDMARKS = (4, 8, 12, 16, 20)

# Derive row positions from the emitted header so feature additions cannot shift
# coordinates, finger states, or cross-hand data out of alignment.
COLUMN_INDEX = {column: index for index, column in enumerate(get_csv_columns())}
HAND_LAYOUT = {
    name: {
        "coords": COLUMN_INDEX[f"{side}x0"],
        "extras": COLUMN_INDEX[extra_columns[0]],
        "fingers": COLUMN_INDEX[f"{side}T"],
        "orientation": COLUMN_INDEX[f"{name}_Orientation"],
        "position": COLUMN_INDEX[f"{name}_Hand_Position"],
    }
    for side, name, extra_columns in (
        ("L", "Left", LEFT_EXTRA_COLUMNS),
        ("R", "Right", RIGHT_EXTRA_COLUMNS),
    )
}
WRIST_DIST_X_INDEX = COLUMN_INDEX["Wx"]
WRIST_DIST_Y_INDEX = COLUMN_INDEX["Wy"]
CROSS_HAND_START_INDEX = COLUMN_INDEX[CROSS_HAND_COLUMNS[0]]


def create_empty_row(alphabet):
    row_length = len(COLUMN_INDEX)
    # For one-hand letters, the missing hand and all cross-hand features
    # are always 0 (same convention as the baseline implementation).
    if alphabet in ONE_HAND_ALPHABETS:
        return [0] * row_length
    # Two-hand letters require both hands and all features are populated.
    return [pd.NA] * row_length


def add_hand_to_row(row, label, hand, finger_status, hand_position):
    layout = HAND_LAYOUT[label]

    for i, point in enumerate(hand.landmark):
        row[layout["coords"] + i * 2] = point.x
        row[layout["coords"] + i * 2 + 1] = point.y

    # Axis-wise signed offsets, not Euclidean distances.
    # Thumb tip = 4; index fingertip = 8; index MCP = 5; index PIP = 6.
    p = hand.landmark
    extra_values = (
        p[8].x - p[4].x, p[8].y - p[4].y,  # TIL/TIR X,Y
        p[5].x - p[4].x, p[5].y - p[4].y,  # D45 X,Y
        p[6].x - p[4].x, p[6].y - p[4].y,  # D46 X,Y
    )
    for i, value in enumerate(extra_values):
        row[layout["extras"] + i] = value

    for i, name in enumerate(FINGER_NAMES):
        row[layout["fingers"] + i] = finger_status[name]

    orientation = get_hand_orientation(hand, label)
    orientation_code = {"Front": "F", "Back": "B", "Side": "S"}[orientation]
    row[layout["orientation"]] = orientation_code
    row[layout["position"]] = hand_position


def add_wrist_distance(row, detected_hands):
    # EXACT requested rule: right wrist - left wrist, separately for x and y.
    if "Left" in detected_hands and "Right" in detected_hands:
        left_wrist = detected_hands["Left"][0].landmark[0]
        right_wrist = detected_hands["Right"][0].landmark[0]
        row[WRIST_DIST_X_INDEX] = right_wrist.x - left_wrist.x
        row[WRIST_DIST_Y_INDEX] = right_wrist.y - left_wrist.y
    else:
        row[WRIST_DIST_X_INDEX] = 0
        row[WRIST_DIST_Y_INDEX] = 0


def add_cross_hand_finger_distances(row, detected_hands):
    """Five signed X/Y tip separations: right tip minus left tip.

    Thumb 4, index 8, middle 12, ring 16, little 20. If either hand is
    absent, every DB* column is zero (including on a one-hand gesture).
    """
    if "Left" not in detected_hands or "Right" not in detected_hands:
        for index in range(CROSS_HAND_START_INDEX, CROSS_HAND_START_INDEX + len(CROSS_HAND_COLUMNS)):
            row[index] = 0
        return

    left = detected_hands["Left"][0].landmark
    right = detected_hands["Right"][0].landmark
    for finger, tip_index in enumerate(CROSS_HAND_TIP_LANDMARKS):
        base = CROSS_HAND_START_INDEX + 2 * finger
        row[base] = right[tip_index].x - left[tip_index].x
        row[base + 1] = right[tip_index].y - left[tip_index].y

# -------------------- SAFE FOLDER / CSV HELPERS --------------------

def normalize_username(raw_name):
    """Do not let a user-provided name become a path or an invalid Windows name."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', raw_name.strip()).strip(' .')
    if not name or name.upper() in {
        'CON', 'PRN', 'AUX', 'NUL',
        *(f'COM{i}' for i in range(1, 10)),
        *(f'LPT{i}' for i in range(1, 10)),
    }:
        raise ValueError('Please enter a valid username.')
    return name


def get_paths(username, alphabet):
    """<root>/<user>/<user>_Dataset/A.csv + <user>_Snapshots/A/*.png."""
    user_dir = BASE_FOLDER / username
    dataset_dir = user_dir / f'{username}_Dataset'
    snapshot_dir = user_dir / f'{username}_Snapshots' / alphabet
    return user_dir, dataset_dir, snapshot_dir, dataset_dir / f'{alphabet}.csv'


def ensure_folders(user_dir, dataset_dir, snapshot_dir):
    for folder in (user_dir, dataset_dir, snapshot_dir):
        folder.mkdir(parents=True, exist_ok=True)


def open_csv(csv_file, mode):
    # Windows can briefly deny access between successive opens of the same CSV.
    # Retry the open only, so a failed write can never append the same row twice.
    for attempt in range(7):
        try:
            return csv_file.open(mode, newline='', encoding='utf-8')
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.1 * 2 ** attempt)


def load_existing_data(csv_file):
    """Never replace, rename or silently combine an incompatible CSV."""
    if not csv_file.exists():
        return []
    with open_csv(csv_file, 'r') as handle:
        df = pd.read_csv(handle, keep_default_na=True)
    if list(df.columns) != get_csv_columns():
        raise ValueError(
            f'The existing CSV has a different column schema:\n{csv_file}\n'
            'For safety it was NOT modified. Back it up and convert it to '
            f'the {len(COLUMN_INDEX)}-column format (without Timestamp) before continuing.'
        )
    return df.values.tolist()


def append_csv_row(csv_file, data_row):
    """Commit each accepted sample immediately, even if Q ends capture early."""
    first_row = not csv_file.exists() or csv_file.stat().st_size == 0
    with open_csv(csv_file, 'a') as handle:
        writer = csv.writer(handle)
        if first_row:
            writer.writerow(get_csv_columns())
        writer.writerow(data_row)


def saved_hand_label(existing_rows):
    """For one-hand letters, keep the same left/right hand across sessions."""
    labels = set()
    for row in existing_rows:
        for label in ('Left', 'Right'):
            # Account for the new feature columns before the right-hand data.
            offset = HAND_LAYOUT[label]['coords']
            coords = row[offset:offset + 42]
            if any(pd.notna(v) and float(v) != 0.0 for v in coords):
                labels.add(label)
    if len(labels) > 1:
        raise ValueError('Existing one-hand CSV mixes left and right hands; inspect it before adding data.')
    return next(iter(labels)) if labels else None


def landmark_vector_from_row(row, alphabet):
    """XY landmarks in L then R order, including absent-hand zeros.

    Uses HAND_LAYOUT offsets so duplicate detection survives inserted CSV fields.
    """
    indexes = []
    for side in ('Left', 'Right'):
        start = HAND_LAYOUT[side]['coords']
        indexes.extend(range(start, start + 42))
    try:
        values = tuple(float(row[index]) for index in indexes)
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    return values


def is_near_duplicate(candidate, previous_vectors):
    """Reject landmarks nearly identical to any of the recent saved samples given."""
    if candidate is None:
        return True
    threshold_squared = DUPLICATE_RMS_THRESHOLD ** 2 * len(candidate)
    for previous in previous_vectors:
        if len(previous) != len(candidate):
            continue
        squared = sum((a - b) ** 2 for a, b in zip(candidate, previous))
        if squared < threshold_squared:
            return True
    return False


def significant_wrist_movement(detected_hands, baseline, alphabet):
    """Require BOTH X and Y movement for EACH required hand."""
    required = (next(iter(detected_hands)),) if alphabet in ONE_HAND_ALPHABETS else ('Left', 'Right')
    for side in required:
        if side not in baseline or side not in detected_hands:
            return False
        current = detected_hands[side][0].landmark[0]
        old_x, old_y = baseline[side]
        if (abs(current.x - old_x) < X_VARIATION_THRESHOLD
                or abs(current.y - old_y) < Y_VARIATION_THRESHOLD):
            return False
    return True


def current_wrists(detected_hands):
    return {
        side: (hand.landmark[0].x, hand.landmark[0].y)
        for side, (hand, _world) in detected_hands.items()
    }


def unique_video_path(user_dir, username, alphabet, suffix):
    """Retain existing recordings; use _02, _03... for later sessions."""
    stem = f'{username}_{alphabet}_video'
    candidate = user_dir / f'{stem}{suffix}'
    number = 2
    while candidate.exists():
        candidate = user_dir / f'{stem}_{number:02d}{suffix}'
        number += 1
    return candidate


def archive_old_video(source, user_dir, username, alphabet):
    """Copy (never move/delete) an old recording into its user folder."""
    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.parent == user_dir.resolve() and source.name.startswith(f'{username}_{alphabet}_video'):
        return source  # already archived here
    target = unique_video_path(user_dir, username, alphabet, source.suffix.lower())
    shutil.copy2(source, target)
    return target


# -------------------- GUI: CHOOSE INPUT MODE / OLD VIDEO --------------------

def choose_mode(alphabet):
    """A true drop-down on desktops; numbered terminal fallback without Tk."""
    try:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
        root.title(f'GestureFlow - {alphabet} data source')
        root.geometry('370x180')
        root.resizable(False, False)
        selected = {'mode': None}
        tk.Label(root, text=f'Collect alphabet {alphabet}', font=('Arial', 12, 'bold')).pack(pady=(18, 8))
        tk.Label(root, text='Choose a data source:').pack()
        choice = tk.StringVar(value='Live data (camera)')
        dropdown = ttk.Combobox(
            root, textvariable=choice, state='readonly', width=25,
            values=('Live data (camera)', 'Old data (video file)')
        )
        dropdown.pack(pady=8)
        dropdown.current(0)

        def submit():
            selected['mode'] = 'live' if choice.get().startswith('Live') else 'old'
            root.destroy()

        ttk.Button(root, text='Continue', command=submit).pack()
        root.bind('<Return>', lambda _event: submit())
        root.mainloop()
        return selected['mode']  # None means cancelled
    except Exception as exc:
        print(f'Drop-down unavailable ({exc}); using terminal selection.')
        while True:
            value = input('Select 1 = Live data, 2 = Old video (or exit): ').strip().lower()
            if value in ('1', 'live'):
                return 'live'
            if value in ('2', 'old'):
                return 'old'
            if value in ('exit', 'q'):
                return None
            print('Enter 1 or 2.')


def choose_old_video():
    """Open Explorer/Finder via Tk; accept typed paths without a GUI."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.update()
        selected = filedialog.askopenfilename(
            parent=root,
            title='Select an old gesture collection video',
            filetypes=[
                ('Video files', '*.mp4 *.avi *.mov *.mkv *.wmv *.webm *.m4v'),
                ('All files', '*.*'),
            ],
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception as exc:
        print(f'File chooser unavailable ({exc}).')
        path = input('Enter full path to the old video (blank to cancel): ').strip().strip('"').strip("'")
        return Path(path) if path else None


# -------------------- LIVE CAMERA / VIDEO WRITER --------------------

def choose_camera():
    while True:
        choice = input("Camera: 0 = Default, 1 = External (Enter to cancel): ").strip()
        if not choice:
            return None
        if choice in ("0", "1"):
            return int(choice)
        print("Enter 0 for the default camera or 1 for the external camera.")


def open_camera(camera_index):
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f'Cannot open camera {camera_index}. Check that it is connected and not in use.'
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera


def make_video_writer(user_dir, username, alphabet, frame, camera):
    h, w = frame.shape[:2]
    fps = float(camera.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or not 1 <= fps <= 120:
        fps = VIDEO_FPS_FALLBACK
    for suffix, codec in (('.mp4', 'mp4v'), ('.avi', 'XVID'), ('.avi', 'MJPG')):
        path = unique_video_path(user_dir, username, alphabet, suffix)
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h)
        )
        if writer.isOpened():
            return writer, path
        writer.release()
        if path.exists():
            path.unlink()  # cleanup only a failed, newly-created output
    raise RuntimeError('Could not initialize MP4/AVI video recording (no supported codec).')


# -------------------- FRAME PROCESSING --------------------

def process_frame(frame, hands, trackers, alphabet, locked_side):
    """Extract landmarks, unchanged 3D finger states, and signed X/Y offsets."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    detected = {}
    states = {}

    if results.multi_hand_landmarks and results.multi_hand_world_landmarks and results.multi_handedness:
        for hand, world, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_hand_world_landmarks,
            results.multi_handedness
        ):
            side = handedness.classification[0].label
            if side not in ('Left', 'Right'):
                continue
            detected[side] = (hand, world)
            states[side] = trackers[side].update(world)

    for side in trackers:
        if side not in detected:
            trackers[side].reset()

    is_one_hand = alphabet in ONE_HAND_ALPHABETS
    valid_count = (len(detected) == 1) if is_one_hand else ('Left' in detected and 'Right' in detected)
    if not valid_count:
        return results, detected, states, None, 'EXACTLY ONE HAND REQUIRED' if is_one_hand else 'BOTH HANDS REQUIRED'
    if is_one_hand and locked_side and locked_side not in detected:
        return results, detected, states, None, f'{locked_side.upper()} HAND REQUIRED'
    if any(states[side][0] is None for side in detected):
        return results, detected, states, None, 'HAND FEATURES NOT READY'

    data_row = create_empty_row(alphabet)
    for side, (hand, _world) in detected.items():
        finger_status, position = states[side]
        add_hand_to_row(data_row, side, hand, finger_status, position)
    add_wrist_distance(data_row, detected)
    add_cross_hand_finger_distances(data_row, detected)
    return results, detected, states, data_row, None


def draw_live_status(frame, alphabet, count, detected, message, countdown, *,
                     sample_target=DEFAULT_SAMPLE_TARGET):
    y = 42
    draw_text(frame, f'Collect Data: {alphabet}', y)
    y += 34
    if countdown > 0:
        draw_text(frame, f'Starting in {countdown:.1f}s...', y, color=(0, 0, 200))
    else:
        draw_text(frame, f'Collected: {count}/{sample_target}', y, color=(120, 60, 0))
    y += 34
    if message:
        draw_text(frame, message, y, color=(0, 0, 200), thickness=2)
        y += 34
    for side, (hand, _world) in detected.items():
        orientation = get_hand_orientation(hand, side)
        draw_text(frame, f'{side}: {orientation}', y)
        y += 30
        mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        draw_landmark_numbers(frame, hand)
    draw_text(frame, 'Q/Esc: stop', frame.shape[0] - 16)


def collect_from_video(
    capture, alphabet, csv_file, snapshot_dir, existing_rows, *, live,
    writer=None, replay_path=None, initial_frame=None, sample_target=DEFAULT_SAMPLE_TARGET,
):
    """Extract samples in selfie orientation, including on imported-video replay."""
    current_count = len(existing_rows)
    # Only the most recent saved samples are kept; older ones drop out automatically.
    seen_vectors = deque(
        (vec for row in existing_rows
         if (vec := landmark_vector_from_row(row, alphabet)) is not None),
        maxlen=DUPLICATE_HISTORY_SIZE,
    )
    locked_side = saved_hand_label(existing_rows) if alphabet in ONE_HAND_ALPHABETS else None
    trackers = {'Left': FingerTracker(), 'Right': FingerTracker()}
    wrist_anchor = None  # compare against last accepted sample, not every successive frame
    last_accepted_wrists = None
    if not live and existing_rows:
        last_row = existing_rows[-1]
        sides = (locked_side,) if locked_side else ('Left', 'Right')
        last_accepted_wrists = {}
        for side in sides:
            wrist_index = HAND_LAYOUT[side]['coords']
            last_accepted_wrists[side] = tuple(last_row[wrist_index:wrist_index + 2])
    start_time = time.monotonic()
    window = f'GestureFlow - {alphabet} (Q to stop)'
    total_frames = 0
    status = 'Video ended'
    written = 0
    frames_this_pass = 0
    written_at_pass_start = 0
    pass_number = 1
    accepted_source_frames = set()
    replay_capture = None
    if live:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1280, 720)

    try:
        with mp_hands.Hands(
            static_image_mode=False, max_num_hands=2, model_complexity=1,
            min_detection_confidence=0.7, min_tracking_confidence=0.7
        ) as hands:
            while current_count < sample_target:
                if initial_frame is None:
                    ok, raw_frame = capture.read()
                else:
                    ok, raw_frame = True, initial_frame
                    initial_frame = None
                if not ok:
                    if live:
                        status = 'Camera stopped / read failed'
                        break
                    if replay_path is None or not frames_this_pass:
                        status = 'End of imported video' if pass_number == 1 else 'Replay could not decode video'
                        break
                    if pass_number > 1 and written == written_at_pass_start:
                        status = 'A full replay found no more unique samples that meet the movement rules'
                        break
                    print(f'  {alphabet}: replaying imported video ({current_count}/{sample_target})', flush=True)
                    capture.release()
                    replay_capture = cv2.VideoCapture(str(replay_path))
                    if not replay_capture.isOpened():
                        raise OSError(f'Cannot replay archived video: {replay_path}')
                    capture = replay_capture
                    # Keep the last wrist anchor and recent duplicate history, but
                    # reset tracking for the jump from the end to the start.
                    wrist_anchor = last_accepted_wrists
                    for tracker in trackers.values():
                        tracker.reset()
                    hands.reset()
                    frames_this_pass = 0
                    written_at_pass_start = written
                    pass_number += 1
                    continue
                frames_this_pass += 1
                total_frames += 1
                frame = cv2.flip(raw_frame, 1) if live else raw_frame

                # Record the *entire* live webcam session from the first frame,
                # including the 3-second countdown, rejected frames and pauses.
                # Save clean, mirrored frames without status overlays for reuse.
                if live and writer is not None:
                    writer.write(frame)

                # Old video has no countdown, and never opens a camera/display.
                countdown = max(0.0, START_DELAY_SECONDS - (time.monotonic() - start_time)) if live else 0.0
                results, detected, states, data_row, message = process_frame(
                    frame, hands, trackers, alphabet, locked_side
                )
                accepted = False

                if countdown > 0:
                    wrist_anchor = None
                elif data_row is None:
                    if pass_number == 1:
                        wrist_anchor = None  # Require a fresh baseline on re-entry.
                else:
                    wrists = current_wrists(detected)
                    if wrist_anchor is None:
                        wrist_anchor = wrists
                        message = 'MOVE HAND(S) IN X AND Y TO START'
                    elif not significant_wrist_movement(detected, wrist_anchor, alphabet):
                        message = 'MOVE BOTH X AND Y (EACH HAND)'
                    else:
                        candidate = data_row
                        fingerprint = landmark_vector_from_row(candidate, alphabet)
                        if (frames_this_pass in accepted_source_frames
                                or is_near_duplicate(fingerprint, seen_vectors)):
                            message = 'NEAR-DUPLICATE SAMPLE SKIPPED'
                        else:
                            next_count = current_count + 1
                            snapshot_file = snapshot_dir / f'{alphabet}_{next_count:04d}.png'
                            if snapshot_file.exists():
                                raise FileExistsError(
                                    f'Snapshot already exists but no corresponding CSV sample: {snapshot_file}. '
                                    'Resolve the mismatch before continuing.'
                                )
                            # One stored row means exactly one stored snapshot.
                            all_hands = [detected[side][0] for side in ('Left', 'Right') if side in detected]
                            if not save_snapshot(frame.copy(), all_hands, str(snapshot_file)):
                                raise IOError(f'Unable to write snapshot {snapshot_file}')
                            try:
                                append_csv_row(csv_file, candidate)
                            except Exception:
                                snapshot_file.unlink(missing_ok=True)
                                raise
                            current_count = next_count
                            written += 1
                            seen_vectors.append(fingerprint)
                            if not live:
                                accepted_source_frames.add(frames_this_pass)
                            wrist_anchor = wrists
                            last_accepted_wrists = wrists
                            if alphabet in ONE_HAND_ALPHABETS and locked_side is None:
                                locked_side = next(iter(detected))
                            accepted = True
                            message = f'SAMPLE SAVED ({current_count}/{sample_target})'
                            print(f'  {alphabet}: accepted {current_count}/{sample_target}', flush=True)

                if live:
                    display = frame.copy()
                    draw_live_status(
                        display, alphabet, current_count, detected, message, countdown,
                        sample_target=sample_target,
                    )
                    cv2.imshow(window, display)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), 27):
                        status = 'Stopped by Q / Esc'
                        break
                if accepted and current_count >= sample_target:
                    status = f'Reached {sample_target} total saved samples'
                    break
            else:
                status = f'Reached {sample_target} total saved samples'
    finally:
        # The caller owns the initial capture and writer; this function owns replays.
        if replay_capture is not None:
            replay_capture.release()
        if live:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass

    return written, current_count, total_frames, status


# -------------------- MAIN PROGRAM --------------------

def print_csv_abbreviations():
    """Print column abbreviations ONCE at startup, before asking username."""
    print("\nCSV FEATURE ABBREVIATIONS")
    print("  Lx0/Ly0 ... Lx20/Ly20 : Left-hand landmark 0-20 X/Y")
    print("  Rx0/Ry0 ... Rx20/Ry20 : Right-hand landmark 0-20 X/Y")
    print("  TILx, TILy : Thumb-to-Index Left, X/Y (index tip 8 minus thumb tip 4)")
    print("  TIRx, TIRy : Thumb-to-Index Right, X/Y (index tip 8 minus thumb tip 4)")
    print("  LD45x, LD45y : Left landmark 4-to-5, X/Y")
    print("  RD45x, RD45y : Right landmark 4-to-5, X/Y")
    print("  LD46x, LD46y : Left landmark 4-to-6, X/Y")
    print("  RD46x, RD46y : Right landmark 4-to-6, X/Y")
    print("  LT/LI/LM/LR/LL : Left Thumb/Index/Middle/Ring/Little open(1)/closed(0)")
    print("  RT/RI/RM/RR/RL : Right Thumb/Index/Middle/Ring/Little open(1)/closed(0)")
    print("  Left_Orientation, Right_Orientation : Palm facing F/B/S (Front/Back/Side)")
    print("  Left_Hand_Position, Right_Hand_Position : 0=closed, 1=open, 2=mixed")
    print("  Wx, Wy : Wrist-to-wrist X/Y (right wrist 0 minus left wrist 0)")
    print("  DBTTx, DBTTy : Distance Between Thumb Tips, X/Y (landmark 4)")
    print("  DBIIx, DBIIy : Distance Between Index Tips, X/Y (landmark 8)")
    print("  DBMMx, DBMMy : Distance Between Middle Tips, X/Y (landmark 12)")
    print("  DBRRx, DBRRy : Distance Between Ring Tips, X/Y (landmark 16)")
    print("  DBLLx, DBLLy : Distance Between Little Tips, X/Y (landmark 20)")
    print("  All DB X/Y values use right-hand minus left-hand coordinates.")
    print("  Missing-hand cross features are set to 0.\n")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    print('=' * 68)
    print('GESTUREFLOW - DATA COLLECTION')
    print('One-hand alphabets: C, O, I, L, U, V')
    print('All other alphabets require both hands at the same time.')
    print('Both wrist X and Y movement must reach 0.025 since the last accepted pose.')
    print('=' * 68)
    print_csv_abbreviations()

    # ASK USERNAME ONLY ONCE per process. Reuse folders on future launches.
    username = ''
    while not username:
        try:
            username = normalize_username(input('Enter user name: '))
        except ValueError as exc:
            print(exc)

    while True:
        raw_target = input(
            f'How many samples do you want per alphabet? [{DEFAULT_SAMPLE_TARGET}]: '
        ).strip()
        try:
            sample_target = int(raw_target) if raw_target else DEFAULT_SAMPLE_TARGET
            if sample_target > 0:
                break
        except ValueError:
            pass
        print('Enter a positive whole number.')

    user_dir = BASE_FOLDER / username
    print(f'\nUser folder: {user_dir}')
    print('The username will NOT be requested again in this running session.')
    print(f'Sample target: {sample_target} total per letter, including existing samples.')

    while True:
        alphabet = input('\nEnter alphabet A-Z (or exit): ').strip().upper()
        if alphabet == 'EXIT':
            print('GestureFlow collection program closed.')
            break
        if len(alphabet) != 1 or alphabet not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
            print('Enter exactly one English alphabet A-Z, or exit.')
            continue

        user_dir, dataset_dir, snapshot_dir, csv_file = get_paths(username, alphabet)
        try:
            existing_rows = load_existing_data(csv_file)
            if alphabet in ONE_HAND_ALPHABETS:
                saved_hand_label(existing_rows)  # validation before opening camera
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            print(f'Cannot collect for {alphabet}: {exc}')
            continue

        print(f'\nAlphabet {alphabet}: {len(existing_rows)}/{sample_target} saved samples.')
        if len(existing_rows) >= sample_target:
            print(f'The {sample_target}-sample target is already reached. Choose a different alphabet.')
            continue

        mode = choose_mode(alphabet)
        if mode is None:
            print('Selection cancelled. Choose an alphabet again.')
            continue

        if mode == 'live':
            camera_index = choose_camera()
            if camera_index is None:
                print('Camera selection cancelled. Choose an alphabet again.')
                continue

        ensure_folders(user_dir, dataset_dir, snapshot_dir)
        if mode == 'live':
            camera = None
            writer = None
            video_path = None
            try:
                camera = open_camera(camera_index)
                # Open first camera frame to size the recording, and process it too.
                ok, first_frame = camera.read()
                if not ok:
                    raise RuntimeError('Camera opened but could not read a frame.')
                writer, video_path = make_video_writer(
                    user_dir, username, alphabet, first_frame, camera
                )
                print(f'\nLive video recording: {video_path}')
                print('Camera records continuously. Q/Esc ends the recording.')
                added, total, frames, reason = collect_from_video(
                    camera, alphabet, csv_file, snapshot_dir, existing_rows,
                    live=True, writer=writer, initial_frame=first_frame, sample_target=sample_target,
                )
                print(f'Finished: {reason}; new samples: {added}; total: {total}; processed frames: {frames}.')
            except (OSError, ValueError, RuntimeError, IOError) as exc:
                print(f'Live collection error: {exc}')
            finally:
                if writer is not None:
                    writer.release()
                if camera is not None:
                    camera.release()
                cv2.destroyAllWindows()

        elif mode == 'old':
            chosen_video = choose_old_video()
            if chosen_video is None:
                print('No old video selected.')
                continue
            original_capture = None
            capture = None
            try:
                # Verify decode before copying into user directory.
                original_capture = cv2.VideoCapture(str(chosen_video))
                if not original_capture.isOpened():
                    raise ValueError(f'Unable to open video: {chosen_video}')
                ok, frame = original_capture.read()
                if not ok:
                    raise ValueError('Selected video contains no readable frames.')
                original_capture.release()
                original_capture = None
                saved_video = archive_old_video(chosen_video, user_dir, username, alphabet)
                capture = cv2.VideoCapture(str(saved_video))
                if not capture.isOpened():
                    raise ValueError(f'Cannot read archived video: {saved_video}')
                print(f'\nImported video: {saved_video}')
                print('Extracting directly from video. No camera window will open.')
                added, total, frames, reason = collect_from_video(
                    capture, alphabet, csv_file, snapshot_dir, existing_rows,
                    live=False, replay_path=saved_video, sample_target=sample_target,
                )
                print(f'Finished: {reason}; new samples: {added}; total: {total}; processed frames: {frames}.')
            except (OSError, ValueError, RuntimeError, IOError) as exc:
                print(f'Old-video collection error: {exc}')
            finally:
                if original_capture is not None:
                    original_capture.release()
                if capture is not None:
                    capture.release()

        print(f'CSV:       {csv_file}')
        print(f'Snapshots: {snapshot_dir}')
        print(f'Choose another letter, repeat this letter if under {sample_target}, or type exit.')


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\nGestureFlow closed.')
