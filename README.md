# 🎯 Face Detection & Recognition System

A production-grade, real-time face detection and recognition system using OpenCV and `face_recognition` (dlib). Detects faces from a webcam, matches them against a dataset of known people, logs attendance to a CSV, and saves snapshots of unknown faces.

---

## 📁 Project Structure

```
AI Face Detection/
│
├── face_recognition_system.py   ← Headless CLI app (run this in terminal)
├── gui_app.py                   ← Tkinter GUI Dashboard (recommended)
├── add_face.py                  ← Utility: add new people to the dataset
├── view_attendance.py           ← Utility: view/filter attendance log
├── requirements.txt             ← Python dependencies
│
├── dataset/                     ← Known faces (auto-created)
│   ├── Alice/
│   │   ├── photo1.jpg
│   │   └── photo2.jpg
│   └── Bob/
│       └── photo1.jpg
│
├── attendance.csv               ← Auto-generated attendance log
├── unknown_faces/               ← Auto-saved snapshots of unknown people
└── logs/                        ← Daily rotating log files
```

---

## 🖥️ GUI Dashboard (`gui_app.py`)

The full Tkinter dashboard is the recommended way to run the system.

```bash
python gui_app.py
```

### GUI Features

| Panel | Contents |
|-------|----------|
| **Header** | Title + live clock |
| **Left — Webcam Feed** | Live video with face boxes and HUD, scales to window size |
| **Stat Cards** | FPS · Faces Detected · Recognised · Unknown — update in real time |
| **Toolbar** | Start Camera · Stop · Add Face · Reload Dataset · Screenshot |
| **Right — Attendance** | Searchable table, auto-refreshes every 3 s, Export CSV button |
| **Activity Log** | Timestamped event log inside the window |
| **Status Bar** | Current status + known-people count |

> Requires `Pillow` (`pip install Pillow`) in addition to the other deps.

---


## ⚙️ Setup Instructions

### Step 1 — Install Python 3.10+ (64-bit)
Download from https://www.python.org/downloads/  
Make sure to check **"Add Python to PATH"** during installation.

---

### Step 2 — Install CMake (required for dlib on Windows)

```bash
pip install cmake
```

Or download the installer from https://cmake.org/download/ and add it to PATH.

---

### Step 3 — Install Visual C++ Build Tools (Windows only)

Download and install **"Build Tools for Visual Studio"** from:  
https://visualstudio.microsoft.com/visual-cpp-build-tools/

Select: **"Desktop development with C++"** workload.

> **Tip (easier alternative):** Install a pre-built dlib wheel instead of compiling:
> ```
> pip install dlib-19.24.99-cp310-cp310-win_amd64.whl
> ```
> Download the matching wheel from https://github.com/z-mahmud22/Dlib_Windows_Python3.x

---

### Step 4 — Install Python dependencies

```bash
cd "e:\AI Face Detection"
pip install -r requirements.txt
```

---

### Step 5 — Prepare the dataset

Create a folder per person under `dataset/`:

```
dataset/
  YourName/
    photo1.jpg
    photo2.jpg
```

**Rules for best accuracy:**
- Use clear, front-facing photos
- Good lighting, no heavy shadows
- One face per image
- 3–10 photos per person recommended

---

### Step 6 — Run the system

```bash
python face_recognition_system.py
```

---

## 🖥️ Live Controls (keyboard)

| Key       | Action                                    |
|-----------|-------------------------------------------|
| `Q` / `ESC` | Quit the application                    |
| `N`       | Add a new face (webcam capture + save)    |
| `S`       | Save a screenshot of the current frame    |

---

## ➕ Adding New People

### Method A — Using a photo file

```bash
python add_face.py --name "John Doe" --image "C:\Photos\john.jpg"
```

### Method B — Capture from webcam

```bash
python add_face.py --name "John Doe" --webcam --shots 5
```

Press **SPACE** to capture each shot, **ESC** to stop early.

### Method C — While the main system is running

Press **N** while the recognition window is open, then type the name in the terminal.

---

## 📋 Viewing Attendance

```bash
# All records
python view_attendance.py

# Filter by date
python view_attendance.py --date 2025-01-15

# Filter by name
python view_attendance.py --name "Alice"
```

The raw CSV is at `attendance.csv`:

```
Name,Date,Time
Alice,2025-01-15,09:03:22
Bob,2025-01-15,09:05:11
```

---

## 🔧 Configuration (inside face_recognition_system.py)

| Constant               | Default | Description                                      |
|------------------------|---------|--------------------------------------------------|
| `FRAME_SCALE`          | `0.5`   | Resize factor for speed (lower = faster/less accurate) |
| `PROCESS_EVERY_N`      | `2`     | Skip frames between recognition passes           |
| `MATCH_TOLERANCE`      | `0.50`  | Face match strictness (lower = stricter)         |
| `ATTENDANCE_COOLDOWN`  | `60`    | Seconds before re-logging same person            |
| `UNKNOWN_SAVE_COOLDOWN`| `10`    | Seconds between saving unknown face snapshots    |

---

## 🧪 Testing

### Test with webcam

1. Add your own photo to `dataset/YourName/photo.jpg`
2. Run `python face_recognition_system.py`
3. Look at the camera — your name should appear above the bounding box

### Test with no dataset

Run without any images in `dataset/` — all faces will show **"Unknown"** and be saved to `unknown_faces/`.

---

## 🐛 Common Issues & Fixes

| Problem | Fix |
|---------|-----|
| `dlib` install fails | Install pre-built wheel (see Step 3) |
| Webcam not opening | Try `cv2.VideoCapture(1)` or `(2)` in the script |
| All faces show Unknown | Lower `MATCH_TOLERANCE` to `0.45`, use more/better photos |
| Slow FPS | Increase `PROCESS_EVERY_N` to `4`, or lower `FRAME_SCALE` to `0.25` |
| `face_recognition` not found | Run `pip install face_recognition` |

---

## 📚 Libraries Used

| Library | Purpose |
|---------|---------|
| `opencv-python` | Webcam capture, image drawing, display |
| `face_recognition` | Face detection & 128-d encoding/matching |
| `numpy` | Numerical ops on encoding vectors |
| `dlib` | Underlying ML model used by face_recognition |

---

## 📄 License

MIT — free to use and modify for educational and commercial purposes.
