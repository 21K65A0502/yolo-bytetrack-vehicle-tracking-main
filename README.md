# Robust Deep Learning Traffic Detection
## Under Challenging Atmospheric Conditions

> **Algorithm:** SSD MobileNet V3 via OpenCV DNN — **No YOLO**
> **Input:** Live webcam feed
> **Conditions handled:** Fog · Rain · Dew · Clear

---

## 📁 Project Structure

```
traffic_detection/
├── traffic_detection.py   ← Main application (run this)
├── download_model.py      ← One-time model downloader
├── requirements.txt       ← Python dependencies
├── README.md              ← This file
├── ssd_mobilenet_v3.pbtxt ← (created by download_model.py)
├── frozen_inference_graph.pb ← (created by download_model.py)
└── screenshots/           ← Saved snapshots (auto-created)
```

---

## ⚙️ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional but recommended) Download the DNN model
#    Enables full SSD MobileNet V3 deep-learning detection
python download_model.py

# 3. Run the detector
python traffic_detection.py
```

Without the model files the system automatically falls back to
**MOG2 Background Subtraction + Contour Classification**, which works
well for stationary cameras (CCTV-style setups).

---

## 🎮 Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `S` | Save screenshot to `screenshots/` |
| `F` | Toggle **FOG** simulation |
| `R` | Toggle **RAIN** simulation |
| `D` | Toggle **DEW** simulation |
| `C` | Clear simulation (restore real feed) |

---

## 🧠 Architecture Overview

```
Webcam Frame
     │
     ▼
┌──────────────────────────────┐
│  Condition Simulator (opt.)  │  ← F / R / D keys
│  Adds synthetic fog/rain/dew │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│  Atmospheric Analyser        │
│  Classifies: CLEAR/FOG/      │
│  RAIN/DEW using brightness,  │
│  contrast, sharpness, streak │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│  Atmospheric Enhancer        │
│  FOG  → Dark Channel Prior   │
│         Dehazing             │
│  RAIN → Bilateral Filter +   │
│         CLAHE                │
│  DEW  → CLAHE + Unsharp Mask │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│  Vehicle Detector            │
│  Primary : SSD MobileNet V3  │  ← OpenCV DNN, NOT YOLO
│            (COCO classes:    │
│            Car, Bus, Truck,  │
│            Motorcycle, Bike) │
│  Fallback: MOG2 BG Sub +     │
│            Contour Analysis  │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│  HUD Renderer                │
│  Split-panel: Original vs    │
│  Enhanced + Bounding Boxes   │
│  Info bar: FPS, counts,      │
│  metrics, method name        │
└──────────────────────────────┘
```

---

## 🌫️ Atmospheric Enhancement Details

### FOG — Dark Channel Prior
1. Compute the dark channel of the hazy image (min over colour channels and local patch)
2. Estimate atmospheric light from the brightest pixels in the dark channel
3. Estimate transmission map using ω = 0.92
4. Refine transmission with a guided / box filter
5. Recover scene radiance via the haze model

### RAIN — Streak Removal
1. Bilateral filter to suppress high-frequency streaks while preserving edges
2. CLAHE on the L channel (LAB colour space) to restore contrast lost in downpour

### DEW — Contrast Enhancement
1. CLAHE on the L channel with elevated clip limit (3.5)
2. Unsharp mask (α = 1.5, β = −0.5) to restore lost sharpness from moisture

---

## 📊 Detection Methods

| Method | When active | Notes |
|--------|------------|-------|
| SSD MobileNet V3 | Model files present | Full DL, COCO classes |
| MOG2 + Contours | No model files | Motion-based, no download needed |

---

## 🖥️ Command Line Options

```
python traffic_detection.py [--camera N] [--conf 0.42]

  --camera N     Camera device index (default: 0)
  --conf   F     Confidence threshold 0–1 (default: 0.42)
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `opencv-python >= 4.8` | Capture, DNN, enhancement, display |
| `numpy >= 1.24` | Array math for image processing |

---

## 🔬 Research Context

This system implements a **non-YOLO deep learning pipeline** for real-time
traffic monitoring that remains robust under three challenging atmospheric
degradation modes commonly encountered in real-world deployments:

- **Fog / Haze** — reduces visibility, scatters light, lowers apparent contrast
- **Rain** — introduces diagonal/vertical streaks and surface reflections
- **Dew / Moisture** — blurs optics, reduces contrast without obvious visual patterns

The dual-path detector (DNN primary + BG-subtraction fallback) ensures the
system is immediately usable in any environment, even without internet access
for model download.
