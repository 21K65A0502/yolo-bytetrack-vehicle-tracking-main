"""
================================================================================
  ROBUST DEEP LEARNING TRAFFIC DETECTION UNDER CHALLENGING ATMOSPHERIC CONDITIONS
  Algorithm : MobileNet-SSD (Caffe) via OpenCV DNN  — NO YOLO
  Features  : Webcam capture | FOG | RAIN | DEW enhancement + simulation
  v4        : Accurate vehicle-only detection, strict false-positive filtering
================================================================================
"""

import cv2
import numpy as np
import os, sys, time, math, argparse
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CFG = {
    "conf_threshold" : 0.50,      # raised — reduces false positives
    "input_size"     : (300, 300),
    "camera_index"   : 0,
    "capture_width"  : 1280,
    "capture_height" : 720,
    "proto_file"     : "MobileNetSSD_deploy.prototxt",
    "model_file"     : "MobileNetSSD_deploy.caffemodel",
    "output_dir"     : "screenshots",
}

# MobileNet-SSD VOC class list (index 0 = background)
VOC_CLASSES = [
    "background","aeroplane","bicycle","bird","boat",
    "bottle","bus","car","cat","chair",
    "cow","diningtable","dog","horse","motorbike",
    "person","pottedplant","sheep","sofa","train","tvmonitor"
]

# Only these VOC IDs are considered vehicles
VEHICLE_IDS = {2: "Bicycle", 6: "Bus", 7: "Car", 14: "Motorbike", 19: "Train"}

CLASS_COLORS = {
    "Bicycle"  : (255,   0, 198),
    "Bus"      : (255, 165,   0),
    "Car"      : ( 57, 255,  20),
    "Motorbike": (  0, 220, 255),
    "Train"    : (255,  80,  80),
    "Vehicle"  : (255, 220,   0),
}


# ─────────────────────────────────────────────────────────────────────────────
#  ATMOSPHERIC CONDITION ANALYSER
# ─────────────────────────────────────────────────────────────────────────────
class AtmosphericAnalyser:
    def analyse(self, frame):
        gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        contrast   = float(np.std(gray))
        lap_var    = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sobel_y    = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        streak_nrg = float(np.mean(np.abs(sobel_y)))
        condition  = self._classify(brightness, contrast, lap_var, streak_nrg)
        metrics    = dict(brightness=brightness, contrast=contrast,
                          sharpness=lap_var, streak=streak_nrg)
        return condition, metrics

    @staticmethod
    def _classify(b, c, s, st):
        if s < 180 and b > 145 and c < 55:  return "FOG"
        if st > 12  and s < 350 and b < 155: return "RAIN"
        if c < 38   and s < 280 and b < 140: return "DEW"
        return "CLEAR"


# ─────────────────────────────────────────────────────────────────────────────
#  CONDITION SIMULATOR
# ─────────────────────────────────────────────────────────────────────────────
class ConditionSimulator:
    @staticmethod
    def fog(frame, intensity=0.55):
        veil = np.full_like(frame, 210, dtype=np.float32)
        out  = cv2.addWeighted(frame.astype(np.float32), 1 - intensity,
                               veil, intensity, 0).astype(np.uint8)
        return cv2.GaussianBlur(out, (21, 21), 0)

    @staticmethod
    def rain(frame, drops=900):
        layer = np.zeros_like(frame)
        h, w  = frame.shape[:2]
        rng   = np.random.default_rng(42)
        xs, ys = rng.integers(0, w, drops), rng.integers(0, h, drops)
        lens,  angs = rng.integers(12, 28, drops), rng.integers(-12, 12, drops)
        for x, y, ln, ang in zip(xs, ys, lens, angs):
            cv2.line(layer, (int(x), int(y)),
                     (int(x + ln * math.sin(math.radians(ang))), int(y + ln)),
                     (190, 200, 225), 1)
        return cv2.addWeighted(frame, 0.82, layer, 0.95, 0)

    @staticmethod
    def dew(frame):
        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        mist    = np.full_like(frame, 155, dtype=np.float32)
        out     = cv2.addWeighted(blurred.astype(np.float32), 0.78,
                                  mist, 0.22, -15).astype(np.uint8)
        return np.clip(out, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
#  ATMOSPHERIC ENHANCER
# ─────────────────────────────────────────────────────────────────────────────
class AtmosphericEnhancer:
    def enhance(self, frame, condition):
        if   condition == "FOG" : return self._dehaze(frame)
        elif condition == "RAIN": return self._derain(frame)
        elif condition == "DEW" : return self._enhance_dew(frame)
        return frame

    def _dehaze(self, frame):
        img  = frame.astype(np.float64) / 255.0
        dark = self._dark_channel(img, 15)
        atm  = self._atmospheric_light(img, dark)
        t    = self._estimate_transmission(img, atm, 15)
        t    = self._guided_filter_approx(frame, t)
        out  = (img - atm) / np.maximum(t[:,:,np.newaxis], 0.10) + atm
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    def _dark_channel(self, img, p):
        minc = np.min(img, axis=2)
        ker  = cv2.getStructuringElement(cv2.MORPH_RECT, (p, p))
        return cv2.erode(minc.astype(np.float32), ker).astype(np.float64)

    def _atmospheric_light(self, img, dark):
        n   = max(int(dark.size * 0.001), 1)
        idx = np.argpartition(dark.ravel(), -n)[-n:]
        return np.max(img.reshape(-1, 3)[idx], axis=0)

    def _estimate_transmission(self, img, atm, p):
        return 1.0 - 0.92 * self._dark_channel(img / (atm + 1e-7), p)

    def _guided_filter_approx(self, guide_bgr, t, r=40, eps=0.01):
        g   = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        t32 = t.astype(np.float32)
        mI  = cv2.boxFilter(g,    cv2.CV_32F, (r,r))
        mp  = cv2.boxFilter(t32,  cv2.CV_32F, (r,r))
        mIp = cv2.boxFilter(g*t32, cv2.CV_32F, (r,r))
        vI  = cv2.boxFilter(g*g,  cv2.CV_32F, (r,r)) - mI*mI
        a   = (mIp - mI*mp) / (vI + eps)
        b   = mp - a*mI
        return (cv2.boxFilter(a,cv2.CV_32F,(r,r))*g +
                cv2.boxFilter(b,cv2.CV_32F,(r,r))).astype(np.float64)

    def _derain(self, frame):
        smooth = cv2.bilateralFilter(frame, 9, 85, 85)
        l,a,b  = cv2.split(cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB))
        clahe  = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
        return cv2.cvtColor(cv2.merge([clahe.apply(l),a,b]), cv2.COLOR_LAB2BGR)

    def _enhance_dew(self, frame):
        l,a,b  = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
        clahe  = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8,8))
        sharp  = cv2.cvtColor(cv2.merge([clahe.apply(l),a,b]), cv2.COLOR_LAB2BGR)
        return cv2.addWeighted(sharp, 1.5, cv2.GaussianBlur(sharp,(0,0),3), -0.5, 0)


# ─────────────────────────────────────────────────────────────────────────────
#  VEHICLE DETECTOR
#  Primary  : MobileNet-SSD (Caffe) via cv2.dnn.readNetFromCaffe  — NO YOLO
#  Fallback : MOG2 + strict contour filters (only when DNN not available)
# ─────────────────────────────────────────────────────────────────────────────
class VehicleDetector:

    # Minimum box size as fraction of frame area — below this = ignore
    MIN_BOX_FRAC = 0.012     # vehicle must cover ≥ 1.2 % of frame
    MAX_BOX_FRAC = 0.80      # sanity cap

    # Aspect ratio range for valid vehicles (width/height)
    AR_MIN = 0.55
    AR_MAX = 4.50

    def __init__(self, proto, model):
        self.net       = None
        self.use_dnn   = False
        self._bg_sub   = cv2.createBackgroundSubtractorMOG2(
                             history=500, varThreshold=60, detectShadows=True)
        self._warmup   = 0          # MOG2 needs ~30 frames to stabilise
        self._load_dnn(proto, model)

    # ─── DNN loading ──────────────────────────────────────────────────────────
    def _load_dnn(self, proto, model):
        missing = [f for f in (proto, model) if not os.path.isfile(f)]
        if missing:
            print(f"[INFO] Model file(s) not found: {missing}")
            print("[INFO] Run  python download_model.py  to enable DNN mode.")
            print("[INFO] Using MOG2 Background Subtraction as fallback.")
            return

        try:
            net = cv2.dnn.readNetFromCaffe(proto, model)
            # Sanity forward-pass
            blob = cv2.dnn.blobFromImage(
                np.zeros((300, 300, 3), np.uint8),
                scalefactor=0.007843, size=(300, 300), mean=127.5)
            net.setInput(blob)
            out = net.forward()
            assert out.shape[2] > 0, "Empty output"
            self.net     = net
            self.use_dnn = True
            print("[DNN ] MobileNet-SSD (Caffe) loaded — deep-learning mode ACTIVE")
        except Exception as exc:
            print(f"[WARN] DNN failed to load: {exc}")
            print("[INFO] Falling back to MOG2 Background Subtraction.")

    @property
    def method_name(self):
        return "MobileNet-SSD Caffe (DNN)" if self.use_dnn \
               else "MOG2 BG-Subtraction  [run download_model.py for DNN]"

    # ─── Public ───────────────────────────────────────────────────────────────
    def detect(self, frame):
        if self.use_dnn:
            return self._detect_dnn(frame)
        return self._detect_bg(frame)

    # ─── DNN path ─────────────────────────────────────────────────────────────
    def _detect_dnn(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, CFG["input_size"]),
            scalefactor=0.007843, size=CFG["input_size"], mean=127.5)
        self.net.setInput(blob)
        raw = self.net.forward()          # (1, 1, N, 7)

        results = []
        min_area = h * w * self.MIN_BOX_FRAC
        max_area = h * w * self.MAX_BOX_FRAC

        for i in range(raw.shape[2]):
            conf   = float(raw[0, 0, i, 2])
            cls_id = int(raw[0, 0, i, 1])
            if conf < CFG["conf_threshold"]:
                continue
            if cls_id not in VEHICLE_IDS:
                continue

            x1 = max(0, int(raw[0, 0, i, 3] * w))
            y1 = max(0, int(raw[0, 0, i, 4] * h))
            x2 = min(w, int(raw[0, 0, i, 5] * w))
            y2 = min(h, int(raw[0, 0, i, 6] * h))

            bw, bh = x2 - x1, y2 - y1
            area   = bw * bh
            if area < min_area or area > max_area:
                continue
            if bw < 30 or bh < 30:
                continue
            ar = bw / (bh + 1e-5)
            if not (self.AR_MIN <= ar <= self.AR_MAX):
                continue

            results.append({"box":(x1,y1,x2,y2),
                             "label":VEHICLE_IDS[cls_id], "conf":conf})
        return results

    # ─── MOG2 fallback — strict vehicle-only filters ─────────────────────────
    def _detect_bg(self, frame):
        mask = self._bg_sub.apply(frame)
        self._warmup += 1

        # Wait for background model to stabilise (first 45 frames)
        if self._warmup < 45:
            return []

        # Remove shadows (pixel value 127)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

        kern  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
        mask  = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kern)
        mask  = cv2.dilate(mask, kern, iterations=3)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        fh, fw   = frame.shape[:2]
        frame_area = fh * fw
        min_area = frame_area * 0.025   # must be ≥ 2.5 % of frame
        max_area = frame_area * 0.60
        results  = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            ar = bw / (bh + 1e-5)

            # Vehicles are wider-than-tall or squarish — NOT tall & narrow
            if not (0.80 <= ar <= 4.50):
                continue

            # Minimum physical box size (pixels) — avoids tiny noise blobs
            if bw < 80 or bh < 45:
                continue

            # Solidity — vehicles are compact/convex blobs
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area < 1:
                continue
            solidity = area / hull_area
            if solidity < 0.55:
                continue

            # Extent — filled bounding-box fraction
            extent = area / (bw * bh + 1e-5)
            if extent < 0.38:
                continue

            label = ("Bus"      if area > frame_area * 0.14 else
                     "Car"      if area > frame_area * 0.04 else
                     "Motorbike")
            conf  = min(0.50 + solidity * 0.35, 0.89)
            results.append({"box":(x, y, x+bw, y+bh),
                             "label":label, "conf":conf})

        # NMS-style suppression — remove heavily overlapping boxes
        return self._nms(results, iou_thresh=0.40)

    @staticmethod
    def _nms(detections, iou_thresh=0.40):
        if not detections:
            return []
        boxes = np.array([d["box"] for d in detections], dtype=np.float32)
        confs = np.array([d["conf"] for d in detections], dtype=np.float32)
        x1,y1,x2,y2 = boxes[:,0],boxes[:,1],boxes[:,2],boxes[:,3]
        areas = (x2-x1)*(y2-y1)
        order = confs.argsort()[::-1]
        keep  = []
        while order.size:
            i = order[0]; keep.append(i)
            if order.size == 1: break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2-xx1) * np.maximum(0, yy2-yy1)
            iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            order = order[1:][iou < iou_thresh]
        return [detections[k] for k in keep]


# ─────────────────────────────────────────────────────────────────────────────
#  STATS TRACKER
# ─────────────────────────────────────────────────────────────────────────────
class StatsTracker:
    def __init__(self):
        self._ts         = []
        self.total_vehs  = 0
        self.peak_vehs   = 0
        self.cond_counts = {"CLEAR":0,"FOG":0,"RAIN":0,"DEW":0}

    def update(self, n, cond):
        now = time.perf_counter()
        self._ts.append(now)
        self._ts = [t for t in self._ts if t >= now - 3.0]
        self.total_vehs += n
        self.peak_vehs   = max(self.peak_vehs, n)
        if cond in self.cond_counts:
            self.cond_counts[cond] += 1

    @property
    def fps(self):
        n = len(self._ts)
        if n < 2: return 0.0
        span = self._ts[-1] - self._ts[0]
        return (n-1)/span if span > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
#  HUD RENDERER
# ─────────────────────────────────────────────────────────────────────────────
class HUDRenderer:
    COND_COLOR = {
        "CLEAR":(57,255,20), "FOG":(210,210,210),
        "RAIN":(100,160,255), "DEW":(130,255,190),
    }

    def draw_detections(self, frame, detections):
        for det in detections:
            x1,y1,x2,y2 = det["box"]
            label = det["label"]
            conf  = det["conf"]
            color = CLASS_COLORS.get(label, CLASS_COLORS["Vehicle"])

            # Draw box with corner accents instead of plain rectangle
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            L = min(20, (x2-x1)//4, (y2-y1)//4)
            for px,py,sx,sy in [(x1,y1,1,1),(x2,y1,-1,1),
                                 (x1,y2,1,-1),(x2,y2,-1,-1)]:
                cv2.line(frame,(px,py),(px+sx*L,py),color,3)
                cv2.line(frame,(px,py),(px,py+sy*L),color,3)

            # Label pill
            txt = f"{label}  {conf*100:.0f}%"
            (tw,th),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
            pad = 5
            cv2.rectangle(frame,(x1,y1-th-pad*2),(x1+tw+pad*2,y1),color,-1)
            cv2.putText(frame, txt,(x1+pad,y1-pad),
                        cv2.FONT_HERSHEY_DUPLEX,0.55,(0,0,0),1,cv2.LINE_AA)

            # Confidence bar
            bw = x2-x1
            cv2.rectangle(frame,(x1,y2),(x2,y2+5),(50,50,50),-1)
            cv2.rectangle(frame,(x1,y2),(x1+int(bw*conf),y2+5),color,-1)

    def render_info_bar(self, cw, condition, metrics,
                         n_veh, stats, det_method, sim_label):
        bar = np.zeros((90, cw, 3), np.uint8)
        bar[:] = (18,18,22)
        cv2.line(bar,(0,0),(cw,0),(60,60,70),1)
        cc = self.COND_COLOR.get(condition,(255,255,255))

        cv2.putText(bar,f"CONDITION  {condition}",
                    (14,28),cv2.FONT_HERSHEY_DUPLEX,0.65,cc,1,cv2.LINE_AA)
        cv2.putText(bar,f"VEHICLES   {n_veh}  |  PEAK {stats.peak_vehs}",
                    (14,58),cv2.FONT_HERSHEY_DUPLEX,0.58,(57,255,20),1,cv2.LINE_AA)
        if sim_label:
            cv2.putText(bar,f"[SIMULATED: {sim_label}]",
                        (14,80),cv2.FONT_HERSHEY_DUPLEX,0.45,(255,200,50),1,cv2.LINE_AA)

        cx = cw//3
        for i,(k,v) in enumerate([
                ("Brightness",f"{metrics['brightness']:.1f}"),
                ("Contrast  ",f"{metrics['contrast']:.1f}"),
                ("Sharpness ",f"{metrics['sharpness']:.1f}")]):
            cv2.putText(bar,f"{k}: {v}",(cx,22+i*22),
                        cv2.FONT_HERSHEY_SIMPLEX,0.52,(180,180,200),1,cv2.LINE_AA)

        rx = (cw*2)//3+20
        cv2.putText(bar,f"FPS  {stats.fps:.1f}",
                    (rx,22),cv2.FONT_HERSHEY_DUPLEX,0.65,(255,210,0),1,cv2.LINE_AA)
        cv2.putText(bar,det_method,
                    (rx,44),cv2.FONT_HERSHEY_SIMPLEX,0.44,(130,180,255),1,cv2.LINE_AA)
        cv2.putText(bar,"Q:Quit  S:Save  F:Fog  R:Rain  D:Dew  C:Clear",
                    (rx,66),cv2.FONT_HERSHEY_SIMPLEX,0.42,(100,100,120),1,cv2.LINE_AA)
        return bar

    def panel_label(self, frame, text, color):
        ov = frame.copy()
        cv2.rectangle(ov,(0,0),(frame.shape[1],34),(0,0,0),-1)
        cv2.addWeighted(ov,0.65,frame,0.35,0,frame)
        cv2.putText(frame,text,(10,24),cv2.FONT_HERSHEY_DUPLEX,0.70,color,1,cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN SYSTEM
# ─────────────────────────────────────────────────────────────────────────────
class TrafficDetectionSystem:

    def __init__(self):
        self.analyser  = AtmosphericAnalyser()
        self.enhancer  = AtmosphericEnhancer()
        self.simulator = ConditionSimulator()
        self.detector  = VehicleDetector(CFG["proto_file"], CFG["model_file"])
        self.stats     = StatsTracker()
        self.hud       = HUDRenderer()
        self._sim_cond = None
        os.makedirs(CFG["output_dir"], exist_ok=True)
        self._print_banner()

    @staticmethod
    def _print_banner():
        print("\n" + "="*64)
        print("  ROBUST TRAFFIC DETECTION - Atmospheric Condition Edition")
        print("  Algorithm : MobileNet-SSD (Caffe) via OpenCV DNN - NO YOLO")
        print("  Conditions: FOG, RAIN, DEW  (auto-detect + simulation)")
        print("="*64)
        print("  Q-Quit  S-Screenshot  F-Fog  R-Rain  D-Dew  C-ClearSim")
        print("="*64 + "\n")

    def run(self):
        cap = cv2.VideoCapture(CFG["camera_index"])
        if not cap.isOpened():
            sys.exit("[ERROR] Cannot open webcam.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CFG["capture_width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG["capture_height"])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Camera opened  ({w}x{h})")
        print(f"[INFO] Detector mode : {self.detector.method_name}")
        if not self.detector.use_dnn:
            print("[INFO] MOG2 mode: warming up background model (45 frames)...")

        while True:
            ret, raw = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame     = self._apply_simulation(raw.copy())
            cond, met = self.analyser.analyse(frame)
            if self._sim_cond:
                cond = self._sim_cond

            enhanced   = self.enhancer.enhance(frame.copy(), cond)
            detections = self.detector.detect(enhanced)

            vis = enhanced.copy()
            self.hud.draw_detections(vis, detections)

            output = self._compose(frame, vis, cond, met, len(detections))
            cv2.imshow("Traffic Detection - Atmospheric Conditions", output)
            self.stats.update(len(detections), cond)

            key = cv2.waitKey(1) & 0xFF
            if not self._handle_key(key, output):
                break

        cap.release()
        cv2.destroyAllWindows()
        self._summary()

    def _apply_simulation(self, frame):
        if self._sim_cond == "FOG":  return self.simulator.fog(frame)
        if self._sim_cond == "RAIN": return self.simulator.rain(frame)
        if self._sim_cond == "DEW":  return self.simulator.dew(frame)
        return frame

    def _compose(self, original, annotated, cond, met, n_veh):
        h, w = original.shape[:2]
        hw   = w // 2
        L    = cv2.resize(original,  (hw, h))
        R    = cv2.resize(annotated, (hw, h))
        cc   = HUDRenderer.COND_COLOR.get(cond,(255,255,255))
        self.hud.panel_label(L, "INPUT  (original)", (200,200,200))
        self.hud.panel_label(R, f"ENHANCED  [{cond}]  - {n_veh} vehicles", cc)
        combined = np.hstack([L, R])
        info_bar = self.hud.render_info_bar(
            combined.shape[1], cond, met, n_veh,
            self.stats, self.detector.method_name, self._sim_cond)
        return np.vstack([combined, info_bar])

    def _handle_key(self, key, output):
        if key == ord("q"): return False
        if key == ord("s"):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(CFG["output_dir"], f"traffic_{ts}.jpg")
            cv2.imwrite(path, output)
            print(f"[SAVE] {path}")
        if key == ord("f"): self._sim_cond = None if self._sim_cond=="FOG"  else "FOG"
        if key == ord("r"): self._sim_cond = None if self._sim_cond=="RAIN" else "RAIN"
        if key == ord("d"): self._sim_cond = None if self._sim_cond=="DEW"  else "DEW"
        if key == ord("c"): self._sim_cond = None
        return True

    def _summary(self):
        print("\n-- Session Summary --")
        print(f"  Peak simultaneous vehicles : {self.stats.peak_vehs}")
        for cond, cnt in self.stats.cond_counts.items():
            if cnt: print(f"  {cond:6s} frames : {cnt}")
        print()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int,   default=0,    help="Camera index")
    parser.add_argument("--conf",   type=float, default=0.50, help="Confidence threshold")
    args = parser.parse_args()
    CFG["camera_index"]   = args.camera
    CFG["conf_threshold"] = args.conf
    TrafficDetectionSystem().run()