import cv2
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Qt5Agg')
import time
from client import connect_to_pi, get_state, command_loop, send_json, get_sock
import threading
from queue import Queue, Empty
import cProfile
import keyboard
import tkinter as tk
import os
import math
from collections import deque


# ============================================================
# CNN ARCHITECTURE
# ============================================================
# This MUST match the architecture used during training.

class MaskCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x.squeeze(1)


# ============================================================
# LOAD MODEL
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MaskCNN().to(device)
model.load_state_dict(torch.load("best_mask_cnn.pth", map_location=device))
model.eval()  # evaluation mode

print("Model loaded successfully.")


def predict_mask(mask):
    # Make sure mask is grayscale
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    # Same resize used during training
    resized = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_NEAREST)

    # 0-255 -> 0.0-1.0
    resized = resized.astype(np.float32) / 255.0

    # [128, 128] -> [batch, channel, height, width]
    tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(tensor)
        probability = torch.sigmoid(logit).item()

    # GOOD = 1, BAD = 0
    prediction = "GOOD" if probability >= 0.5 else "BAD"
    return prediction, probability


SAMPLE_DIR = "mask_samples"
os.makedirs(SAMPLE_DIR, exist_ok=True)   # cv2.imwrite silently fails if the folder is missing

state = {
    "headless": False,
    "show_mask": True,
    "show_lanes": True,
    "params_finalized": False,
    "paused": False,
    "quit": False,
}


def launch_control_gui():
    root = tk.Tk()
    root.title("Lane Tracker Controls")

    def toggle_headless():
        state["headless"] = not state["headless"]
        print("Headless:", state["headless"])

    def toggle_mask():
        state["show_mask"] = not state["show_mask"]
        print("Show mask:", state["show_mask"])

    def toggle_lanes():
        state["show_lanes"] = not state["show_lanes"]
        print("Show lanes:", state["show_lanes"])

    def reopen_params():
        state["params_finalized"] = False
        state["headless"] = False
        print("Parameter tuning reopened")

    def save_params():
        state["params_finalized"] = True
        state["headless"] = True
        print("Params saved, switching to headless")

    def quit_program():
        state["quit"] = True
        root.destroy()

    tk.Button(root, text="Toggle Headless", command=toggle_headless).pack(fill="x")
    tk.Button(root, text="Toggle Mask", command=toggle_mask).pack(fill="x")
    tk.Button(root, text="Toggle Lanes", command=toggle_lanes).pack(fill="x")
    tk.Button(root, text="Reopen Params", command=reopen_params).pack(fill="x")
    tk.Button(root, text="Save Params / Headless", command=save_params).pack(fill="x")
    tk.Button(root, text="Quit", command=quit_program).pack(fill="x")

    root.mainloop()


command_queue = Queue(maxsize=5)

cap = cv2.VideoCapture("Videos/phonecamlong.mp4")

headless = False

profiler = cProfile.Profile()

points = []
state_lock = threading.Lock()

display_wait = 0.1
last_display = time.time()

command_hz = 0.05  # ---> 20hz
last_command = time.time()

ROBOT_STATE = dict({})

MAX_ERRORS = 3
_CROSSES = 0

# Working resolution (defined early so the parameter bounds can use it)
TARGET_W = 640
TARGET_H = 360


class PID:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.integral = 0
        self.prev_error = 0
        self.prev_time = None

    def update(self, error):
        now = time.time()

        if self.prev_time is None:
            self.prev_time = now
            return 0

        dt = now - self.prev_time

        p = self.kp * error

        self.integral += error * dt
        i = self.ki * self.integral

        derivative = (error - self.prev_error) / dt
        d = self.kd * derivative

        output = p + i + d

        self.prev_error = error
        self.prev_time = now

        return output

    def set_params(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd


# ------------ HELPERS ----------------------------------------
def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ============================================================
# PARAMETER BOUNDS
# ============================================================
# (min, max) in the same units as p[...] (i.e. AFTER trackbar scaling).
# p stays a flat dict of plain numbers so preprocess_tunable, the PID,
# retune_params, etc. can use p["roi"] directly.

PARAM_BOUNDS = {
    "roi":           (0.30, 0.75),   # fraction of the frame cropped off the top
    "brightness":    (60, 220),      # target mean gray; too low = mush, too high = clipping
    "dark_offset":   (5, 60),
    "dark_kernel":   (3, 21),        # must stay odd
    "sobel_thresh":  (5, 150),
    "bright_offset": (5, 80),
    "cc_min_area":   (100, 5000),    # pixels
    "cc_min_h":      (10, 150),      # pixels; also capped by mask height in clamp_params
    "dilate_iter":   (1, 8),
    "erode_iter":    (1, 8),
    "min_q":         (0, 8),         # not currently used anywhere
    "dehaze_alpha":  (0.5, 3.0),     # contrast gain
    "dehaze_beta":   (-50, 0),       # negative = darken
    "dehaze_gamma":  (0.4, 2.0),     # tiny gammas make the LUT blow out
    "clahe_clip":    (1.0, 8.0),
    "y_look":        (0, TARGET_H - 1),   # capped dynamically in clamp_params
    "kp":            (0.0, 2.0),
    "kd":            (0.0, 1.5),
    "ki":            (0.0, 0.4),
}

# Parameters stored as ints (everything else is float)
INT_PARAMS = {
    "brightness", "dark_offset", "dark_kernel", "sobel_thresh", "bright_offset",
    "cc_min_area", "cc_min_h", "dilate_iter", "erode_iter", "min_q", "y_look",
}

# Parameters the auto-tuner should NOT touch (mask quality says nothing about them)
NO_RETUNE = {"y_look", "kp", "kd", "ki", "min_q"}


def clamp_params(p, frame_h=None):
    """Return a copy of p with every value inside PARAM_BOUNDS (and sanity-capped)."""
    if frame_h is None:
        frame_h = TARGET_H
    out = dict(p)

    def _cast(k, v):
        if k == "dark_kernel":
            return int(round(v)) | 1               # keep odd
        if k in INT_PARAMS:
            return int(round(v))
        return float(v)

    # Pass 1: ROI first, because the dynamic caps depend on it
    if "roi" in out:
        lo, hi = PARAM_BOUNDS["roi"]
        out["roi"] = float(clamp(out["roi"], lo, hi))

    # Height of the warped mask (matches the crop in preprocess_tunable)
    mask_h = max(1, frame_h - int(frame_h * out.get("roi", 0.5)))

    # Pass 2: everything else
    for k, (lo, hi) in PARAM_BOUNDS.items():
        if k == "roi" or k not in out:
            continue
        if k == "y_look":
            hi = mask_h - 1                        # can't look past the bottom of the mask
        elif k == "cc_min_h":
            hi = min(hi, int(mask_h * 0.9))        # a filter taller than the mask kills every component
        out[k] = _cast(k, clamp(out[k], lo, hi))

    return out


# ------------- PERSPECTIVE TRANSOFORM TOOLS -------------------
def x_at_y(p1, p2, y_target):
    x1, y1 = p1
    x2, y2 = p2

    if x2 == x1:
        return x1

    m = (y2 - y1) / (x2 - x1)

    if abs(m) < 1e-8:
        return x1

    return x1 + (y_target - y1) / m


def getPerspective(points, frame, roi_y0):
    h, w = frame.shape[:2]

    pts = np.array(points, dtype=np.float32).copy()
    pts[:, 1] -= roi_y0

    tl, tr, br, bl = pts

    y_top = 0
    y_bottom = h - 1

    new_tl_x = x_at_y(bl, tl, y_top)
    new_tr_x = x_at_y(br, tr, y_top)
    new_bl_x = x_at_y(bl, tl, y_bottom)
    new_br_x = x_at_y(br, tr, y_bottom)

    corrected = np.float32([
        [new_tl_x, y_top],
        [new_tr_x, y_top],
        [new_br_x, y_bottom],
        [new_bl_x, y_bottom]
    ])

    dst = np.float32([
        [w * 0.25, 0],
        [w * 0.75, 0],
        [w * 0.75, h],
        [w * 0.25, h]
    ])

    return cv2.getPerspectiveTransform(corrected, dst)


# ------------ GET POINTS EVENT --------------
def mouse_callback(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        print(f"Point {len(points)}: {(x, y)}")


# ---------------- LANE FINDERS ---------------
def sliding_window_search(mask, n_windows=12, margin=60, min_pix=40, showDebug=False):

    h, w = mask.shape
    if showDebug:
        debug = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    bottom_half = mask[h // 2:, :]
    hist = np.sum(bottom_half, axis=0).astype(np.float32)

    hist = cv2.GaussianBlur(hist.reshape(1, -1), (1, 31), 0).flatten()

    mid = w // 2
    left_base = int(np.argmax(hist[:mid]))
    right_base = int(np.argmax(hist[mid:])) + mid

    win_h = h // n_windows

    left_x_cur = left_base
    right_x_cur = right_base

    left_px_x, left_px_y = [], []
    right_px_x, right_px_y = [], []

    nz_y, nz_x = np.nonzero(mask)

    for win in range(n_windows):
        y_lo = h - (win + 1) * win_h
        y_hi = h - win * win_h

        lx_lo, lx_hi = left_x_cur - margin, left_x_cur + margin
        rx_lo, rx_hi = right_x_cur - margin, right_x_cur + margin

        lx_lo, lx_hi = max(0, lx_lo), min(w, lx_hi)
        rx_lo, rx_hi = max(0, rx_lo), min(w, rx_hi)

        if showDebug:
            cv2.rectangle(debug, (lx_lo, y_lo), (lx_hi, y_hi), (0, 255, 0), 1)
            cv2.rectangle(debug, (rx_lo, y_lo), (rx_hi, y_hi), (0, 100, 255), 1)

        l_idx = ((nz_y >= y_lo) & (nz_y < y_hi) &
                 (nz_x >= lx_lo) & (nz_x < lx_hi))
        r_idx = ((nz_y >= y_lo) & (nz_y < y_hi) &
                 (nz_x >= rx_lo) & (nz_x < rx_hi))

        lxs, lys = nz_x[l_idx], nz_y[l_idx]
        rxs, rys = nz_x[r_idx], nz_y[r_idx]

        left_px_x.extend(lxs)
        left_px_y.extend(lys)
        right_px_x.extend(rxs)
        right_px_y.extend(rys)

        if len(lxs) >= min_pix:
            left_x_cur = int(np.mean(lxs))
        if len(rxs) >= min_pix:
            right_x_cur = int(np.mean(rxs))

    left_fit = _fit(left_px_x, left_px_y)
    right_fit = _fit(right_px_x, right_px_y)

    if not showDebug:
        debug = None
    return left_fit, right_fit, \
        (np.array(left_px_x), np.array(left_px_y)), \
        (np.array(right_px_x), np.array(right_px_y)), \
        debug


def poly_search(mask, left_fit, right_fit, margin=50, showDebug=False):
    global _CROSSES
    global MAX_ERRORS

    h, w = mask.shape
    if showDebug:
        debug = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    # all white points on the mask
    nz_y, nz_x = np.nonzero(mask)
    ys = nz_y.astype(np.float32)

    # uses the previous frame's polynomial; we are not yet fitting a new line
    def in_band(fit):
        if fit is None:
            return np.zeros(len(nz_y), dtype=bool)
        pred_x = np.polyval(fit, ys)
        return (nz_x > pred_x - margin) & (nz_x < pred_x + margin)

    l_idx = in_band(left_fit)
    r_idx = in_band(right_fit)

    lxs, lys = nz_x[l_idx], nz_y[l_idx]
    rxs, rys = nz_x[r_idx], nz_y[r_idx]

    new_left = _fit(lxs, lys)
    new_left = new_left if new_left is not None else left_fit
    new_right = _fit(rxs, rys)
    new_right = new_right if new_right is not None else right_fit

    plot_y = np.linspace(0, h - 1, h)
    if showDebug:
        if new_left is not None:
            _draw_band(debug, new_left, plot_y, margin, (0, 255, 0))
        if new_right is not None:
            _draw_band(debug, new_right, plot_y, margin, (0, 100, 255))

    def isValid(lf, rf):
        if lf is None or rf is None:
            return False
        ys = np.linspace(0, h - 1, 20)
        lf_xs = np.polyval(lf, ys)
        rf_xs = np.polyval(rf, ys)
        if not np.all(lf_xs < rf_xs):
            return False

        widths = rf_xs - lf_xs
        # minimum width scales from 16% at top to 20% at bottom
        min_w = np.linspace(w * 0.16, w * 0.2, 20)

        if not np.all(widths > min_w):
            return False
        return True

    if not isValid(new_left, new_right):
        _CROSSES += 1
        new_left = left_fit
        new_right = right_fit
        if _CROSSES >= MAX_ERRORS:
            new_left = None
            new_right = None
            _CROSSES = 0
    else:
        _CROSSES = 0

    if not showDebug:
        debug = None
    return new_left, new_right, (lxs, lys), (rxs, rys), debug


def _fit(xs, ys, degree=2):
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) < 10:
        return None
    try:
        return np.polyfit(ys, xs, degree)
    except (np.RankWarning, ValueError):
        return None


def _draw_band(img, fit, plot_y, margin, color):
    h, w = img.shape[:2]
    cx = np.polyval(fit, plot_y).astype(np.int32)
    lx = np.clip(cx - margin, 0, w - 1)
    rx = np.clip(cx + margin, 0, w - 1)
    pts_l = np.stack([lx, plot_y.astype(np.int32)], axis=1)
    pts_r = np.stack([rx, plot_y.astype(np.int32)], axis=1)[::-1]
    poly_pts = np.vstack([pts_l, pts_r])
    overlay = img.copy()
    cv2.fillPoly(overlay, [poly_pts], (*color, 60))
    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)


def poly_x(fit, y):
    if fit is None:
        return None
    return np.polyval(fit, y)


# ---------------- LANE TRACKER CLASS ----------------
class LaneTracker:

    def __init__(self, smooth_n=8, reacquire_threshold=0.6):
        self.smooth_n = smooth_n
        self.thresh = reacquire_threshold

        self._left_buf = deque(maxlen=smooth_n)
        self._right_buf = deque(maxlen=smooth_n)

        self._left_fit = None
        self._right_fit = None

        self.confidence = 0.0          # 0-1
        self.center_offset_px = None   # +ve = car is right of center
        self.error_norm = None
        self.prev_error = None
        self.prev_filtered = None
        self.steering = 0.0
        self.pid = PID(kp=0.5, kd=0.15, ki=0)

    # ------------------------------------------------------------------
    def update(self, mask, y_look=0):

        has_prev = (self._left_fit is not None and
                    self._right_fit is not None)

        if has_prev and self.confidence > self.thresh:
            lf, rf, lpx, rpx, dbg = poly_search(
                mask, self._left_fit, self._right_fit)
        else:
            lf, rf, lpx, rpx, dbg = sliding_window_search(mask)

        conf = self._score_fits(lf, rf, lpx, rpx, mask)

        if conf > 0.2:
            if lf is not None:
                self._left_buf.append(lf)
            if rf is not None:
                self._right_buf.append(rf)

        self._left_fit = self._smooth(self._left_buf)
        self._right_fit = self._smooth(self._right_buf)
        self.confidence = conf

        self._update_center_offset(mask, y_look)
        self.error_norm = self.center_offset_px / (mask.shape[0] / 2)
        if self.prev_error is None:
            self.steering = clamp(self.pid.update(self.error_norm), -1, 1)
            self.prev_error = self.error_norm
        else:
            self.smooth_steering()

        return self._left_fit, self._right_fit, self.confidence, dbg

    def smooth_steering(self):
        if self.confidence < 0.6:
            self.error_norm = self.prev_error
        if abs(self.error_norm - self.prev_error) > 0.34:
            self.error_norm = self.prev_error

        if self.prev_filtered is None:
            filtered = self.error_norm
            self.prev_filtered = filtered
            self.steering = clamp(self.pid.update(filtered), -1, 1)
            self.prev_error = self.error_norm
        else:
            filtered_error = 0.2 * self.error_norm + 0.8 * self.prev_filtered

            self.prev_error = self.error_norm
            self.prev_filtered = filtered_error
            self.steering = clamp(self.pid.update(filtered_error), -1, 1)

    def _smooth(self, buf):
        if not buf:
            return None
        arr = np.array(buf)
        # weight recent frames more heavily
        weights = np.arange(1, len(arr) + 1, dtype=np.float32)
        return np.average(arr, axis=0, weights=weights)

    def _score_fits(self, lf, rf, lpx, rpx, mask):
        h, w = mask.shape
        score = 0.0

        n_l = len(lpx[0]) if lpx[0] is not None else 0
        n_r = len(rpx[0]) if rpx[0] is not None else 0
        pix_score = min(1.0, (n_l + n_r) / 1500.0)
        score += pix_score * 0.4

        if lf is None or rf is None:
            return score

        y_vals = [int(h * 0.8), int(h * 0.2)]
        widths = [abs(poly_x(rf, y) - poly_x(lf, y)) for y in y_vals]
        width_ok = all(40 < ww < w * 0.9 for ww in widths)
        score += 0.3 if width_ok else 0.0

        ys = np.linspace(0, h - 1, 20)
        lxs = np.polyval(lf, ys)
        rxs = np.polyval(rf, ys)
        score += 0.3 if np.all(lxs < rxs) else 0.0

        return np.clip(score, 0.0, 1.0)

    def _update_center_offset(self, mask, y_look):
        x_l = poly_x(self._left_fit, y_look)
        x_r = poly_x(self._right_fit, y_look)

        lane_center = (x_l + x_r) / 2

        h, w = mask.shape[:2]
        mid = w / 2

        self.center_offset_px = lane_center - mid


# -------------------------- DRAWING FUNCTIONS -------------------------
def draw_lane_overlay(frame, mask_shape, left_fit, right_fit, roi_y, points,
                      confidence=1.0, show_center=True):

    h, w = mask_shape
    M = getPerspective(points, frame, roi_y)
    frame = cv2.warpPerspective(frame, M, (w, h))

    overlay = np.zeros((h, w, 3), dtype=np.uint8)

    plot_y = np.linspace(0, h - 1, h, dtype=np.float32)

    def valid_curve(fit):
        if fit is None:
            return None
        xs = np.polyval(fit, plot_y)
        xs = np.clip(xs, 0, w - 1)
        return np.stack([xs.astype(np.int32), plot_y.astype(np.int32)], axis=1)

    lpts = valid_curve(left_fit)
    rpts = valid_curve(right_fit)

    # filled polygon between lanes
    if lpts is not None and rpts is not None:
        alpha = max(0.15, min(0.45, confidence * 0.5))
        poly_pts = np.vstack([lpts, rpts[::-1]])
        fill = overlay.copy()
        cv2.fillPoly(fill, [poly_pts], (0, int(220 * confidence), 0))
        cv2.addWeighted(fill, alpha, overlay, 1 - alpha, 0, overlay)

    if lpts is not None:
        cv2.polylines(overlay, [lpts], False, (0, 255, 100), 3)
    if rpts is not None:
        cv2.polylines(overlay, [rpts], False, (0, 120, 255), 3)

    if show_center and lpts is not None and rpts is not None:
        cxs = ((np.polyval(left_fit, plot_y) +
                np.polyval(right_fit, plot_y)) / 2).astype(np.int32)
        cpts = np.stack([cxs, plot_y.astype(np.int32)], axis=1)
        cv2.polylines(overlay, [cpts], False, (255, 255, 0), 2)

    bar_w = int(w * 0.25)
    cv2.rectangle(overlay, (10, 10), (10 + bar_w, 28), (60, 60, 60), -1)
    cv2.rectangle(overlay, (10, 10), (10 + int(bar_w * confidence), 28),
                  (0, 255 * confidence, 255 * (1 - confidence)), -1)
    cv2.putText(overlay, f"conf {confidence:.2f}", (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    if frame.shape[:2] != (h, w):
        overlay = cv2.resize(overlay, (frame.shape[1], frame.shape[0]))

    return cv2.addWeighted(frame, 1.0, overlay, 1.0, 0)


def draw_steering_hud(frame, center_offset_px, confidence, y_look):
    """Small steering indicator at the bottom of the frame."""
    h, w = frame.shape[:2]
    cx = w // 2
    cy = h - 30
    bar_half = 120

    cv2.circle(frame, (int(cx + center_offset_px), y_look), 5, (0, 0, 255), 2)

    cv2.rectangle(frame, (cx - bar_half, cy - 10),
                  (cx + bar_half, cy + 10), (50, 50, 50), -1)

    if center_offset_px is not None and confidence > 0.3:
        indicator_x = int(np.clip(cx + center_offset_px * 0.5,
                                  cx - bar_half, cx + bar_half))
        color = (0, 255, 0) if abs(center_offset_px) < 30 else (0, 100, 255)
        cv2.rectangle(frame, (cx - 2, cy - 10), (cx + 2, cy + 10),
                      (255, 255, 255), -1)
        side = "R" if center_offset_px > 0 else "L"
        label = f"{side} {abs(center_offset_px):.0f}px"
        cv2.putText(frame, label, (cx - 30, cy - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        cv2.circle(frame, (int(cx + center_offset_px), cy), 5, (0, 0, 255), 2)
    return frame


ret, frame = cap.read()
if not ret:
    cap.release()
    raise SystemExit("could not read first frame from video")
print(frame.shape)


# ----------------- CUSTOM PARAMETERS ------------------

PARAM_WIN = "Parameters"
cv2.namedWindow(PARAM_WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(PARAM_WIN, 500, 600)


def tb(name, default, max_val, win=PARAM_WIN):
    cv2.createTrackbar(name, win, default, max_val, lambda _: None)
    return name


TB_ROI              = tb("ROI % (x0.01)",          50,  95)
TB_BRIGHTNESS       = tb("Brightness target",      140, 255)
TB_BRIGHT_OFFSET    = tb("Bright offset",           20, 100)

TB_DARK_OFFSET      = tb("Dark offset",             20, 100)
TB_DARK_KERNEL      = tb("Dark kernel (odd)",        5,  21)

TB_SOBEL_THRESH     = tb("Sobel thresh",            25, 150)

TB_CC_MIN_AREA      = tb("CC min area (x10)",      200, 500)   # x10 -> 0-5000
TB_CC_MIN_H         = tb("CC min height",           60, 300)

TB_DILATE_ITER      = tb("Dilate iters",             3,   8)
TB_ERODE_ITER       = tb("Erode iters",              3,   8)

TB_MIN_Q            = tb("Min quality",              3,   8)

TB_DEHAZE_ALPHA     = tb("Dehaze alpha (x0.1)",     13,  30)   # /10  -> 0.0-3.0
TB_DEHAZE_BETA      = tb("Dehaze beta",             10,  50)   # negated internally
TB_DEHAZE_GAMMA     = tb("Dehaze gamma (x0.01)",    85, 200)   # /100 -> 0.0-2.0

TB_CLAHE_CLIP       = tb("CLAHE clip (x0.1)",       30,  80)   # /10  -> 0.0-8.0

# y_look is in warped-mask pixels, so its max is the working height, NOT the raw video height
TB_Y_LOOK           = tb("Y look",                   0, TARGET_H - 1)
TB_KP               = tb("kp", 5, 20)
TB_KD               = tb("kd", 0, 150)
TB_KI               = tb("ki", 0, 40)


# param key -> (trackbar name, scale).   p[key] = trackbar_value * scale
# This single table drives get_params, update_parameter_trackbars and the trackbar limits,
# so the three can never drift apart again.
PARAM_TRACKBARS = {
    "roi":           (TB_ROI,           0.01),
    "brightness":    (TB_BRIGHTNESS,    1),
    "dark_offset":   (TB_DARK_OFFSET,   1),
    "dark_kernel":   (TB_DARK_KERNEL,   1),
    "sobel_thresh":  (TB_SOBEL_THRESH,  1),
    "bright_offset": (TB_BRIGHT_OFFSET, 1),
    "cc_min_area":   (TB_CC_MIN_AREA,   10),
    "cc_min_h":      (TB_CC_MIN_H,      1),
    "dilate_iter":   (TB_DILATE_ITER,   1),
    "erode_iter":    (TB_ERODE_ITER,    1),
    "min_q":         (TB_MIN_Q,         1),
    "dehaze_alpha":  (TB_DEHAZE_ALPHA,  0.1),
    "dehaze_beta":   (TB_DEHAZE_BETA,  -1),
    "dehaze_gamma":  (TB_DEHAZE_GAMMA,  0.01),
    "clahe_clip":    (TB_CLAHE_CLIP,    0.1),
    "y_look":        (TB_Y_LOOK,        1),
    "kp":            (TB_KP,            0.1),
    "kd":            (TB_KD,            0.01),
    "ki":            (TB_KI,            0.01),
}


def apply_trackbar_limits():
    """Enforce PARAM_BOUNDS on the sliders themselves (OpenCV >= 4.x)."""
    for key, (name, scale) in PARAM_TRACKBARS.items():
        lo, hi = PARAM_BOUNDS[key]
        a, b = sorted((lo / scale, hi / scale))
        tb_lo = int(math.ceil(round(a, 6)))
        tb_hi = int(math.floor(round(b, 6)))
        try:
            if key != "y_look":                # y_look max depends on ROI, handled in clamp_params
                cv2.setTrackbarMax(name, PARAM_WIN, tb_hi)
            cv2.setTrackbarMin(name, PARAM_WIN, tb_lo)
        except (AttributeError, cv2.error):
            pass                               # older OpenCV: clamp_params still protects us


apply_trackbar_limits()


def get(name, win=PARAM_WIN):
    return cv2.getTrackbarPos(name, win)


def get_params():
    raw = {}
    for key, (name, scale) in PARAM_TRACKBARS.items():
        v = get(name) * scale
        raw[key] = int(round(v)) if key in INT_PARAMS else round(v, 4)
    return clamp_params(raw)


# -------------------- PRE PROCESSING --------------------

_lut_cache     = {}          # gamma -> LUT table
_clahe_cache   = {}          # clipLimit -> CLAHE object
_M_cache       = {}          # (points, shape, roi_y) -> perspective matrix
_kernel_small  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_kernel_large  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 6))
_kernel_diamond = cv2.getStructuringElement(cv2.MORPH_DIAMOND, ksize=(5, 5))
_kernel_dk     = {}          # ksize -> ellipse kernel for dark mask


def _get_lut(gamma):
    if gamma not in _lut_cache:
        inv_gamma = 1.0 / gamma
        _lut_cache[gamma] = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)]
        ).astype("uint8")
    return _lut_cache[gamma]


def _get_clahe(clip):
    if clip not in _clahe_cache:
        _clahe_cache[clip] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return _clahe_cache[clip]


def _get_M(points, frame, roi_y):
    key = (tuple(points), frame.shape[:2], roi_y)
    if key not in _M_cache:
        _M_cache[key] = getPerspective(points, frame, roi_y)
    return _M_cache[key]


def _get_dk(ksize):
    if ksize not in _kernel_dk:
        _kernel_dk[ksize] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return _kernel_dk[ksize]


def scale_points(frame, points, TARGET_W=640, TARGET_H=360):
    orig_h, orig_w = frame.shape[:2]
    scale_x = TARGET_W / orig_w
    scale_y = TARGET_H / orig_h

    return [(int(x * scale_x), int(y * scale_y)) for x, y in points]


def preprocess_tunable(frame, points, p, return_stages=False):
    """
    Full mask pipeline. With return_stages=True it also returns a dict of every
    intermediate image (in order) so display_pipeline() can show them.
    """
    stages = {}
    if return_stages:
        stages["1 Input"] = frame.copy()

    # ── ROI crop ──────────────────────────────────────────────────────
    orig_h, orig_w = frame.shape[:2]
    roi_y = orig_h * p["roi"]
    frame = frame[int(orig_h * p['roi']):, :]
    if return_stages:
        stages["2 ROI crop"] = frame.copy()

    # ── dehaze (contrast + gamma) ─────────────────────────────────────
    frame = cv2.LUT(
        cv2.convertScaleAbs(frame, alpha=p['dehaze_alpha'], beta=p['dehaze_beta']),
        _get_lut(p['dehaze_gamma'])
    )
    if return_stages:
        stages["3 Dehaze (contrast + gamma)"] = frame.copy()

    # auto brightness
    gray_tmp = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = p['brightness'] / max(float(gray_tmp.mean()), 1)
    frame = cv2.convertScaleAbs(frame, alpha=scale, beta=0)
    if return_stages:
        stages["4 Auto brightness"] = frame.copy()

    # LAB once
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # enhance luminance
    l = _get_clahe(p['clahe_clip']).apply(l)
    cv2.normalize(l, l, 0, 255, cv2.NORM_MINMAX)
    if return_stages:
        stages["5 CLAHE (L channel)"] = l.copy()

    # perspective warp
    h, w = frame.shape[:2]
    M = _get_M(points, frame, roi_y)
    gray = cv2.warpPerspective(l, M, (w, h))
    if return_stages:
        stages["6 Bird's-eye warp"] = gray.copy()

    mean_g = float(gray.mean())

    # dark mask
    ksize = max(1, int(p['dark_kernel']))
    if ksize % 2 == 0:          # Gaussian kernel must be odd
        ksize += 1
    gray_d = cv2.GaussianBlur(gray, (ksize, ksize), 0)
    dark_mask = np.bitwise_not(
        cv2.dilate(
            (gray_d < (gray_d.mean() - p['dark_offset'])).view(np.uint8) * 255,
            _get_dk(ksize), iterations=1
        )
    )
    if return_stages:
        stages["7 Dark-region rejection"] = dark_mask.copy()

    sobelx = cv2.Sobel(gray_d, cv2.CV_16S, 1, 0, ksize=7)
    abs_s = cv2.convertScaleAbs(sobelx)
    _, grad = cv2.threshold(abs_s, p['sobel_thresh'], 255, cv2.THRESH_BINARY)
    if return_stages:
        stages["8 Sobel-X edges"] = grad.copy()

    # bright mask
    bright_mask = (gray > mean_g + p['bright_offset']).view(np.uint8) * 255
    if return_stages:
        stages["9 Bright mask"] = bright_mask.copy()

    # ── combine + morphology ──────────────────────────────────────────
    combined = cv2.bitwise_and(dark_mask, np.bitwise_and(grad, bright_mask))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, _kernel_large)
    combined = cv2.dilate(combined, _kernel_diamond, iterations=p['dilate_iter'])
    combined = cv2.erode(combined, _kernel_small, iterations=p['erode_iter'])
    if return_stages:
        stages["10 Combined + morphology"] = combined.copy()

    # ── connected component filter ────────────────────────────────────
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        combined, connectivity=8
    )
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        heights = stats[1:, cv2.CC_STAT_HEIGHT]
        valid = np.where(
            (areas > p['cc_min_area']) & (heights > p['cc_min_h'])
        )[0] + 1  # +1 to offset background label
        filtered = np.isin(labels, valid).astype(np.uint8) * 255
    else:
        filtered = np.zeros_like(combined)

    mask = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, _kernel_small, iterations=2)

    if return_stages:
        stages["11 Final mask"] = mask.copy()
        return mask, stages
    return mask


def overlay_params(frame, p):
    panel = np.zeros((len(p) * 22 + 20, 320, 3), dtype=np.uint8)
    for idx, (k, v) in enumerate(p.items()):
        txt = f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}"
        cv2.putText(panel, txt, (8, 18 + idx * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 180), 1)
    return panel


# -------------------- PIPELINE VISUALIZER --------------------
_pipeline_windows = []     # names of windows opened by display_pipeline


def close_pipeline_windows():
    for name in _pipeline_windows:
        try:
            cv2.destroyWindow(name)
        except cv2.error:
            pass
    _pipeline_windows.clear()


def _fit_tile(img, tw, th, label, bar_h=24):
    """Letterbox img into a (tw x th) tile with a caption bar on top."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = min(tw / w, th / h)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=interp)

    tile = np.zeros((th + bar_h, tw, 3), np.uint8)
    y0 = bar_h + (th - img.shape[0]) // 2
    x0 = (tw - img.shape[1]) // 2
    tile[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img

    cv2.putText(tile, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def display_pipeline(frame, points, p, tracker=None, layout="windows", cols=4,
                     tile_w=360, save_path=None, show=True, block=False):
    """
    Show every stage of the image-processing pipeline.

    frame     : the working-resolution BGR frame (frame_small)
    points    : scaled_points (perspective calibration points)
    p         : parameter dict
    tracker   : optional LaneTracker, adds a final lane-fit overlay stage
    layout    : "windows" = one window per stage (tiled on screen)
                "grid"    = a single labelled montage window
    save_path : if set, also writes the montage image there (nice for LinkedIn)
    show      : False to only build/save the montage without opening windows
    block     : wait for a keypress, then close the windows (for one-off snapshots)

    Returns the montage image. Call it every frame for a live view, or once
    on a paused frame for a snapshot. imshow needs cv2.waitKey() to run elsewhere
    (track_lanes already does this while tuning).
    """
    mask, stages = preprocess_tunable(frame, points, p, return_stages=True)

    # Caption the final mask with the CNN's verdict
    labels = {k: k for k in stages}
    pred, prob = predict_mask(mask)
    final_key = list(stages)[-1]
    labels[final_key] = f"{final_key} | CNN: {pred} {prob * 100:.0f}%"

    # Optional last stage: fitted lanes drawn on the bird's-eye view
    if tracker is not None:
        roi_y = frame.shape[0] * p["roi"]
        roi_frame = frame[int(roi_y):, :]
        stages["12 Lane fit (bird's-eye)"] = draw_lane_overlay(
            roi_frame, mask.shape, tracker._left_fit, tracker._right_fit,
            roi_y, points, tracker.confidence)
        labels["12 Lane fit (bird's-eye)"] = "12 Lane fit (bird's-eye)"

    tile_h = int(tile_w * frame.shape[0] / frame.shape[1])
    tiles = [_fit_tile(img, tile_w, tile_h, labels[k]) for k, img in stages.items()]

    # ── montage ───────────────────────────────────────────────────────
    framed = [cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(60, 60, 60))
              for t in tiles]
    rows = int(math.ceil(len(framed) / cols))
    blank = np.zeros_like(framed[0])
    framed += [blank] * (rows * cols - len(framed))
    montage = np.vstack([np.hstack(framed[r * cols:(r + 1) * cols]) for r in range(rows)])

    if save_path:
        cv2.imwrite(save_path, montage)

    # ── display ───────────────────────────────────────────────────────
    if show:
        if layout == "grid":
            name = "Pipeline"
            if name not in _pipeline_windows:
                cv2.namedWindow(name, cv2.WINDOW_NORMAL)
                _pipeline_windows.append(name)
            cv2.imshow(name, montage)
        else:
            for i, (key, tile) in enumerate(zip(stages.keys(), tiles)):
                if key not in _pipeline_windows:        # position each window once
                    cv2.namedWindow(key, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(key, tile.shape[1], tile.shape[0])
                    cv2.moveWindow(key, (i % cols) * (tile.shape[1] + 12),
                                   (i // cols) * (tile.shape[0] + 40))
                    _pipeline_windows.append(key)
                cv2.imshow(key, tile)
        if block:
            cv2.waitKey(0)
            close_pipeline_windows()

    return montage


cv2.namedWindow('calib', cv2.WINDOW_NORMAL)

cv2.imshow('calib', frame)
cv2.setMouseCallback("calib", mouse_callback)
print("Click 4 points on the image")

while True:

    if len(points) == 4:
        print("Selected points:", points)
        cv2.destroyWindow('calib')
        break

    for x, y in points:
        cv2.circle(frame, (x, y), 15, (0, 0, 255), -1)

        cv2.imshow("calib", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break


tracker = LaneTracker(smooth_n=8, reacquire_threshold=0.4)

paused = False
show_pipeline = False
frame_buf = None
frame_id = 0

t0 = time.time()

scaled_points = scale_points(frame, points, TARGET_W, TARGET_H)

# NOTE: the old matplotlib live-plot block and display_state()/display_state_loop()
# were removed: the figure/line globals they used were commented out, so they could
# not run. Restore them together if you want the plots back.


def command_sender_loop():
    print("starting commands")
    while True:
        try:
            msg = command_queue.get(timeout=1.0)
            if get_sock() is not None:
                try:
                    send_json(get_sock(), msg)
                except (ConnectionRefusedError, OSError):
                    print("Could not send message to server")
        except Empty:
            continue


def send_commands(error, steering=None):
    global tracker, command_hz, last_command
    if (time.time() - last_command < command_hz) or get_sock() is None:
        last_command = time.time()
        return
    if tracker.center_offset_px is None:
        return
    last_command = time.time()
    msg = {"type": "command", "cmd": "set_lane_error", "value": error}
    if steering is not None:
        msg2 = {"type": "command", "cmd": "set_steering", "value": steering}
    try:
        command_queue.put_nowait(msg)
        if steering is not None:
            command_queue.put_nowait(msg2)
        # non-blocking, drops if queue full
    except:
        pass  # queue full, skip this frame - fine at high Hz


def evaluate_mask(mask):
    """
    Returns final mask quality from 0.0 to 1.0.
    Rejects obviously empty masks before asking the CNN.
    """
    binary = (mask > 0).astype(np.uint8)
    white_ratio = np.mean(binary)

    # Essentially empty mask
    if white_ratio < 0.005:
        return 0.0

    prediction, cnn_score = predict_mask(mask)
    return cnn_score


def _candidate_values(key, val, frac):
    """Low/high trial values for one parameter, `frac` (e.g. 0.1 = 10%) either side."""
    if isinstance(val, int):
        min_step = 2 if key == "dark_kernel" else 1     # odd kernel needs steps of 2
        delta = max(min_step, int(round(abs(val) * frac)))   # ints always move at least one step
    else:
        delta = abs(val) * frac
    return val - delta, val + delta


def retune_params(curr_params, samples, curr_avg, step_start=0.1, step_end=0.05, epochs=2):
    print(f"Starting avg: {curr_avg}")
    new_params = clamp_params(curr_params)
    step_size = (step_start - step_end) / max(epochs - 1, 1)

    # For every group of samples:
    #   1) alter one parameter up and down (within PARAM_BOUNDS)
    #   2) evaluate each sample with the altered parameters
    #   3) compare the mean score to the running average
    #   4) keep useful changes and raise the running average
    #   5) after the requested number of passes, return the best parameter set
    for epoch in range(epochs):
        print("Epoch " + str(epoch))
        frac = step_start - step_size * epoch

        for key in list(new_params.keys()):
            if key in NO_RETUNE:
                continue

            val = new_params[key]
            low_v, high_v = _candidate_values(key, val, frac)

            # clamp (bounds, odd kernel, cc_min_h cap, int/float type) via clamp_params
            low_p = clamp_params({**new_params, key: low_v})
            high_p = clamp_params({**new_params, key: high_v})
            val_low, val_high = low_p[key], high_p[key]

            if val_low == val and val_high == val:
                continue    # pinned against a bound, nothing to try

            print(f"{key}, initial {val}, range: {val_low}, {val_high}")
            score_total_high = 0.0
            score_total_low = 0.0

            for s in samples:
                mask_high = preprocess_tunable(s[0], scaled_points, high_p)
                mask_low = preprocess_tunable(s[0], scaled_points, low_p)

                score_total_high += evaluate_mask(mask_high)
                score_total_low += evaluate_mask(mask_low)

            high_mean = score_total_high / len(samples)
            low_mean = score_total_low / len(samples)

            if val_high != val and high_mean >= low_mean and high_mean > curr_avg:
                print(f"Change! {key}: {val} -> {val_high}")
                new_params = high_p
                curr_avg = high_mean
            elif val_low != val and low_mean > curr_avg:
                print(f"Change! {key}: {val} -> {val_low}")
                new_params = low_p
                curr_avg = low_mean

            if curr_avg > 0.85:
                break
        if curr_avg > 0.85:
            break

    print(f"Old params {curr_params}")
    print(f"New params {new_params}")
    return new_params


def update_parameter_trackbars(p):
    """
    Push the values in p back onto the 'Parameters' trackbars.
    Uses the same PARAM_TRACKBARS table as get_params, so scaling always matches
    (this fixes kp/kd/ki, which used to be written back unscaled).
    """
    p = clamp_params(p)
    for key, (name, scale) in PARAM_TRACKBARS.items():
        if key in p:
            cv2.setTrackbarPos(name, PARAM_WIN, int(round(p[key] / scale)))


params_finalized = False
saved_params = None
frames_processed = 0
errors_processed = 0
error_frames = []
cnn_interval = 6

sample_id = 0


def track_lanes(show_mask=True, show_lanes=True):
    global ROBOT_STATE
    global paused
    global frame_buf
    global frame_id
    global TARGET_W, TARGET_H
    global scaled_points
    global tracker
    global params_finalized
    global saved_params
    global frames_processed
    global headless
    global sample_id
    global MAX_ERRORS
    global errors_processed
    global show_pipeline
    if show_mask:
        cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
    if show_lanes:
        cv2.namedWindow("Lanes", cv2.WINDOW_NORMAL)

    while True:

        start = time.time()
        if not paused:
            ret, raw = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            frame_small = cv2.resize(raw, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
            frame_buf = frame_small.copy()
        else:
            frame_small = frame_buf.copy()
            raw = cv2.resize(frame_small, (frame_small.shape[1], frame_small.shape[0]))

        height, width = frame_small.shape[:2]

        if not params_finalized:
            p = get_params()
        else:
            p = saved_params
        tracker.pid.set_params(kp=p['kp'], kd=p['kd'], ki=p['ki'])
        roi_y = height * p["roi"]

        mask = preprocess_tunable(frame_small, scaled_points, p)

        filename = os.path.join(SAMPLE_DIR, f"mask_{sample_id:05d}.png")
        cv2.imwrite(filename, mask)
        prediction, probability = predict_mask(mask)

        left_fit, right_fit, conf, dbg = tracker.update(mask, p["y_look"])

        send_commands(tracker.center_offset_px, tracker.steering)
        end = time.time()

        h, w = mask.shape
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        cv2.putText(
            mask,
            f"{prediction} - {probability * 100:.1f}% good",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0) if prediction == "GOOD" else (0, 0, 255),
            2
        )

        # use frame_small for visualization, not raw
        if (show_lanes and not headless) or (not params_finalized):
            roi_frame = frame_small[int(frame_small.shape[0] * p['roi']):, :]

            # use scaled_points everywhere, roi_y is already in scaled space
            Minv = np.linalg.inv(getPerspective(scaled_points, roi_frame, roi_y))
            result = draw_lane_overlay(roi_frame, (h, w), left_fit, right_fit, roi_y, scaled_points, conf)
            result = draw_steering_hud(result, tracker.center_offset_px, conf, y_look=p["y_look"])
            result = cv2.warpPerspective(result, Minv, (w, roi_frame.shape[0]))

            # upscale back to original resolution just for display
            display = cv2.resize(result, (raw.shape[1], raw.shape[0] - int(raw.shape[0] * p['roi'])),
                                 interpolation=cv2.INTER_LINEAR)

            cv2.imshow("Lanes", display)
        if (show_mask and not headless) or (not params_finalized):
            cv2.imshow("Mask", mask)

        if show_pipeline:
            display_pipeline(frame_small, scaled_points, p, tracker, layout="windows")

        if sample_id % cnn_interval == 0:
            if probability < 0.65:
                errors_processed += 1
                error_frames.append([frame_small, probability])
            else:
                errors_processed = 0
                error_frames.clear()
            if errors_processed >= 3:
                error_sum = 0
                for i in range(len(error_frames)):
                    error_sum += error_frames[i][1]
                bad_avg = error_sum / len(error_frames)
                p = retune_params(p, error_frames, bad_avg)
                update_parameter_trackbars(p)
                if params_finalized:
                    saved_params = p    # otherwise the retuned values are discarded next frame

        if not params_finalized:
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):          # space = pause/unpause
                paused = not paused
            elif key == ord('p'):          # p = toggle live pipeline windows
                show_pipeline = not show_pipeline
                if not show_pipeline:
                    close_pipeline_windows()
            elif key == ord('c'):          # c = save a pipeline montage (pipeline.png)
                display_pipeline(frame_small, scaled_points, p, tracker,
                                 layout="grid", save_path="pipeline.png", show=False)
                print("Saved pipeline.png")
            elif key == ord('s'):
                print("\n── Saved params ──")
                for k, v in p.items():
                    print(f"  {k} = {v}")
                print("──────────────────\n")
                saved_params = p
                if headless:
                    cv2.destroyAllWindows()

                profiler.enable()
                params_finalized = True
                if paused:
                    paused = not paused  # No Pause >:(
        else:
            if not headless:
                key = cv2.waitKey(30) & 0xFF
            frames_processed += 1
            if keyboard.is_pressed('q'):
                cap.release()
                cv2.destroyAllWindows()
                profiler.disable()
                profiler.dump_stats("profiler.pstat")
                print(frames_processed)
                break

        sample_id += 1

    cap.release()
    cv2.destroyAllWindows()
    time.sleep(0.001)


def control():
    global command_queue
    while True:
        command = input("Enter command: ")
        msg = None
        if command.startswith("steer"):
            value = float(command.partition(" ")[2])
            value = clamp(value, -1, 1)
            msg = {"type": "command", "cmd": "set_steering", "value": value}
        if command.startswith("speed"):
            value = float(command.partition(" ")[2])
            value = clamp(value, 0, 255)
            msg = {"type": "command", "cmd": "set_speed", "value": value}
        if command == "get_state":
            print(get_state())

        if msg is not None:
            command_queue.put_nowait(msg)


def main() -> None:
    connect_to_pi()  # ---> Thread to connect to raspberry pi
    threading.Thread(target=control, daemon=True).start()
    threading.Thread(target=command_sender_loop, daemon=True).start()
    threading.Thread(target=launch_control_gui, daemon=True).start()

    track_lanes()


if __name__ == '__main__':
    main()
