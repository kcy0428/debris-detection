"""
Debris Detection GUI (Hailo RPi5)
Run: python3 hailo_gui.py
"""
import sys
import time
import threading

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from hailo_platform import (
    HEF, VDevice, InferVStreams,
    InputVStreamParams, OutputVStreamParams, FormatType
)

HEF_PATH   = "/home/pi/hailo-rpi5-examples/chan/best.hef"
INPUT_SIZE = 640

COLOR_HIGH   = (0,   0, 220)
COLOR_NORMAL = (0, 200, 255)
COLOR_LOW    = (0, 200,  50)
COLOR_MASK   = (0, 165, 255)

STATUS_H = 60
GAUGE_W  = 130


# ── Preprocessing / Postprocessing ──────────────────────────────

def letterbox(img, target=640):
    h, w = img.shape[:2]
    scale = target / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    pad_top  = (target - nh) // 2
    pad_left = (target - nw) // 2
    canvas[pad_top:pad_top+nh, pad_left:pad_left+nw] = resized
    return canvas, scale, pad_top, pad_left


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def decode_yolov8_seg(outputs, conf_thresh, orig_h, orig_w,
                       scale, pad_top, pad_left, nms_iou=0.45):
    # Per-scale confidence (raw logits) → flatten & concat → sigmoid
    cls8  = outputs["best/conv45"][0].reshape(-1, 1).astype(np.float32)   # (6400,1)
    cls16 = outputs["best/conv61"][0].reshape(-1, 1).astype(np.float32)   # (1600,1)
    cls32 = outputs["best/conv74"][0].reshape(-1, 1).astype(np.float32)   # (400,1)
    conf_raw = _sigmoid(np.concatenate([cls8, cls16, cls32], axis=0))     # (8400,1)

    # Per-scale mask coefficients → flatten & concat
    coef8  = outputs["best/conv46"][0].reshape(-1, 32).astype(np.float32)  # (6400,32)
    coef16 = outputs["best/conv62"][0].reshape(-1, 32).astype(np.float32)  # (1600,32)
    coef32 = outputs["best/conv75"][0].reshape(-1, 32).astype(np.float32)  # (20x20,32)
    coef_raw = np.concatenate([coef8, coef16, coef32], axis=0)             # (8400,32)

    # Proto masks and bbox regression (same names as before)
    proto_raw = outputs["best/conv48"][0].astype(np.float32)               # (160,160,32)

    reg8  = outputs["best/conv44"][0].astype(np.float32)  # (80,80,64)
    reg16 = outputs["best/conv60"][0].astype(np.float32)  # (40,40,64)
    reg32 = outputs["best/conv73"][0].astype(np.float32)  # (20,20,64)

    boxes  = _decode_boxes(reg8, reg16, reg32)  # (8400,4) xyxy
    scores = conf_raw[:, 0]

    keep = scores >= conf_thresh
    if keep.sum() == 0:
        return [], [], np.zeros((orig_h, orig_w), dtype=bool)

    boxes_f  = boxes[keep]
    scores_f = scores[keep]
    coef_f   = coef_raw[keep]

    idxs = _nms(boxes_f, scores_f, nms_iou)
    if len(idxs) == 0:
        return [], [], np.zeros((orig_h, orig_w), dtype=bool)

    boxes_f  = boxes_f[idxs]
    scores_f = scores_f[idxs]
    coef_f   = coef_f[idxs]

    proto_flat  = proto_raw.reshape(-1, 32)  # (160*160, 32)
    mask_logits = coef_f @ proto_flat.T
    mask_logits = mask_logits.reshape(-1, 160, 160)
    mask_sig    = 1.0 / (1.0 + np.exp(-mask_logits * 8))

    combined     = np.zeros((orig_h, orig_w), dtype=bool)
    final_boxes  = []
    final_scores = []

    for i, (box, score) in enumerate(zip(boxes_f, scores_f)):
        x1, y1, x2, y2 = box
        x1 = int(np.clip((x1 - pad_left) / scale, 0, orig_w - 1))
        y1 = int(np.clip((y1 - pad_top)  / scale, 0, orig_h - 1))
        x2 = int(np.clip((x2 - pad_left) / scale, 0, orig_w))
        y2 = int(np.clip((y2 - pad_top)  / scale, 0, orig_h))

        m = cv2.resize(mask_sig[i], (INPUT_SIZE, INPUT_SIZE),
                        interpolation=cv2.INTER_LINEAR)
        m_crop = m[pad_top:pad_top + int(orig_h * scale),
                   pad_left:pad_left + int(orig_w * scale)]
        m_orig = cv2.resize(m_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        mask_bool = m_orig > 0.5

        bbox_mask = np.zeros((orig_h, orig_w), dtype=bool)
        bbox_mask[y1:y2, x1:x2] = True
        mask_bool &= bbox_mask

        combined |= mask_bool
        final_boxes.append((x1, y1, x2, y2))
        final_scores.append(float(score))

    return final_boxes, final_scores, combined


def _decode_boxes(reg8, reg16, reg32):
    boxes_list = []
    for reg, stride in [(reg8, 8), (reg16, 16), (reg32, 32)]:
        gh, gw = reg.shape[0], reg.shape[1]  # (H, W, 64)
        reg_t  = reg.reshape(gh * gw, 4, 16)
        exp    = np.exp(reg_t)
        reg_t  = exp / exp.sum(axis=-1, keepdims=True)
        bins   = np.arange(16, dtype=np.float32)
        dist   = (reg_t * bins).sum(axis=-1) * stride

        xs = (np.arange(gw) + 0.5) * stride
        ys = (np.arange(gh) + 0.5) * stride
        cx, cy = np.meshgrid(xs, ys)
        cx = cx.reshape(-1)
        cy = cy.reshape(-1)

        boxes_list.append(np.stack([
            cx - dist[:, 0], cy - dist[:, 1],
            cx + dist[:, 2], cy + dist[:, 3]
        ], axis=1))

    return np.concatenate(boxes_list, axis=0).astype(np.float32)


def _nms(boxes, scores, iou_thresh):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    order = scores.argsort()[::-1]
    keep  = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(xx2 - xx1, 0) * np.maximum(yy2 - yy1, 0)
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


# ── Visualization helpers ────────────────────────────────────────

def classify(coverage, thresh_normal, thresh_high):
    if coverage >= thresh_high:
        return "HIGH"
    elif coverage >= thresh_normal:
        return "NORMAL"
    return "LOW"


def label_color(label):
    return {"HIGH": COLOR_HIGH, "NORMAL": COLOR_NORMAL, "LOW": COLOR_LOW}[label]


def put_text(img, text, pos, font_scale=1.0, color=(255,255,255), thickness=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


def overlay_mask(frame, mask_bool, color, alpha=0.45):
    colored = np.zeros_like(frame)
    colored[mask_bool] = color
    return cv2.addWeighted(frame, 1.0, colored, alpha, 0)


def draw_status(frame, label, coverage_pct, count, fps_val):
    w = frame.shape[1]
    color = label_color(label)
    cv2.rectangle(frame, (0, 0), (w, STATUS_H), (20, 20, 20), -1)
    put_text(frame, f"DEBRIS: {label}", (10, 40),
             font_scale=1.1, color=color, thickness=2)
    info = f"Coverage: {coverage_pct:.1f}%  |  Objects: {count}  |  FPS: {fps_val:.1f}"
    put_text(frame, info, (10, 56),
             font_scale=0.45, color=(190,190,190), thickness=1)
    return frame


def draw_gauge(canvas, coverage_pct, label, thresh_normal, thresh_high):
    h, w = canvas.shape[:2]
    canvas[:] = (15, 15, 15)
    put_text(canvas, "LEVEL", (w//2 - 20, 20),
             font_scale=0.4, color=(160,160,160), thickness=1)

    bx1, bx2 = 15, w - 15
    by1, by2 = 30, h - 80
    bh = by2 - by1

    ny = by2 - int(thresh_normal * bh)
    hy = by2 - int(thresh_high   * bh)

    cv2.rectangle(canvas, (bx1, ny),  (bx2, by2), (10, 60, 10), -1)
    cv2.rectangle(canvas, (bx1, hy),  (bx2, ny),  (10, 60, 60), -1)
    cv2.rectangle(canvas, (bx1, by1), (bx2, hy),  (60, 10, 10), -1)

    fill_ratio = min(coverage_pct / 100.0, 1.0)
    fill_y = max(by1, by2 - int(fill_ratio * bh))
    cv2.rectangle(canvas, (bx1, fill_y), (bx2, by2), label_color(label), -1)

    cv2.line(canvas, (bx1, ny), (bx2, ny), (200,200,200), 1)
    cv2.line(canvas, (bx1, hy), (bx2, hy), (200,200,200), 1)
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (100,100,100), 1)

    cx = (bx1 + bx2) // 2
    for text, mid_y, col in [
        ("HIGH",   (by1 + hy) // 2, (220,100,100)),
        ("NORMAL", (hy + ny)  // 2, (100,200,200)),
        ("LOW",    (ny + by2) // 2, (100,220,100)),
    ]:
        put_text(canvas, text, (cx - len(text)*5, mid_y + 5),
                 font_scale=0.4, color=col, thickness=1)

    put_text(canvas, f"{int(thresh_high*100)}%",   (bx2+3, hy+4),
             font_scale=0.3, color=(160,160,160), thickness=1)
    put_text(canvas, f"{int(thresh_normal*100)}%", (bx2+3, ny+4),
             font_scale=0.3, color=(160,160,160), thickness=1)

    color = label_color(label)
    put_text(canvas, label,                  (6, h-52), font_scale=0.65, color=color,         thickness=2)
    put_text(canvas, f"{coverage_pct:.1f}%", (6, h-30), font_scale=0.55, color=(220,220,220), thickness=1)
    put_text(canvas, "DEBRIS",               (6, h-10), font_scale=0.35, color=(100,100,100), thickness=1)


# ── Hailo model loader thread ────────────────────────────────────

class HailoLoader(QtCore.QThread):
    loaded = QtCore.pyqtSignal(object, object, object, object)
    failed = QtCore.pyqtSignal(str)

    def run(self):
        try:
            hef    = HEF(HEF_PATH)
            target = VDevice()
            nets   = target.configure(hef)
            net    = nets[0]
            in_params  = InputVStreamParams.make_from_network_group(
                net, quantized=False, format_type=FormatType.UINT8)
            out_params = OutputVStreamParams.make_from_network_group(
                net, quantized=False, format_type=FormatType.FLOAT32)
            self.loaded.emit(target, net, in_params, out_params)
        except Exception as e:
            self.failed.emit(str(e))


# ── Video worker thread ──────────────────────────────────────────

class VideoWorker(QtCore.QThread):
    frame_ready      = QtCore.pyqtSignal(QtGui.QImage, float, str, float)
    position_changed = QtCore.pyqtSignal(int, int)
    finished_video   = QtCore.pyqtSignal()
    error            = QtCore.pyqtSignal(str)

    def __init__(self, video_path, target, net, in_params, out_params):
        super().__init__()
        self.video_path = video_path
        self.target     = target
        self.net        = net
        self.in_params  = in_params
        self.out_params = out_params

        self._pause_evt = threading.Event()
        self._pause_evt.set()
        self._stop = False
        self._lock = threading.Lock()

        self.speed         = 1.0
        self.conf          = 0.3
        self.thresh_normal = 0.05
        self.thresh_high   = 0.15
        self.seek_frame    = None
        self.record_path   = None
        self._writer       = None

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error.emit("Cannot open video file.")
            return

        fps_src    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total      = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_area = max(width * height, 1)

        if self.record_path:
            self._writer = cv2.VideoWriter(
                self.record_path, cv2.VideoWriter_fourcc(*"mp4v"),
                fps_src, (width + GAUGE_W, height))

        t_prev = time.time()

        with InferVStreams(self.net, self.in_params, self.out_params) as pipeline:
            net_params = self.net.create_params()
            with self.net.activate(net_params):
                while not self._stop:
                    self._pause_evt.wait()
                    if self._stop:
                        break

                    with self._lock:
                        seek = self.seek_frame
                        self.seek_frame = None
                    if seek is not None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, seek)

                    loop_start = time.time()
                    ret, frame = cap.read()
                    if not ret:
                        self.finished_video.emit()
                        break

                    with self._lock:
                        conf  = self.conf
                        tn    = self.thresh_normal
                        th    = self.thresh_high
                        speed = max(self.speed, 0.05)

                    inp, scale, pad_top, pad_left = letterbox(frame, INPUT_SIZE)
                    input_data = {"best/input_layer1": np.expand_dims(inp, 0)}

                    outputs = pipeline.infer(input_data)

                    boxes, scores, combined_mask = decode_yolov8_seg(
                        outputs, conf, height, width, scale, pad_top, pad_left)

                    vis = frame.copy()
                    if combined_mask.any():
                        vis = overlay_mask(vis, combined_mask, COLOR_MASK)

                    pixel_count = int(combined_mask.sum())
                    coverage    = pixel_count / frame_area
                    cov_pct     = coverage * 100
                    label       = classify(coverage, tn, th)
                    obj_count   = len(boxes)

                    t_now   = time.time()
                    fps_val = 1.0 / max(t_now - t_prev, 1e-6)
                    t_prev  = t_now

                    vis   = draw_status(vis, label, cov_pct, obj_count, fps_val)
                    gauge = np.zeros((height, GAUGE_W, 3), dtype=np.uint8)
                    draw_gauge(gauge, cov_pct, label, tn, th)
                    out_frame = np.hstack([vis, gauge])

                    if self._writer is not None:
                        self._writer.write(out_frame)

                    rgb = cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb.shape
                    qimg = QtGui.QImage(rgb.data, w, h, ch * w,
                                        QtGui.QImage.Format_RGB888).copy()

                    cur_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    self.position_changed.emit(cur_idx, total)
                    self.frame_ready.emit(qimg, cov_pct, label, fps_val)

                    elapsed         = time.time() - loop_start
                    target_interval = 1.0 / (fps_src * speed)
                    remain          = target_interval - elapsed
                    if remain > 0:
                        time.sleep(remain)

        if self._writer is not None:
            self._writer.release()
        cap.release()

    def pause(self):  self._pause_evt.clear()
    def resume(self): self._pause_evt.set()

    def stop(self):
        self._stop = True
        self._pause_evt.set()

    def set_speed(self, v):
        with self._lock: self.speed = v

    def set_conf(self, v):
        with self._lock: self.conf = v

    def set_thresholds(self, tn, th):
        with self._lock:
            self.thresh_normal = tn
            self.thresh_high   = th

    def seek_to(self, frame_idx):
        with self._lock: self.seek_frame = frame_idx


# ── Main Window ──────────────────────────────────────────────────

def labeled_slider(minimum, maximum, value, on_change):
    s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    s.setMinimum(minimum)
    s.setMaximum(maximum)
    s.setValue(value)
    s.valueChanged.connect(on_change)
    return s


class MainWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Debris Detection Viewer (Hailo NPU)")
        self.resize(1100, 720)

        self.hailo_target = None
        self.hailo_net    = None
        self.hailo_inp    = None
        self.hailo_out    = None
        self.worker       = None
        self.video_path   = None
        self.is_playing   = False
        self.user_seeking = False
        self.save_path    = None

        self._build_ui()
        self._load_model()

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)

        top_row = QtWidgets.QHBoxLayout()
        self.btn_open = QtWidgets.QPushButton("Open Video...")
        self.btn_open.clicked.connect(self.on_open_video)
        self.lbl_path = QtWidgets.QLabel("No video selected")
        self.lbl_path.setStyleSheet("color: #888;")
        top_row.addWidget(self.btn_open)
        top_row.addWidget(self.lbl_path, 1)
        root.addLayout(top_row)

        self.video_label = QtWidgets.QLabel("Loading Hailo model...")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white;")
        self.video_label.setMinimumSize(640, 400)
        root.addWidget(self.video_label, 1)

        seek_row = QtWidgets.QHBoxLayout()
        self.slider_pos = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_pos.setMinimum(0)
        self.slider_pos.setMaximum(0)
        self.slider_pos.sliderPressed.connect(lambda: setattr(self, "user_seeking", True))
        self.slider_pos.sliderReleased.connect(self.on_seek_released)
        self.lbl_time = QtWidgets.QLabel("0 / 0")
        seek_row.addWidget(self.slider_pos, 1)
        seek_row.addWidget(self.lbl_time)
        root.addLayout(seek_row)

        ctrl_row = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("Play")
        self.btn_play.clicked.connect(self.on_play_pause)
        self.btn_play.setEnabled(False)
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_stop.setEnabled(False)
        ctrl_row.addWidget(self.btn_play)
        ctrl_row.addWidget(self.btn_stop)
        ctrl_row.addStretch(1)
        root.addLayout(ctrl_row)

        grid = QtWidgets.QGridLayout()

        self.lbl_speed    = QtWidgets.QLabel("Speed: 1.00x")
        self.slider_speed = labeled_slider(25, 400, 100, self.on_speed_changed)
        grid.addWidget(self.lbl_speed,    0, 0)
        grid.addWidget(self.slider_speed, 0, 1)

        self.lbl_conf    = QtWidgets.QLabel("Confidence: 0.30")
        self.slider_conf = labeled_slider(5, 90, 30, self.on_conf_changed)
        grid.addWidget(self.lbl_conf,    1, 0)
        grid.addWidget(self.slider_conf, 1, 1)

        self.lbl_normal    = QtWidgets.QLabel("NORMAL threshold: 5%")
        self.slider_normal = labeled_slider(1, 50, 5, self.on_thresh_changed)
        grid.addWidget(self.lbl_normal,    2, 0)
        grid.addWidget(self.slider_normal, 2, 1)

        self.lbl_high    = QtWidgets.QLabel("HIGH threshold: 15%")
        self.slider_high = labeled_slider(2, 90, 15, self.on_thresh_changed)
        grid.addWidget(self.lbl_high,    3, 0)
        grid.addWidget(self.slider_high, 3, 1)

        root.addLayout(grid)

        save_row = QtWidgets.QHBoxLayout()
        self.chk_save = QtWidgets.QCheckBox("Save result as mp4")
        self.chk_save.toggled.connect(self.on_save_toggled)
        self.lbl_save_path = QtWidgets.QLabel("")
        self.lbl_save_path.setStyleSheet("color: #888;")
        save_row.addWidget(self.chk_save)
        save_row.addWidget(self.lbl_save_path, 1)
        root.addLayout(save_row)

        self.lbl_status = QtWidgets.QLabel("")
        root.addWidget(self.lbl_status)

    def _load_model(self):
        self.loader = HailoLoader()
        self.loader.loaded.connect(self.on_model_loaded)
        self.loader.failed.connect(self.on_model_failed)
        self.loader.start()

    def on_model_loaded(self, target, net, in_params, out_params):
        self.hailo_target = target
        self.hailo_net    = net
        self.hailo_inp    = in_params
        self.hailo_out    = out_params
        self.video_label.setText("Select a video file to begin.")
        self.lbl_status.setText("Hailo model loaded.")

    def on_model_failed(self, msg):
        self.video_label.setText("Model load failed")
        QtWidgets.QMessageBox.critical(self, "Error", f"Hailo model load failed:\n{msg}")

    def on_open_video(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Video",
            "/home/pi/hailo-rpi5-examples/chan",
            "Video files (*.mp4 *.avi *.mov *.mkv *.wmv);;All files (*)")
        if not path:
            return
        if self.hailo_net is None:
            QtWidgets.QMessageBox.information(self, "Info", "Model is still loading. Please wait.")
            return
        self.video_path = path
        self.lbl_path.setText(path)
        self._start_worker()

    def _start_worker(self):
        self._stop_worker()
        self.worker = VideoWorker(
            self.video_path,
            self.hailo_target, self.hailo_net,
            self.hailo_inp, self.hailo_out)
        self.worker.set_speed(self.slider_speed.value() / 100.0)
        self.worker.set_conf(self.slider_conf.value() / 100.0)
        self.worker.set_thresholds(self.slider_normal.value() / 100.0,
                                    self.slider_high.value() / 100.0)
        if self.chk_save.isChecked() and self.save_path:
            self.worker.record_path = self.save_path

        self.worker.frame_ready.connect(self.on_frame_ready)
        self.worker.position_changed.connect(self.on_position_changed)
        self.worker.finished_video.connect(self.on_video_finished)
        self.worker.error.connect(self.on_worker_error)
        self.worker.start()

        self.is_playing = True
        self.btn_play.setEnabled(True)
        self.btn_play.setText("Pause")
        self.btn_stop.setEnabled(True)

    def _stop_worker(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
            self.worker = None
        self.is_playing = False

    def on_frame_ready(self, qimg, cov_pct, label, fps_val):
        pix = QtGui.QPixmap.fromImage(qimg)
        pix = pix.scaled(self.video_label.width(), self.video_label.height(),
                          QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)
        self.lbl_status.setText(
            f"Status: {label}   |   Coverage: {cov_pct:.1f}%   |   FPS: {fps_val:.1f}")

    def on_position_changed(self, cur_idx, total):
        if self.user_seeking:
            return
        self.slider_pos.blockSignals(True)
        self.slider_pos.setMaximum(max(total, 1))
        self.slider_pos.setValue(cur_idx)
        self.slider_pos.blockSignals(False)
        self.lbl_time.setText(f"{cur_idx} / {total}")

    def on_video_finished(self):
        self.is_playing = False
        self.btn_play.setText("Play")
        self.lbl_status.setText("Playback finished.")

    def on_worker_error(self, msg):
        QtWidgets.QMessageBox.critical(self, "Error", msg)

    def on_play_pause(self):
        if self.worker is None:
            return
        if self.is_playing:
            self.worker.pause()
            self.is_playing = False
            self.btn_play.setText("Play")
        else:
            self.worker.resume()
            self.is_playing = True
            self.btn_play.setText("Pause")

    def on_stop(self):
        if self.worker is None:
            return
        self._stop_worker()
        self.btn_play.setText("Play")
        self.btn_play.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.slider_pos.setValue(0)
        self.lbl_time.setText("0 / 0")
        self.lbl_status.setText("Stopped.")

    def on_seek_released(self):
        self.user_seeking = False
        if self.worker is not None:
            self.worker.seek_to(self.slider_pos.value())

    def on_speed_changed(self, v):
        speed = v / 100.0
        self.lbl_speed.setText(f"Speed: {speed:.2f}x")
        if self.worker is not None:
            self.worker.set_speed(speed)

    def on_conf_changed(self, v):
        conf = v / 100.0
        self.lbl_conf.setText(f"Confidence: {conf:.2f}")
        if self.worker is not None:
            self.worker.set_conf(conf)

    def on_thresh_changed(self, _v):
        if self.slider_high.value() <= self.slider_normal.value():
            self.slider_high.blockSignals(True)
            self.slider_high.setValue(self.slider_normal.value() + 1)
            self.slider_high.blockSignals(False)
        tn = self.slider_normal.value() / 100.0
        th = self.slider_high.value()   / 100.0
        self.lbl_normal.setText(f"NORMAL threshold: {self.slider_normal.value()}%")
        self.lbl_high.setText(f"HIGH threshold: {self.slider_high.value()}%")
        if self.worker is not None:
            self.worker.set_thresholds(tn, th)

    def on_save_toggled(self, checked):
        if not checked:
            self.save_path = None
            self.lbl_save_path.setText("")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Output", "output_result.mp4", "MP4 files (*.mp4)")
        if not path:
            self.chk_save.setChecked(False)
            return
        self.save_path = path
        self.lbl_save_path.setText(path)
        if self.worker is not None:
            self.worker.record_path = path

    def closeEvent(self, event):
        self._stop_worker()
        if self.hailo_target is not None:
            self.hailo_target.release()
        event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
