"""
Rake Broken Detection GUI (Hailo RPi5)
Run: python3 gui_app.py

YOLOv8 detection (2 classes) using rake_broken_best.hef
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

HEF_PATH   = "/home/pi/hailo-rpi5-examples/chan/rake/rake_broken_best.hef"
VIDEO_DIR  = "/home/pi/hailo-rpi5-examples/chan/rake"
INPUT_SIZE = 640
NUM_CLASSES = 2

# 클래스 이름 — 실제 학습 레이블에 맞게 수정 가능
CLASS_NAMES  = ["rake", "broken"]
CLASS_COLORS = [(0, 200, 50), (0, 0, 220)]   # BGR: 초록=정상, 빨강=파손

STATUS_H = 50


# ── Preprocessing ────────────────────────────────────────────────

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


# ── Postprocessing ───────────────────────────────────────────────

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _softmax_dfl(reg):
    """DFL: (H*W, 4, 16) → distances via softmax + weighted sum."""
    exp = np.exp(reg - reg.max(axis=-1, keepdims=True))
    prob = exp / exp.sum(axis=-1, keepdims=True)
    bins = np.arange(16, dtype=np.float32)
    return (prob * bins).sum(axis=-1)


def _decode_boxes(reg8, reg16, reg32):
    boxes_list = []
    for reg, stride in [(reg8, 8), (reg16, 16), (reg32, 32)]:
        gh, gw = reg.shape[0], reg.shape[1]
        reg_t  = reg.reshape(gh * gw, 4, 16)
        dist   = _softmax_dfl(reg_t) * stride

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


def decode_yolov8_det(outputs, conf_thresh, orig_h, orig_w,
                       scale, pad_top, pad_left, nms_iou=0.45):
    """
    YOLOv8 detection 후처리.
    Returns: list of (x1,y1,x2,y2, score, class_id)
    """
    # bbox 회귀 텐서 (H,W,64)
    reg8  = outputs["rake_broken/conv41"][0].astype(np.float32)
    reg16 = outputs["rake_broken/conv52"][0].astype(np.float32)
    reg32 = outputs["rake_broken/conv62"][0].astype(np.float32)

    # 클래스 점수 텐서 (H,W,2) → sigmoid
    cls8  = _sigmoid(outputs["rake_broken/conv42"][0].astype(np.float32))
    cls16 = _sigmoid(outputs["rake_broken/conv53"][0].astype(np.float32))
    cls32 = _sigmoid(outputs["rake_broken/conv63"][0].astype(np.float32))

    # 8400개 앵커로 flatten & concat
    boxes  = _decode_boxes(reg8, reg16, reg32)                        # (8400,4)
    cls_all = np.concatenate([
        cls8.reshape(-1, NUM_CLASSES),
        cls16.reshape(-1, NUM_CLASSES),
        cls32.reshape(-1, NUM_CLASSES),
    ], axis=0)                                                         # (8400,2)

    scores   = cls_all.max(axis=1)                                     # (8400,)
    class_ids = cls_all.argmax(axis=1)                                 # (8400,)

    keep = scores >= conf_thresh
    if keep.sum() == 0:
        return []

    boxes_f    = boxes[keep]
    scores_f   = scores[keep]
    class_ids_f = class_ids[keep]

    # 클래스별 NMS
    final = []
    for cid in range(NUM_CLASSES):
        mask = class_ids_f == cid
        if mask.sum() == 0:
            continue
        idxs = _nms(boxes_f[mask], scores_f[mask], nms_iou)
        b = boxes_f[mask][idxs]
        s = scores_f[mask][idxs]
        for box, score in zip(b, s):
            x1, y1, x2, y2 = box
            x1 = int(np.clip((x1 - pad_left) / scale, 0, orig_w - 1))
            y1 = int(np.clip((y1 - pad_top)  / scale, 0, orig_h - 1))
            x2 = int(np.clip((x2 - pad_left) / scale, 0, orig_w))
            y2 = int(np.clip((y2 - pad_top)  / scale, 0, orig_h))
            final.append((x1, y1, x2, y2, float(score), cid))

    return final


# ── Visualization ────────────────────────────────────────────────

def put_text(img, text, pos, font_scale=1.0, color=(255,255,255), thickness=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


def draw_detections(frame, detections):
    for (x1, y1, x2, y2, score, cid) in detections:
        color = CLASS_COLORS[cid]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASS_NAMES[cid]} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        put_text(frame, label, (x1 + 2, y1 - 4),
                 font_scale=0.55, color=(255, 255, 255), thickness=1)
    return frame


def draw_status(frame, detections, fps_val):
    w = frame.shape[1]
    counts = [sum(1 for d in detections if d[5] == i) for i in range(NUM_CLASSES)]
    cv2.rectangle(frame, (0, 0), (w, STATUS_H), (20, 20, 20), -1)

    # 클래스별 카운트 표시
    x = 10
    for cid, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        text = f"{name.upper()}: {counts[cid]}"
        put_text(frame, text, (x, 34), font_scale=0.9, color=color, thickness=2)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        x += tw + 30

    info = f"Total: {len(detections)}  |  FPS: {fps_val:.1f}"
    (tw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    put_text(frame, info, (w - tw - 10, 34),
             font_scale=0.45, color=(190, 190, 190), thickness=1)
    return frame


# ── Hailo model loader ───────────────────────────────────────────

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


# ── Video worker ─────────────────────────────────────────────────

class VideoWorker(QtCore.QThread):
    frame_ready      = QtCore.pyqtSignal(QtGui.QImage, list, float)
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

        self.speed       = 1.0
        self.conf        = 0.3
        self.seek_frame  = None
        self.record_path = None
        self._writer     = None

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error.emit("Cannot open video file.")
            return

        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if self.record_path:
            self._writer = cv2.VideoWriter(
                self.record_path, cv2.VideoWriter_fourcc(*"mp4v"),
                fps_src, (width, height))

        t_prev = time.time()
        in_name = self.net.get_input_vstream_infos()[0].name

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
                        speed = max(self.speed, 0.05)

                    inp, scale, pad_top, pad_left = letterbox(frame, INPUT_SIZE)
                    outputs = pipeline.infer({in_name: np.expand_dims(inp, 0)})

                    detections = decode_yolov8_det(
                        outputs, conf, height, width, scale, pad_top, pad_left)

                    vis = frame.copy()
                    vis = draw_detections(vis, detections)
                    vis = draw_status(vis, detections, 0)  # fps 나중에 덮어씀

                    t_now   = time.time()
                    fps_val = 1.0 / max(t_now - t_prev, 1e-6)
                    t_prev  = t_now

                    # FPS를 상태바에 업데이트
                    vis = draw_status(vis, detections, fps_val)

                    if self._writer is not None:
                        self._writer.write(vis)

                    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb.shape
                    qimg = QtGui.QImage(rgb.data, w, h, ch * w,
                                        QtGui.QImage.Format_RGB888).copy()

                    cur_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    self.position_changed.emit(cur_idx, total)
                    self.frame_ready.emit(qimg, detections, fps_val)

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
        self.setWindowTitle("Rake Broken Detection (Hailo-8L)")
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

        # 상단: 파일 선택
        top_row = QtWidgets.QHBoxLayout()
        self.btn_open = QtWidgets.QPushButton("Open Video...")
        self.btn_open.clicked.connect(self.on_open_video)
        self.lbl_path = QtWidgets.QLabel("No video selected")
        self.lbl_path.setStyleSheet("color: #888;")
        top_row.addWidget(self.btn_open)
        top_row.addWidget(self.lbl_path, 1)
        root.addLayout(top_row)

        # 영상 표시
        self.video_label = QtWidgets.QLabel("Loading Hailo model...")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white;")
        self.video_label.setMinimumSize(640, 400)
        root.addWidget(self.video_label, 1)

        # 탐지 결과 카운터 패널
        count_row = QtWidgets.QHBoxLayout()
        self.lbl_counts = []
        for cid, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
            r, g, b = color[2], color[1], color[0]
            lbl = QtWidgets.QLabel(f"{name.upper()}: 0")
            lbl.setStyleSheet(
                f"color: rgb({r},{g},{b}); font-size: 15px; font-weight: bold;"
                f" padding: 4px 12px; border: 1px solid rgb({r},{g},{b}); border-radius: 4px;")
            count_row.addWidget(lbl)
            self.lbl_counts.append(lbl)
        count_row.addStretch(1)
        root.addLayout(count_row)

        # 시크 슬라이더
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

        # 재생 버튼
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

        # 슬라이더 설정
        grid = QtWidgets.QGridLayout()

        self.lbl_speed    = QtWidgets.QLabel("Speed: 1.00x")
        self.slider_speed = labeled_slider(25, 400, 100, self.on_speed_changed)
        grid.addWidget(self.lbl_speed,    0, 0)
        grid.addWidget(self.slider_speed, 0, 1)

        self.lbl_conf    = QtWidgets.QLabel("Confidence: 0.30")
        self.slider_conf = labeled_slider(5, 90, 30, self.on_conf_changed)
        grid.addWidget(self.lbl_conf,    1, 0)
        grid.addWidget(self.slider_conf, 1, 1)

        root.addLayout(grid)

        # 저장 옵션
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

    # ── 모델 로딩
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
        self.lbl_status.setText("Hailo model loaded.  |  Classes: " + ", ".join(CLASS_NAMES))

    def on_model_failed(self, msg):
        self.video_label.setText("Model load failed")
        QtWidgets.QMessageBox.critical(self, "Error", f"Hailo model load failed:\n{msg}")

    # ── 동영상 선택
    def on_open_video(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Video", VIDEO_DIR,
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

    # ── 프레임 갱신
    def on_frame_ready(self, qimg, detections, fps_val):
        pix = QtGui.QPixmap.fromImage(qimg)
        pix = pix.scaled(self.video_label.width(), self.video_label.height(),
                          QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

        counts = [sum(1 for d in detections if d[5] == i) for i in range(NUM_CLASSES)]
        for cid, lbl in enumerate(self.lbl_counts):
            lbl.setText(f"{CLASS_NAMES[cid].upper()}: {counts[cid]}")

        self.lbl_status.setText(
            f"Total detections: {len(detections)}   |   FPS: {fps_val:.1f}")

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

    # ── 컨트롤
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
        for lbl, name in zip(self.lbl_counts, CLASS_NAMES):
            lbl.setText(f"{name.upper()}: 0")

    def on_seek_released(self):
        self.user_seeking = False
        if self.worker is not None:
            self.worker.seek_to(self.slider_pos.value())

    def on_speed_changed(self, v):
        self.lbl_speed.setText(f"Speed: {v/100.0:.2f}x")
        if self.worker is not None:
            self.worker.set_speed(v / 100.0)

    def on_conf_changed(self, v):
        self.lbl_conf.setText(f"Confidence: {v/100.0:.2f}")
        if self.worker is not None:
            self.worker.set_conf(v / 100.0)

    def on_save_toggled(self, checked):
        if not checked:
            self.save_path = None
            self.lbl_save_path.setText("")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Output", "rake_output.mp4", "MP4 files (*.mp4)")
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
