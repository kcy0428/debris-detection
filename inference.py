"""
학습된 YOLOv8n-seg 모델로 영상을 분석해 부유물 양을 판정합니다.
실행: python inference.py

결과 영상: output_result.mp4
판정: 탐지된 부유물 세그멘테이션 마스크 면적이 AREA_THRESH 이상 → HIGH, 미만 → LOW
하단 그래프: 프레임별 마스크 픽셀 합계(coverage %) 변화 추이
"""
import cv2
import numpy as np
from ultralytics import YOLO
import time

VIDEO_PATH  = r"C:\Users\RTX\Desktop\제진기.mp4"
MODEL_PATH  = r"D:\GitHub\debris_detection\runs\debris_seg_v2-2\weights\best.pt"
OUTPUT_PATH = r"D:\GitHub\debris_detection\output_result.mp4"
CONF_THRESH = 0.3
AREA_THRESH = 0.40   # 프레임 면적의 40% 이상 → HIGH

COLOR_HIGH    = (0,   0, 220)    # 빨강
COLOR_LOW     = (0, 200,  50)    # 초록
COLOR_MASK    = (0, 165, 255)    # 주황 마스크
COLOR_GRAPH   = (255, 220,  60)  # 그래프 선 (노란색)
COLOR_THRESH  = (80,  80, 220)   # 임계선 (붉은 계열)

GRAPH_H     = 120   # 하단 그래프 패널 높이 (px)
GRAPH_PAD   = 8     # 그래프 상하 여백
STATUS_H    = 80    # 상단 상태바 높이 (px)


def put_text(img, text, pos, font_scale=1.0, color=(255, 255, 255), thickness=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


def overlay_mask(frame, mask_bool, color, alpha=0.45):
    colored = np.zeros_like(frame)
    colored[mask_bool] = color
    return cv2.addWeighted(frame, 1.0, colored, alpha, 0)


def draw_status(frame, label, coverage_pct, pixel_count, count, fps_val):
    w = frame.shape[1]
    color    = COLOR_HIGH if label == "HIGH" else COLOR_LOW
    label_kr = "DEBRIS: HIGH (many)" if label == "HIGH" else "DEBRIS: LOW  (few)"

    cv2.rectangle(frame, (0, 0), (w, STATUS_H), (20, 20, 20), -1)
    put_text(frame, label_kr, (15, 52), font_scale=1.4, color=color, thickness=3)
    info = (f"Coverage: {coverage_pct:.1f}%  |  Mask px: {pixel_count:,}"
            f"  |  Objects: {count}  |  FPS: {fps_val:.1f}  |  Threshold: {AREA_THRESH*100:.0f}%")
    put_text(frame, info, (15, 74), font_scale=0.5, color=(190, 190, 190), thickness=1)
    return frame


def draw_graph(canvas, history, frame_w, total_frames):
    """
    하단 패널에 coverage(%) 변화 그래프를 그립니다.
    - 가로축: 전체 영상 프레임 기준 현재 위치
    - 세로축: 0% ~ 100%
    - 노란 선: coverage 추이
    - 붉은 점선: 40% 임계선
    """
    gh = GRAPH_H
    gw = frame_w

    # 패널 배경
    cv2.rectangle(canvas, (0, 0), (gw, gh), (15, 15, 15), -1)

    # Y축 눈금선 (0%, 40%, 100%)
    for pct, label in [(0, "  0%"), (40, " 40%"), (100, "100%")]:
        y = int(gh - GRAPH_PAD - (pct / 100) * (gh - GRAPH_PAD * 2))
        color = (50, 50, 50) if pct != 40 else (60, 60, 160)
        cv2.line(canvas, (0, y), (gw, y), color, 1)
        put_text(canvas, label, (4, y - 2), font_scale=0.35, color=(140, 140, 140), thickness=1)

    # 임계선 표시 (40%)
    thresh_y = int(gh - GRAPH_PAD - AREA_THRESH * (gh - GRAPH_PAD * 2))
    cv2.line(canvas, (0, thresh_y), (gw, thresh_y), COLOR_THRESH, 1)

    if len(history) < 2:
        return

    # 히스토리 → 픽셀 좌표 변환
    # 가로: 전체 total_frames 기준으로 스케일 (없으면 len(history) 기준)
    n = len(history)
    x_scale = gw / max(total_frames, n)

    pts = []
    for i, cov in enumerate(history):
        x = int(i * x_scale)
        y = int(gh - GRAPH_PAD - (cov / 100.0) * (gh - GRAPH_PAD * 2))
        y = max(GRAPH_PAD, min(gh - GRAPH_PAD, y))
        pts.append((x, y))

    # 면적 채우기 (그래프 아래)
    fill_pts = [(pts[0][0], gh - GRAPH_PAD)] + pts + [(pts[-1][0], gh - GRAPH_PAD)]
    cv2.fillPoly(canvas, [np.array(fill_pts, dtype=np.int32)], (30, 60, 30))

    # 선 그리기
    for i in range(1, len(pts)):
        cv2.line(canvas, pts[i - 1], pts[i], COLOR_GRAPH, 2, cv2.LINE_AA)

    # 현재 위치 강조 (마지막 점)
    lx, ly = pts[-1]
    dot_color = COLOR_HIGH if history[-1] >= AREA_THRESH * 100 else COLOR_LOW
    cv2.circle(canvas, (lx, ly), 5, dot_color, -1, cv2.LINE_AA)

    # 그래프 레이블
    put_text(canvas, "Coverage % over time", (gw - 190, gh - 4),
             font_scale=0.38, color=(100, 100, 100), thickness=1)


def run():
    model = YOLO(MODEL_PATH)
    cap   = cv2.VideoCapture(VIDEO_PATH)

    fps_src     = cap.get(cv2.CAP_PROP_FPS)
    width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_area  = width * height
    out_height  = height + GRAPH_H   # 상단 영상 + 하단 그래프

    writer = cv2.VideoWriter(OUTPUT_PATH,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps_src, (width, out_height))

    print(f"Model  : {MODEL_PATH}")
    print(f"Video  : {width}x{height} @ {fps_src:.1f}fps, {total} frames")
    print(f"Thresh : coverage >= {AREA_THRESH*100:.0f}%  →  HIGH")
    print(f"Output : {width}x{out_height} (영상 + 그래프 패널)")

    coverage_history = []   # 프레임별 coverage(%) 기록
    t_prev = time.time()
    idx    = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=CONF_THRESH, verbose=False)
        res     = results[0]

        combined_mask = np.zeros((height, width), dtype=bool)
        obj_count     = 0
        vis           = frame.copy()

        if res.masks is not None:
            for seg_mask in res.masks.data:
                mask_np = seg_mask.cpu().numpy()
                mask_resized = cv2.resize(
                    mask_np, (width, height), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                combined_mask |= mask_resized
                obj_count     += 1

            vis = overlay_mask(vis, combined_mask, COLOR_MASK)

            if res.boxes is not None:
                for box in res.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cv2.rectangle(vis, (x1, y1), (x2, y2), COLOR_MASK, 2)
                    put_text(vis, f"{conf:.2f}", (x1, max(y1 - 6, 12)),
                             font_scale=0.5, color=COLOR_MASK, thickness=1)

        pixel_count = int(combined_mask.sum())
        coverage    = pixel_count / frame_area
        cov_pct     = coverage * 100
        label       = "HIGH" if coverage >= AREA_THRESH else "LOW"

        coverage_history.append(cov_pct)

        t_now   = time.time()
        fps_val = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev  = t_now

        # 상단: 영상 + 상태바
        vis = draw_status(vis, label, cov_pct, pixel_count, obj_count, fps_val)

        # 하단: 그래프 패널
        graph_panel = np.zeros((GRAPH_H, width, 3), dtype=np.uint8)
        draw_graph(graph_panel, coverage_history, width, total)

        # 상하 합체
        out_frame = np.vstack([vis, graph_panel])
        writer.write(out_frame)

        idx += 1
        if idx % 48 == 0:
            print(f"  [{idx/total*100:5.1f}%] coverage={cov_pct:.1f}% px={pixel_count:,} -> {label}")

    cap.release()
    writer.release()
    print(f"\nDone! -> {OUTPUT_PATH}")


if __name__ == "__main__":
    run()
