"""
[라벨링 없이 즉시 실행 가능 — 기준선 추정용]
배경차분 + 색상 마스킹으로 부유물 면적을 추정합니다.

한계: 정지한 쓰레기는 배경으로 흡수되어 미탐지됩니다.
정확한 탐지는 YOLOv8n-seg 전이학습(train.py) 사용을 권장합니다.

실행: python quick_estimate.py
"""
import cv2
import numpy as np

VIDEO_PATH  = r"C:\Users\RTX\Desktop\제진기.mp4"
OUTPUT_PATH = r"C:\Users\RTX\Desktop\debris_detection\quick_result.mp4"
AREA_THRESH = 0.12   # 12% 이상 → HIGH


def build_debris_mask(frame, bg_frame):
    diff = cv2.absdiff(frame, bg_frame)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, diff_mask = cv2.threshold(gray_diff, 30, 255, cv2.THRESH_BINARY)

    # 스크린(수직선) 영역 억제
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    screen_mask = (np.abs(sobelx) > 50).astype(np.uint8) * 255
    screen_mask = cv2.dilate(screen_mask, np.ones((3,15), np.uint8), iterations=2)

    mask = cv2.bitwise_and(diff_mask, cv2.bitwise_not(screen_mask))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=2)
    return mask


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    area   = width * height

    writer = cv2.VideoWriter(OUTPUT_PATH,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    print(f"Processing {width}x{height}, {total} frames...")

    bg_frame = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if bg_frame is None:
            bg_frame = frame.copy()

        mask = build_debris_mask(frame, bg_frame)
        coverage = mask.sum() / 255 / area
        label = "HIGH (many)" if coverage >= AREA_THRESH else "LOW  (few)"
        color = (0, 0, 220) if coverage >= AREA_THRESH else (0, 200, 50)

        vis = frame.copy()
        colored = np.zeros_like(frame)
        colored[mask > 0] = (0, 165, 255)
        vis = cv2.addWeighted(vis, 1.0, colored, 0.5, 0)

        cv2.rectangle(vis, (0, 0), (width, 70), (20, 20, 20), -1)
        cv2.putText(vis, f"DEBRIS: {label}", (15, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)
        cv2.putText(vis, f"Coverage: {coverage*100:.1f}%  (threshold: {AREA_THRESH*100:.0f}%)  [baseline - not ML]",
                    (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

        writer.write(vis)
        frame_idx += 1
        if frame_idx % 48 == 0:
            print(f"  [{frame_idx/total*100:.0f}%] coverage={coverage*100:.1f}% -> {label}")

        # 매우 느리게 배경 갱신 (이동하는 쓰레기만 감지)
        bg_frame = cv2.addWeighted(bg_frame, 0.99, frame, 0.01, 0)

    cap.release()
    writer.release()
    print(f"Done -> {OUTPUT_PATH}")
    print("\nNOTE: 정지된 부유물은 배경으로 흡수되어 누락됩니다.")
    print("      정확한 탐지는 python train.py 후 python inference.py 사용하세요.")


if __name__ == "__main__":
    main()
