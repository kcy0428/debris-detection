"""
영상에서 라벨링용 프레임을 추출합니다.
실행: python extract_frames.py
"""
import cv2
import os

VIDEO_PATH = r"C:\Users\RTX\Desktop\제진기.mp4"
OUTPUT_DIR = r"C:\Users\RTX\Desktop\debris_detection\frames_for_labeling"
INTERVAL_SEC = 2  # 몇 초마다 프레임 추출할지

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total_frames / fps

print(f"영상 정보: {fps:.1f}fps, {total_frames}프레임, {duration:.1f}초")
print(f"{INTERVAL_SEC}초 간격으로 프레임 추출 중...")

frame_interval = int(fps * INTERVAL_SEC)
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if pos % frame_interval == 0:
        filename = os.path.join(OUTPUT_DIR, f"frame_{pos:06d}.jpg")
        cv2.imwrite(filename, frame)
        saved += 1

cap.release()
print(f"완료: {saved}장 저장됨 → {OUTPUT_DIR}")
print("\n[다음 단계] 추출된 프레임을 라벨링 도구로 어노테이션 하세요.")
print("  추천 도구: labelImg (pip install labelImg)")
print("  또는 온라인: https://roboflow.com")
print("  클래스: 0=debris (부유물)")
print("  포맷: YOLO Segmentation (.txt)")
