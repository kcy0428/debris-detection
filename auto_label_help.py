"""
[선택사항] 사전학습 COCO 모델로 초기 자동 라벨링 후 수동 수정하는 워크플로우.
부유물이 물/쓰레기 등 COCO 클래스에 해당하지 않으므로,
이 스크립트는 배경 제거 기반으로 움직이는 영역을 후보로 표시합니다.

실행: python auto_label_help.py
결과: frames_for_labeling/ 폴더에 움직임 마스크 시각화 이미지 생성
"""
import cv2
import os
import numpy as np

VIDEO_PATH  = r"C:\Users\RTX\Desktop\제진기.mp4"
OUTPUT_DIR  = r"C:\Users\RTX\Desktop\debris_detection\frames_for_labeling"
INTERVAL    = 60  # N 프레임마다 1장 추출

cap = cv2.VideoCapture(VIDEO_PATH)
bg_sub = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=50,
                                             detectShadows=False)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

saved = 0
frame_idx = 0
os.makedirs(OUTPUT_DIR, exist_ok=True)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    fg_mask = bg_sub.apply(frame)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel, iterations=3)

    if frame_idx % INTERVAL == 0 and frame_idx > 30:  # 초반 안정화 후 저장
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        vis = frame.copy()
        for cnt in contours:
            if cv2.contourArea(cnt) < 500:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 165, 255), 2)
            cv2.drawContours(vis, [cnt], -1, (0, 200, 100), 1)

        fname = os.path.join(OUTPUT_DIR, f"motion_{frame_idx:06d}.jpg")
        cv2.imwrite(fname, vis)
        saved += 1

    frame_idx += 1

cap.release()
print(f"저장 완료: {saved}장 → {OUTPUT_DIR}")
print("이미지를 확인하고 labelImg 등으로 정확한 세그멘테이션 라벨을 작성하세요.")
