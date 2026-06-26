# 라벨링 가이드 — 제진기 부유물 탐지

## 도구 설치 (권장: labelme)
```
pip install labelme
labelme
```
> 또는 Roboflow (웹 기반, 쉬움): https://roboflow.com

---

## 클래스
| ID | 이름 | 대상 |
|----|------|------|
| 0  | debris | 모든 부유물 (나뭇가지, 페트병, 비닐, 낙엽 등) |

하나의 클래스로 통합해 면적 기반으로 많음/적음을 판정합니다.

---

## 어노테이션 방법

### YOLOv8n-seg 사용 시 (폴리곤)
- **폴리곤(Polygon)** 으로 부유물 외곽선을 따라 라벨링
- 물 위에 떠 있는 쓰레기와 스크린에 걸린 쓰레기 모두 포함
- 물, 스크린 망, 벽, 바닥은 라벨 제외

### YOLOv8n 사용 시 (바운딩박스, 더 간단)
- 각 부유물 덩어리에 직사각형 박스
- 겹쳐있으면 전체를 하나의 큰 박스로

---

## 데이터 분배 (82장 기준)
- **train**: 66장 → `dataset/images/train/` + `dataset/labels/train/`
- **val**: 16장 → `dataset/images/val/` + `dataset/labels/val/`

많음 / 적음 비율이 5:5 ~ 6:4 정도로 균형 맞추기

---

## YOLO 라벨 형식 (.txt)
```
# 세그멘테이션: 클래스_id x1 y1 x2 y2 x3 y3 ... (정규화 0~1)
0 0.32 0.45 0.40 0.38 0.55 0.42 0.60 0.55 0.45 0.60

# 탐지: 클래스_id cx cy w h (정규화 0~1)
0 0.50 0.60 0.30 0.25
```

---

## labelme → YOLO 변환
```
pip install labelme2yolo
labelme2yolo --json_dir frames_for_labeling/ --val_size 0.2 --output_format polygon
```
