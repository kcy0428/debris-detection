# 부유물 탐지 모델 학습 파이프라인

YOLOv8n-seg 기반 Instance Segmentation 모델을 처음부터 학습시키는 전체 흐름을 정리합니다.

---

## 전체 흐름 요약

```
영상 → 프레임 추출 → Roboflow 업로드 → 라벨링 → Augmentation → 다운로드
→ train.py (전이학습) → inference.py (추론 + HIGH/LOW 판정)
```

---

## 1단계 — 영상에서 프레임 추출

### 목적
라벨링할 이미지를 영상에서 일정 간격으로 뽑아냅니다.  
매 프레임을 다 쓰면 중복이 너무 많으므로 **2초 간격**으로 추출합니다.

### 코드 (`extract_frames.py`)

```python
VIDEO_PATH    = r"C:\Users\RTX\Desktop\제진기.mp4"
OUTPUT_DIR    = r"D:\GitHub\debris_detection\frames_for_labeling"
INTERVAL_SEC  = 2   # 몇 초마다 프레임 하나를 저장할지
```

```
python extract_frames.py
```

- FPS를 읽어 `INTERVAL_SEC × FPS` 번째 프레임마다 저장
- 파일명: `frame_000048.jpg`, `frame_000096.jpg` ...
- 결과물은 `frames_for_labeling/` 폴더에 저장됨

> **팁**: 부유물 양이 다양한 구간(많은 장면 / 없는 장면)이 고루 포함되도록  
> `INTERVAL_SEC`를 조절하세요. 장면 변화가 적으면 간격을 늘려도 됩니다.

---

## 2단계 — Roboflow 업로드

1. [roboflow.com](https://roboflow.com) 로그인 후 **New Project** 클릭
2. Project Type: **Instance Segmentation** 선택
3. 프로젝트 이름 입력 (예: `dbrids`)
4. **Upload** 탭에서 `frames_for_labeling/` 폴더 전체를 드래그 & 드롭
5. 업로드 완료 후 **Finish Uploading** 클릭

> 라벨링 방법은 별도 영상을 참고하세요.

---

## 3단계 — Roboflow Augmentation 설정

라벨링 완료 후 **Generate** 탭에서 설정합니다.

### Preprocessing (전처리)
| 항목 | 권장값 | 설명 |
|---|---|---|
| Resize | 640×640 | YOLOv8 기본 입력 크기 |
| Auto-Orient | ON | EXIF 회전 자동 보정 |

### Augmentation (증강)
Roboflow에서 설정하는 증강은 데이터셋 크기를 늘려줍니다.  
아래는 부유물 탐지에 적합한 설정입니다.

| 항목 | 값 | 이유 |
|---|---|---|
| Flip (Horizontal) | ON | 좌우 대칭 장면 대응 |
| Flip (Vertical) | ON | 뒤집힌 영상 대응 |
| Rotation | ±15° | 카메라 각도 변화 |
| Brightness | -25% ~ +25% | 낮/밤, 조도 변화 |
| Blur | 최대 1.5px | 움직임 블러 대응 |
| Noise | 최대 2% | 노이즈 환경 강인성 |
| Saturation | -30% ~ +30% | 물 색깔 변화 대응 |

> **주의**: Roboflow 증강은 데이터셋 저장 시 이미지를 미리 생성합니다.  
> 나중에 `train.py`에서도 실시간 증강(`augment=True`)을 따로 합니다.  
> Roboflow에서는 **2~3배** 배율(multiplier)로 설정하면 충분합니다.

### Export
1. **Generate** 클릭 → 버전 생성
2. **Export Dataset** → Format: **YOLOv8** 선택
3. **download zip to computer** 클릭

---

## 4단계 — 작업 폴더로 데이터 가져오기

다운로드된 zip 파일을 프로젝트 폴더에 복사 후 압축 해제합니다.

```
debris_detection/
├── dbrids.v1i.yolov8/        ← 압축 해제 결과
│   ├── data.yaml
│   ├── train/
│   │   ├── images/           ← 학습 이미지
│   │   └── labels/           ← 세그멘테이션 라벨 (.txt)
│   ├── valid/                ← 없으면 train.py가 자동 생성
│   └── test/
```

### 라벨 파일 형식 (YOLO Segmentation)

각 `.txt` 파일은 이미지와 동일한 이름이며, 한 줄 = 객체 하나입니다.

```
0  0.51 0.70  0.52 0.71  0.53 0.72  0.54 0.73 ...
│  └─────────────────────────────────────────┘
│        폴리곤 꼭짓점 좌표 (x y 쌍, 정규화 0~1)
└── 클래스 ID (0 = debris)
```

> 이미지에 객체가 없는 프레임은 빈 `.txt` 파일로 저장됩니다.

### data.yaml 경로 수정

Roboflow가 생성한 `data.yaml`의 경로를 절대경로로 수정해야 합니다.

```yaml
# 수정 전 (상대경로 — 오류 발생 가능)
train: ../train/images

# 수정 후 (절대경로)
path: D:/GitHub/debris_detection/dbrids.v1i.yolov8
train: train/images
val: valid/images

nc: 1
names: ['debris']
```

---

## 5단계 — YOLOv8n-seg 전이학습

### 사전 준비

```bash
pip install ultralytics torch torchvision
```

`yolov8n-seg.pt` (pretrained 가중치)가 없으면 실행 시 자동 다운로드됩니다.

### 실행

```bash
python train.py
```

### 주요 설정 (`train.py`)

```python
DATASET_DIR = Path(r"D:\GitHub\debris_detection\dbrids.v1i.yolov8")
model = YOLO("yolov8n-seg.pt")   # pretrained backbone 사용

model.train(
    data=str(DATA_YAML),
    epochs=300,          # 최대 epoch (조기종료로 실제론 더 적게 돌 수 있음)
    imgsz=640,           # 입력 해상도
    batch=8,             # GPU VRAM에 맞게 조절 (12GB → 8 권장)
    device=0,            # GPU 0번 사용

    # 실시간 증강
    degrees=15,          # 회전
    flipud=0.3,          # 상하 반전 확률
    fliplr=0.5,          # 좌우 반전 확률
    mosaic=0.8,          # 모자이크 증강
    mixup=0.1,           # 이미지 혼합
    hsv_s=0.5,           # 채도 변화
    hsv_v=0.3,           # 명도 변화
    scale=0.4,           # 스케일 변화
)
```

### 조기종료 (LRFlatEarlyStopper)

학습률(LR)이 `1e-7` 이하로 10 epoch 연속 변화 없으면 자동 종료됩니다.  
300 epoch 전에 수렴하면 일찍 멈춥니다.

### 학습 결과

```
runs/
└── debris_seg_v2/
    ├── weights/
    │   ├── best.pt    ← 검증 손실 최소 시점의 가중치 (추론에 사용)
    │   └── last.pt    ← 마지막 epoch 가중치
    ├── results.csv    ← epoch별 loss / mAP 기록
    └── results.png    ← 학습 곡선 그래프
```

이번 학습 최종 성능:

| 지표 | 값 |
|---|---|
| mAP50 (Mask) | 0.994 |
| mAP50-95 (Mask) | 0.707 |
| Precision | 0.971 |
| Recall | 0.988 |

---

## 6단계 — 추론 (inference.py)

```bash
python inference.py
```

### 동작 방식

1. 영상을 프레임 단위로 읽음
2. YOLOv8n-seg로 부유물 Instance Segmentation 수행
3. 모든 탐지 객체의 마스크를 합산 → 전체 마스크 픽셀 수 계산
4. `coverage = 마스크 픽셀 수 / 전체 프레임 픽셀 수`
5. `coverage ≥ 40%` → **HIGH** (빨간색), `< 40%` → **LOW** (초록색)
6. 결과 영상 저장

### 주요 설정

```python
VIDEO_PATH  = r"C:\Users\RTX\Desktop\제진기.mp4"   # 분석할 영상
MODEL_PATH  = r"D:\GitHub\debris_detection\runs\debris_seg_v2-2\weights\best.pt"
OUTPUT_PATH = r"D:\GitHub\debris_detection\output_result.mp4"
CONF_THRESH = 0.3    # 신뢰도 임계값 (낮추면 더 많이 탐지, 오탐 가능성 증가)
AREA_THRESH = 0.40   # 40% 이상 → HIGH
```

### 출력 영상 구성

```
┌─────────────────────────────────────────────┐
│ DEBRIS: HIGH (many)                         │  ← 판정 결과 (빨강/초록)
│ Coverage: 52.3%  | Objects: 7 | FPS: 18.4  │  ← 상세 수치
├─────────────────────────────────────────────┤
│                                             │
│   [원본 영상 + 주황색 마스크 오버레이]        │
│   [bbox + confidence score]                 │
│                                             │
└─────────────────────────────────────────────┘
```

---

## 파일 구조 전체 요약

```
debris_detection/
├── extract_frames.py          # STEP 1: 영상 → 프레임 추출
├── train.py                   # STEP 5: YOLOv8n-seg 전이학습
├── inference.py               # STEP 6: 추론 + HIGH/LOW 판정
│
├── dbrids.v1i.yolov8/         # Roboflow에서 다운로드한 데이터셋
│   ├── data.yaml
│   ├── train/images/ & labels/
│   └── valid/images/ & labels/
│
├── yolov8n-seg.pt             # pretrained 가중치 (전이학습 시작점)
│
└── runs/
    └── debris_seg_v2-2/
        └── weights/
            └── best.pt        # 최종 학습된 모델
```
