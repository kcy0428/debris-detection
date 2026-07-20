# YOLOv8-seg → Hailo-8L 변환 가이드

## 프로젝트 개요

| 항목 | 내용 |
|------|------|
| 모델 | YOLOv8n-seg (depth=0.33, width=0.25) |
| 학습 입력 크기 | **640×640** |
| 클래스 | 1개 (`debris` — 제진기 수면 위 부유물) |
| 파라미터 수 | 3,258,259 |
| 타겟 HW | Raspberry Pi 5 + **Hailo-8L** (HAILO8L 아키텍처) |
| HailoRT 버전 | 4.20.0 |
| DFC 버전 | 3.34.0 |
| 추론 성능 | **~98 FPS** (Hailo-8L) |

---

## 1. 변환 파이프라인 전체 흐름

```
best.pt  →  best.onnx  →  best.har  →  best_quantized.har  →  best.hef
 (PyTorch)   (ONNX)      (Hailo IR)   (양자화 완료)           (Hailo 실행파일)
```

### Step 1: PT → ONNX

```bash
# 가상환경 활성화
source hailo_env/bin/activate

# ultralytics 이용 ONNX 변환
python3 -c "
from ultralytics import YOLO
model = YOLO('best.pt')
model.export(format='onnx', opset=11, simplify=True, imgsz=640)
"
```

- **opset=11** : Hailo DFC 3.34.0 호환 권장 값
- **imgsz=640** : 학습 시 사용한 입력 크기와 동일하게 지정
- 출력 파일: `best.onnx` (약 13MB)

### Step 2: ONNX → HAR (파싱)

```bash
hailo parser onnx best.onnx \
  --hw-arch hailo8l \
  --net-name best \
  --end-node-names \
    /model.22/cv2.0/cv2.0.2/Conv \
    /model.22/cv2.1/cv2.1.2/Conv \
    /model.22/cv2.2/cv2.2.2/Conv \
    /model.22/cv3.0/cv3.0.2/Conv \
    /model.22/cv3.1/cv3.1.2/Conv \
    /model.22/cv3.2/cv3.2.2/Conv \
    /model.22/cv4.0/cv4.0.2/Conv \
    /model.22/cv4.1/cv4.1.2/Conv \
    /model.22/cv4.2/cv4.2.2/Conv \
    /model.22/proto/cv3/act/Mul
```

**핵심 포인트:**
- `--hw-arch hailo8l` : 반드시 **hailo8l** (소문자 L). `hailo8`과 혼동 주의.
- `--end-node-names` : YOLOv8의 DFL/Reshape/Concat 후처리는 Hailo-8L에서 매핑 불가.
  각 스케일별 Conv 출력(10개)으로 잘라서 후처리를 CPU에서 수행.

**10개 출력 텐서 구조:**

| 출력 이름 | 형상 | 역할 |
|-----------|------|------|
| `best/conv44` | 80×80×64 | Bbox DFL (stride 8) |
| `best/conv60` | 40×40×64 | Bbox DFL (stride 16) |
| `best/conv73` | 20×20×64 | Bbox DFL (stride 32) |
| `best/conv45` | 80×80×1 | Class logit (stride 8) |
| `best/conv61` | 40×40×1 | Class logit (stride 16) |
| `best/conv74` | 20×20×1 | Class logit (stride 32) |
| `best/conv46` | 80×80×32 | Mask coeff (stride 8) |
| `best/conv62` | 40×40×32 | Mask coeff (stride 16) |
| `best/conv75` | 20×20×32 | Mask coeff (stride 32) |
| `best/conv48` | 160×160×32 | Proto masks |

### Step 3: 양자화 (Optimize)

```python
from hailo_sdk_client import ClientRunner
import numpy as np
from PIL import Image
import glob

runner = ClientRunner(har='best.har', hw_arch='hailo8l')

# 보정 이미지 로드 (50~200장 권장)
image_files = sorted(glob.glob('calib_images/*.jpg'))
calib_data = []
for img_path in image_files[:100]:
    img = Image.open(img_path).convert('RGB').resize((640, 640))
    calib_data.append(np.array(img, dtype=np.float32))
calib_dataset = np.array(calib_data)

# .alls 스크립트 로드 후 양자화
runner.load_model_script('optimize.alls')
runner.optimize(calib_dataset)
runner.save_har('best_quantized.har')
```

**optimize.alls 내용:**
```
normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])
model_optimization_flavor(optimization_level=2, compression_level=0)
```

### Step 4: 컴파일 (HEF 생성)

```python
runner = ClientRunner(har='best_quantized.har', hw_arch='hailo8l')
runner.load_model_script('compile.alls')
hef = runner.compile()
with open('best.hef', 'wb') as f:
    f.write(hef)
```

**compile.alls 내용:**
```
performance_param(compiler_optimization_level=max)
```

- Hailo-8L에서는 **멀티 컨텍스트**(3~4개)로 자동 파티셔닝됨
- 컴파일 시간: 약 30~40분 (CPU 기준)

---

## 2. 후처리 (CPU에서 수행)

HEF 출력은 10개의 raw 텐서이므로, 아래 후처리를 CPU에서 수행해야 합니다:

```python
def decode_yolov8_seg(outputs, conf_thresh, ...):
    # 1. Per-scale confidence → flatten & concat → sigmoid
    cls8  = outputs["best/conv45"][0].reshape(-1, 1)   # (6400,1)
    cls16 = outputs["best/conv61"][0].reshape(-1, 1)   # (1600,1)
    cls32 = outputs["best/conv74"][0].reshape(-1, 1)   # (400,1)
    conf  = sigmoid(np.concatenate([cls8, cls16, cls32]))  # (8400,1)

    # 2. Per-scale mask coefficients → flatten & concat
    coef8  = outputs["best/conv46"][0].reshape(-1, 32)  # (6400,32)
    coef16 = outputs["best/conv62"][0].reshape(-1, 32)  # (1600,32)
    coef32 = outputs["best/conv75"][0].reshape(-1, 32)  # (400,32)
    coef   = np.concatenate([coef8, coef16, coef32])    # (8400,32)

    # 3. Bbox DFL decode (softmax → weighted sum → dist2bbox)
    reg8  = outputs["best/conv44"][0]   # (80,80,64)
    reg16 = outputs["best/conv60"][0]   # (40,40,64)
    reg32 = outputs["best/conv73"][0]   # (20,20,64)
    boxes = decode_dfl_boxes(reg8, reg16, reg32)  # (8400,4)

    # 4. Proto masks
    proto = outputs["best/conv48"][0]   # (160,160,32)

    # 5. NMS → mask 생성
    ...
```

**OutputVStreamParams 설정:**
```python
out_params = OutputVStreamParams.make_from_network_group(
    net, quantized=False, format_type=FormatType.FLOAT32)
```
- `quantized=False` + `FLOAT32` : HailoRT가 역양자화한 실제 값을 반환
- 이전 `UINT8` + `/255.0` 방식은 per-scale 출력에서 부정확함

---

## 3. FAQ (자주 묻는 질문)

### Q1. 라파(Raspberry Pi)에서 전이학습은 224×224 영상으로 한 건가요?

**아닙니다.** 이 모델은 **640×640** 해상도로 학습되었습니다.

- 베이스라인 모델: **YOLOv8n-seg** (Ultralytics 공식 pretrained weights)
- YOLOv8n-seg는 COCO 데이터셋(80 클래스)으로 사전학습된 모델
- 이 사전학습 모델을 **커스텀 데이터셋**(제진기 부유물, 1 클래스)으로 **전이학습(fine-tuning)** 한 것
- 학습 입력 크기는 YOLOv8 기본값인 **640×640**
- 224×224는 ImageNet 분류 모델(ResNet, VGG 등)의 기본 입력 크기이며, YOLO 계열과는 무관

### Q2. baseline 모델을 다른 것을 사용한 건가요?

**아닙니다.** 표준 **YOLOv8n-seg**를 그대로 사용했습니다.

| 항목 | 값 |
|------|-----|
| 아키텍처 | YOLOv8n-seg (nano 버전) |
| yaml 원본 | `yolov8n-seg.yaml` |
| depth_multiple | 0.33 (레이어 깊이 축소) |
| width_multiple | 0.25 (채널 수 축소) |
| backbone | CSPDarknet (C2f 블록) |
| neck | PANet (FPN + PAN) |
| head | Segment head (Detect + Proto) |

- `n`(nano)은 YOLOv8 계열 중 **가장 작은 모델**로, 엣지 디바이스에 최적
- `s`, `m`, `l`, `x` 등 더 큰 모델도 있으나 Hailo-8L 리소스 제한으로 `n` 사용
- 별도 아키텍처 수정이나 커스텀 backbone 없이 공식 구조 그대로 사용

### Q3. 왜 HEF 출력이 10개인가요? 원래 YOLOv8은 2개 출력 아닌가요?

YOLOv8-seg의 원래 ONNX 출력은 2개입니다:
- `output0`: (1, 37, 8400) — bbox + class + mask coefficients
- `output1`: (1, 32, 160, 160) — proto masks

하지만 **Hailo-8L**에서는 후처리(DFL decode, Reshape, Concat)를 가속기에서 매핑할 수 없어,
각 스케일(80×80, 40×40, 20×20)의 **Conv 출력을 그대로** 내보내고 **후처리를 CPU에서** 합니다.

### Q4. activation1 출력이 전부 0으로 나오는 문제는 왜 발생하나요?

이전 변환에서 발생한 이 문제의 주요 원인:

1. **보정 이미지 미사용** (`--use-random-calib-set`): 양자화 시 실제 데이터 분포를 모르면
   activation 범위가 잘못 설정되어 0으로 클리핑됨
2. **DFC/HailoRT 버전 불일치**: 호환되지 않는 버전 조합
3. **출력 포맷 문제**: UINT8로 받으면 역양자화가 정확하지 않을 수 있음

**해결책:**
- 반드시 **실제 보정 이미지 50~200장** 사용
- 출력을 `FLOAT32`로 받기 (`quantized=False, format_type=FormatType.FLOAT32`)
- per-scale 출력으로 분리하여 후처리

### Q5. Hailo-8과 Hailo-8L의 차이는?

| 항목 | Hailo-8 | Hailo-8L |
|------|---------|----------|
| TOPS | 26 | 13 |
| 아키텍처 플래그 | `hailo8` | `hailo8l` |
| 클러스터 수 | 8 | 4 (cluster 0,1,4,5만 사용) |
| 용도 | 데스크탑/서버 엣지 | RPi5 등 저전력 엣지 |

**반드시 `--hw-arch hailo8l`로 컴파일해야 합니다.** `hailo8`로 컴파일하면 RPi5에서 실행 불가.

### Q6. 보정 이미지는 어떻게 준비하나요?

- 학습에 사용한 이미지 중 **50~200장**을 640×640으로 리사이즈
- 또는 실제 운용 환경의 영상에서 프레임 추출:
  ```bash
  ffmpeg -i video.mp4 -vf 'select=not(mod(n\,30)),scale=640:640' \
         -vsync vfr -q:v 2 calib_images/frame_%04d.jpg
  ```
- 다양한 조건(주간/야간, 부유물 유/무)을 포함하면 양자화 품질 향상

### Q7. 컴파일 시 "No valid partition found" 에러가 나옵니다.

Hailo-8L의 리소스가 부족하여 모델을 매핑할 수 없다는 의미입니다.

**해결 방법:**
1. `--end-node-names`로 모델을 더 많이 잘라서 후처리를 CPU로 이관
2. `performance_param(compiler_optimization_level=2)` (max 대신 2)
3. 더 작은 모델 사용 (예: 입력을 320×320으로 축소)

---

## 4. 파일 구조

```
/home/linux/hailo_convert/          (WSL2 작업 디렉토리)
├── best.pt                         # 원본 PyTorch 모델
├── best.onnx                       # ONNX 변환 결과
├── best.har                        # 파싱된 Hailo IR
├── best_quantized.har              # 양자화 완료
├── best_compiled.har               # 컴파일 완료 (디버깅용)
├── best.hef                        # 최종 Hailo 실행파일
├── optimize.alls                   # 양자화 스크립트
├── compile.alls                    # 컴파일 스크립트
├── calib_images/                   # 보정 이미지 (132장)
└── hailo_env/                      # Python 가상환경 (DFC 설치)

/home/pi/hailo-rpi5-examples/chan/  (Raspberry Pi 작업 디렉토리)
├── best.hef                        # 배포된 HEF 파일
├── best.pt                         # 원본 모델 (참고용)
├── hailo_gui.py                    # GUI 추론 앱
├── trash.mp4                       # 테스트 영상
└── calib_images/                   # 보정용 추출 프레임
```

---

## 5. 환경 재구성 시 필요한 패키지

```bash
# WSL2에서 가상환경 생성
python3 -m venv hailo_env
source hailo_env/bin/activate

# Hailo DFC 설치
pip install hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl

# 추가 패키지
pip install ultralytics "numpy<2"
```

> **주의:** ultralytics가 numpy 2.x를 설치하면 DFC와 충돌합니다.
> 반드시 `pip install "numpy<2"`로 다운그레이드하세요.
