# Hailo-8L NPU 추론 — 라즈베리파이 5

**Hailo-8L NPU** (26 TOPS)를 탑재한 라즈베리파이 5에서 YOLOv8 기반 실시간 추론을 구현한 프로젝트입니다.
산업 현장 모니터링을 위한 두 가지 검출 시스템을 포함합니다.

---

## 프로젝트 구성

### 1. 부유물 검출 (`debris_detection/`)

제진기 수면 위 부유물을 **YOLOv8-seg** (인스턴스 세그멘테이션)으로 검출합니다.

- **모델**: `best.hef` — YOLOv8-seg, 1 클래스 (`debris`), Hailo-8L용 컴파일
- **입력**: `trash.mp4` (1280×720, H.264)
- **출력**: 세그멘테이션 마스크 오버레이 + 커버리지 게이지 (LOW / NORMAL / HIGH)
- **GUI**: `hailo_gui.py` — PyQt5, 재생/일시정지/정지/탐색, 신뢰도·임계값 슬라이더, mp4 저장

| 파일 | 설명 |
|------|------|
| `hailo_gui.py` | 메인 GUI 애플리케이션 |
| `pipeline_diagram.svg` | 상세 9단계 애니메이션 파이프라인 (텐서 이름·형태 포함) |
| `pipeline_simple.svg` | 간략 5블록 애니메이션 파이프라인 |

---

### 2. 레이크 파손 검출 (`rake_detection/`)

레이크(갈퀴)의 파손 여부를 **YOLOv8-det** (객체 검출)으로 판별합니다.

- **모델**: `rake_broken_best.hef` — YOLOv8-det, 2 클래스 (`rake` / `broken`), Hailo-8L용 컴파일
- **입력**: `rake.mp4` (1280×720, H.264)
- **출력**: 클래스별 바운딩박스 + 검출 수 배지
- **GUI**: `gui_app.py` — PyQt5, 부유물 검출과 동일한 컨트롤 구성

| 파일 | 설명 |
|------|------|
| `gui_app.py` | 메인 GUI 애플리케이션 |
| `pipeline_simple.svg` | 6개 출력 텐서를 보여주는 애니메이션 파이프라인 |

---

### 3. 발표 자료 (`presentation/`)

회사·학술 발표용 자료입니다.

| 파일 | 설명 |
|------|------|
| `presentation.html` | 9슬라이드 다크 테마 HTML (방향키 네비게이션) |
| `presentation.pptx` | 동일 내용의 PPTX (PowerPoint / LibreOffice 호환) |

**슬라이드 순서**: 표지 → 문제 정의 → 시스템 구조 → 두 모델 소개 → 모델 변환 → 추론 파이프라인 → GUI 시스템 → 결과 및 스택 → 향후 계획

---

### 4. 기술 문서 (`docs/`)

| 파일 | 설명 |
|------|------|
| `YOLOv8_Seg_to_Hailo8L_Guide.md` | 단계별 모델 변환 가이드: `.pt` → `.onnx` → `.hef` |
| `study.md` | 기술 학습 노트: DFL 디코딩, NMS, 마스크 디코딩, TAPPAS |

---

## 시스템 구조

```
라즈베리파이 5  (ARM Cortex-A76)
│
├── GStreamer / OpenCV   — 영상 디코딩 (H.264 → RGB 프레임)
│
├── PCIe ──────────────── Hailo-8L NPU (26 TOPS, INT8)
│   └── HailoRT API        InferVStreams, FormatType.FLOAT32
│
└── Python 후처리
    ├── DFL 디코딩          16 bins × 3 스트라이드 softmax
    ├── NMS                 IoU 임계값 0.45
    └── 마스크 디코딩        coef(N×32) @ proto(32×25600) → sigmoid → 리사이즈
```

**주요 사양**

| 항목 | 내용 |
|------|------|
| HailoRT | 4.20.0 |
| TAPPAS | 3.31.0 |
| 플랫폼 | 라즈베리파이 5, PCIe Gen 2 |
| Python | 3.11 / PyQt5 / OpenCV / NumPy |

---

## 모델 파일 안내 (저장소 미포함)

대용량 바이너리 파일은 `.gitignore`로 제외되어 있습니다. 별도로 다운로드하세요.

| 파일 | 크기 | 비고 |
|------|------|------|
| `debris_detection/best.hef` | 15 MB | YOLOv8-seg, Hailo-8L 컴파일 |
| `debris_detection/best.pt` | 6.6 MB | PyTorch 원본 가중치 |
| `rake_detection/rake_broken_best.hef` | 9.2 MB | YOLOv8-det, Hailo-8L 컴파일 |
| `rake_detection/rake_broken_best.pt` | 6.0 MB | PyTorch 원본 가중치 |
| `trash.mp4` | 41 MB | 부유물 검출 테스트 영상 |
| `rake.mp4` | 18 MB | 레이크 파손 검출 테스트 영상 |

### 모델 변환 방법 (x86 Ubuntu + Hailo DFC 환경)

```bash
# 1. PT → ONNX
yolo export model=best.pt format=onnx imgsz=640 opset=11

# 2. ONNX → HEF (Hailo Docker 내부)
hailomz compile \
  --onnx best.onnx \
  --hw-arch hailo8l \
  --calib-path calib_images/ \
  --classes 1 \
  --output-name best.hef
```

전체 변환 절차는 `docs/YOLOv8_Seg_to_Hailo8L_Guide.md`를 참고하세요.

---

## 실행 방법

```bash
# 부유물 검출 GUI
python3 debris_detection/hailo_gui.py

# 레이크 파손 검출 GUI
python3 rake_detection/gui_app.py
```

**의존성 설치**

```bash
pip install opencv-python numpy PyQt5 hailo-platform
```
