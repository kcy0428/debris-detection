# 부유물 검출 — YOLOv8-seg on Hailo-8L

제진기 수면 위 부유물을 인스턴스 세그멘테이션으로 검출하고 표면 커버리지(%)를 측정합니다.

## 파일 구성

| 파일 | 설명 |
|------|------|
| `hailo_gui.py` | PyQt5 GUI 메인 애플리케이션 |
| `pipeline_diagram.svg` | 상세 9단계 애니메이션 파이프라인 (텐서 이름·형태 포함) |
| `pipeline_simple.svg` | 간략 5블록 애니메이션 파이프라인 |

## 모델 정보: best.hef

| 항목 | 내용 |
|------|------|
| 아키텍처 | YOLOv8-seg |
| 클래스 수 | 1 (`debris`) |
| 입력 크기 | 640 × 640 × 3 (RGB) |
| 타겟 하드웨어 | Hailo-8L (26 TOPS) |
| 양자화 | INT8 (Hailo DFC) |

## 주요 출력 텐서

| 텐서 이름 | 형태 | 역할 |
|-----------|------|------|
| `best/conv44` | 80×80×64 | 바운딩박스 raw (DFL), 스트라이드 8 |
| `best/conv60` | 40×40×64 | 바운딩박스 raw (DFL), 스트라이드 16 |
| `best/conv73` | 20×20×64 | 바운딩박스 raw (DFL), 스트라이드 32 |
| `best/conv45` | 80×80×1 | 클래스 로짓, 스트라이드 8 |
| `best/conv61` | 40×40×1 | 클래스 로짓, 스트라이드 16 |
| `best/conv74` | 20×20×1 | 클래스 로짓, 스트라이드 32 |
| `best/conv48` | 160×160×32 | 프로토타입 마스크 |
| `best/concat15` | 1×8400×32 | 마스크 계수 |

## 커버리지 분류 기준

| 등급 | 조건 |
|------|------|
| LOW | 커버리지 < NORMAL 임계값 (기본값 5%) |
| NORMAL | NORMAL 임계값 ≤ 커버리지 < HIGH 임계값 (기본값 15%) |
| HIGH | 커버리지 ≥ HIGH 임계값 |

## 추론 파이프라인

```
trash.mp4
  → OpenCV 프레임 읽기
  → 레터박스 리사이즈 (1280×720 → 640×640, 패딩 114)
  → HailoRT InferVStreams (PCIe → Hailo-8L NPU)
  → DFL 디코딩 (3 스트라이드 × 8400 앵커)
  → NMS (IoU 0.45)
  → 마스크 디코딩 (coef @ proto → sigmoid → 리사이즈)
  → PyQt5 화면 출력
```

## GUI 기능

- 재생 / 일시정지 / 정지 / 탐색 슬라이더
- 재생 속도 조절 (0.25× – 2×)
- 신뢰도 임계값 슬라이더
- NORMAL / HIGH 커버리지 임계값 슬라이더
- 결과 mp4 저장 옵션

## 실행

```bash
python3 hailo_gui.py
```

`best.hef`와 `trash.mp4`를 같은 디렉토리에 두거나, GUI의 "Open Video..." 버튼으로 영상을 선택합니다.
