# 레이크 파손 검출 — YOLOv8-det on Hailo-8L

레이크(갈퀴)의 정상 여부를 객체 검출로 판별합니다.

## 파일 구성

| 파일 | 설명 |
|------|------|
| `gui_app.py` | PyQt5 GUI 메인 애플리케이션 |
| `pipeline_simple.svg` | 6개 출력 텐서를 보여주는 애니메이션 파이프라인 |

## 모델 정보: rake_broken_best.hef

| 항목 | 내용 |
|------|------|
| 아키텍처 | YOLOv8-det |
| 클래스 수 | 2 (`rake`, `broken`) |
| 입력 크기 | 640 × 640 × 3 (RGB) |
| 타겟 하드웨어 | Hailo-8L (26 TOPS) |
| 양자화 | INT8 (Hailo DFC) |

## 주요 출력 텐서

| 텐서 이름 | 형태 | 역할 |
|-----------|------|------|
| `rake_broken/conv41` | 80×80×64 | 바운딩박스 raw (DFL), 스트라이드 8 |
| `rake_broken/conv52` | 40×40×64 | 바운딩박스 raw (DFL), 스트라이드 16 |
| `rake_broken/conv62` | 20×20×64 | 바운딩박스 raw (DFL), 스트라이드 32 |
| `rake_broken/conv42` | 80×80×2 | 클래스 로짓 (2클래스), 스트라이드 8 |
| `rake_broken/conv53` | 40×40×2 | 클래스 로짓 (2클래스), 스트라이드 16 |
| `rake_broken/conv63` | 20×20×2 | 클래스 로짓 (2클래스), 스트라이드 32 |

## 추론 파이프라인

```
rake.mp4
  → OpenCV 프레임 읽기
  → 레터박스 리사이즈 (1280×720 → 640×640, 패딩 114)
  → HailoRT InferVStreams (PCIe → Hailo-8L NPU)
  → DFL 디코딩 (3 스트라이드 × 8400 앵커)
  → 클래스별 NMS (IoU 0.45)
  → PyQt5 화면 출력
```

## GUI 기능

- 바운딩박스 오버레이 (클래스 라벨 + 신뢰도 점수)
- 클래스별 검출 수 배지: `rake` (초록) / `broken` (빨강)
- 재생 / 일시정지 / 정지 / 탐색 슬라이더
- 재생 속도 조절 (0.25× – 2×)
- 신뢰도 임계값 슬라이더
- 결과 mp4 저장 옵션

## 실행

```bash
python3 gui_app.py
```

`rake_broken_best.hef`와 `rake.mp4`를 같은 디렉토리에 두거나, GUI의 "Open Video..." 버튼으로 영상을 선택합니다.
