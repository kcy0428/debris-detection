# YOLOv8n-seg → Hailo-8L HEF 변환 스터디 노트

이 문서는 `best.onnx`(YOLOv8n-seg, 1클래스 "debris", 640x640)를 Hailo-8L용 `best.hef`로 변환하면서
실제로 겪은 문제와 해결 과정을 정리한 학습 자료입니다.

---

## 1. 전체 파이프라인 개요

Hailo Dataflow Compiler(DFC)는 ONNX 모델을 엣지 NPU(Hailo-8/8L)에서 돌아가는 바이너리로
변환하기 위해 3단계를 거칩니다.

```
best.onnx  --[parser]-->  best.har  --[optimize]-->  best_quantized.har  --[compiler]-->  best.hef
   (float32)              (파싱된 그래프,           (INT8 양자화된 그래프)      (칩에서 실행되는
                            아직 float)                                          바이너리)
```

- **HAR (Hailo Archive)**: 실제로는 tar 아카이브. `.hn`(그래프 구조 JSON), `.npz`(가중치),
  메타데이터 파일들을 묶은 것. 각 단계마다 상태가 다른 HAR가 나온다 (native → quantized → compiled).
- **parser**: ONNX 그래프를 Hailo가 이해하는 레이어 그래프(HN)로 번역.
- **optimize**: 캘리브레이션 데이터로 각 레이어의 activation 분포를 측정해 FP32 → INT8 양자화 파라미터를 계산.
- **compiler**: 양자화된 그래프를 실제 칩의 하드웨어 자원(MAC, SRAM, context)에 매핑하고 바이너리(HEF)를 생성.

명령어:
```bash
hailo parser onnx best.onnx --hw-arch hailo8l -y
hailo optimize best.har --hw-arch hailo8l --use-random-calib-set --model-script norm.alls
hailo compiler best_quantized.har --hw-arch hailo8l --model-script compile.alls
```

---

## 2. 환경 문제: glibc 비호환성

### 증상
```
tensorflow.python.framework.errors_impl.NotFoundError:
/lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.34' not found
(required by .../hailo_sdk_client/emulator/emulator/lib/HSim.so)
```

### 원인
- DFC 3.34.0에 포함된 네이티브 바이너리(`HSim.so` 등)가 **glibc 2.34 이상**을 요구.
- WSL Ubuntu 20.04(focal)는 glibc **2.31**까지만 제공 (apt 저장소 자체가 2.31이 최신).
- glibc는 OS 커널 수준 라이브러리라 pip/venv로는 해결 불가 (파이썬 패키지 문제가 아님).
- `hailo --version` 같은 가벼운 명령은 통과했지만, `ClientRunner` 초기화가 필요한
  `parser`/`optimize`/`compiler`는 전부 이 시점에 죽었다. → **버전 체크만으로는 호환성을 확신할 수 없다**는 교훈.

### 해결
같은 머신에 이미 떠 있던 **Ubuntu-24.04 WSL 배포판(glibc 2.39)**을 찾아서 거기에 별도로
Python venv + DFC를 새로 설치. WSL2는 배포판마다 독립된 파일시스템을 가지므로,
두 배포판 사이에 파일을 옮기려면 둘 다 마운트하는 `/mnt/c`(Windows C 드라이브)를 다리로 사용했다.

```bash
# Ubuntu-20.04 안에서 Windows 쪽 임시 폴더로 복사
cp best.onnx /mnt/c/Users/Public/hailo_transfer/

# Ubuntu-24.04에서 그 폴더를 읽어서 자기 홈으로 복사
wsl.exe -d Ubuntu-24.04 -- bash -c "cp /mnt/c/Users/Public/hailo_transfer/best.onnx ~/"
```

체크섬(`sha256sum`)으로 전송 무결성을 확인하는 습관도 중요.

### 곁가지 문제: venv에 pip이 없었음
`python3 -m venv`로 만든 가상환경에 `pip` 실행 파일이 없어서, `pip install ...`을 치면
**활성화된 venv를 무시하고 시스템 pip(구버전, 다른 파이썬 버전)**이 조용히 실행되는 함정이 있었다.
- 증상: `pip --version`이 venv 밖의 `/usr/lib/python3/dist-packages/pip`을 가리킴.
- 원인: PATH에 venv/bin이 먼저 있어도, 그 안에 `pip`이라는 이름의 파일 자체가 없으면
  셸이 다음 PATH 항목(`/usr/bin/pip`)을 찾아버린다.
- 해결: `python3 -m ensurepip --upgrade`로 venv 안에 pip을 부트스트랩하고,
  이후로는 항상 `python3 -m pip ...` 형태로 실행 (venv의 python이 확실히 쓰이므로 안전).

---

## 3. Parser 단계: end node를 왜, 어떻게 고르는가

### YOLOv8-seg ONNX export의 구조
Ultralytics가 export하는 ONNX는 후처리(박스 디코딩, NMS)까지 그래프 안에 포함되어 있다.
최종 출력은 `output0 [1,37,8400]`(박스+클래스+마스크계수 합친 것), `output1 [1,32,160,160]`(마스크 proto)
같은 식으로 이미 "다 합쳐진" 형태다.

### 왜 그대로 안 쓰는가
Hailo NPU는 고정된 하드웨어 자원(MAC 연산기, SRAM, context 수)을 가진 dataflow 아키텍처라서,
그래프의 모든 연산이 칩에 매핑 가능한 것은 아니다. 특히:
- NMS(비최대억제)는 정적 dataflow 하드웨어에 근본적으로 안 맞는 연산 (동적 개수의 박스를 다룸).
- 박스 디코딩(anchor 계산, softmax integral 등)도 무리하게 넣으면 자원을 많이 먹는다.

그래서 표준 워크플로우는: **파서가 후처리 직전의 "raw" 텐서에서 그래프를 자르고**,
NMS/디코딩/마스크 조립은 호스트(라즈베리파이) 쪽 소프트웨어에서 수행한다.

### DFC의 자동 추천이 항상 최선은 아니다
`hailo parser onnx best.onnx --hw-arch hailo8l -y`를 실행하면 DFC가 알아서
"이 지점에서 자르는 게 좋겠다"고 추천해준다 (`Simplified ONNX model for a parsing retry attempt`).
이번 모델에서는:
```
추천 end node: /model.22/dfl/Reshape, /model.22/Sigmoid,
              /model.22/proto/cv3/act/Mul, /model.22/Concat_2
```
파싱 자체는 성공했지만, **컴파일 단계에서 실패**했다 (`Agent infeasible`, 아래 4장 참고).
즉 "파싱이 성공했다"는 "컴파일도 성공한다"는 뜻이 아니다 — 최종 목표(HEF 생성)까지
가봐야 진짜 검증이 끝난 것.

### 해결: end node를 수동으로 더 앞에서 자르기
YOLOv8 detection head 구조(`/model.22/cv2.{0,1,2}/...`)를 보면 스케일별로 독립된 conv가 있고,
그 뒤에 3개 스케일을 concat한 다음 DFL reshape(depth_to_space로 구현됨)을 한다.
**concat+reshape 대신, concat 이전의 원본 conv 출력**을 end node로 지정했다.

```bash
hailo parser onnx best.onnx --hw-arch hailo8l --net-name best -y \
  --end-node-names \
    /model.22/cv2.0/cv2.0.2/Conv \
    /model.22/cv2.1/cv2.1.2/Conv \
    /model.22/cv2.2/cv2.2.2/Conv \
    /model.22/Sigmoid \
    /model.22/proto/cv3/act/Mul \
    /model.22/Concat_2
```

`--end-node-names`는 ONNX 노드 이름(`/model.22/...`)을 받는다. 이 이름들은
`onnx.load()`로 그래프를 읽어서 `node.name`을 순회하며 찾았다 (아래 5장 참고).

### 결과 HN의 최종 6개 출력
| 레이어(HN) | shape | 원본 ONNX 노드 | 의미 |
|---|---|---|---|
| conv44 | [80,80,64] | cv2.0.2/Conv | 박스 회귀, stride 8 |
| conv60 | [40,40,64] | cv2.1.2/Conv | 박스 회귀, stride 16 |
| conv73 | [20,20,64] | cv2.2.2/Conv | 박스 회귀, stride 32 |
| activation1 | [1,8400,1] | Sigmoid | 클래스 점수 (1클래스, sigmoid 적용됨) |
| conv48 | [160,160,32] | proto/cv3/act/Mul | 마스크 proto |
| concat15 | [1,8400,32] | Concat_2 | 마스크 계수 |

64채널 = 4(박스 side: l,t,r,b) × 16(DFL bin 개수). 라즈베리파이 쪽에서 DFL softmax+integral
디코딩, stride별 좌표 복원, NMS, 마스크 조립(proto × coefficient)을 직접 구현해야 한다.

---

## 4. Compiler 단계: "Agent infeasible" / resource allocation

### 증상
```
No successful assignments: concat14 errors: Agent infeasible
depth_to_space1_defuse_reshape_f_to_hxw_transposed errors: Agent infeasible
```
→ (end node 수정 후에도 한 번 더) `No valid partition found`

### 개념: context와 resource allocation
Hailo 칩은 몇 개의 "cluster"로 나뉘어 있고, 각 cluster는 한정된 MAC/SRAM을 가진다.
큰 모델은 한 번에(single context) 칩에 다 안 올라갈 수 있어서, 컴파일러가 그래프를
여러 **context**(순차적으로 로드되는 실행 단위)로 쪼갠다. "Agent infeasible"은
"이 레이어를 (어떤 context로 쪼개더라도) 물리적으로 이 칩에 배치할 방법이 없다"는 뜻 —
단순히 자원 예산 조정으로 해결되는 문제가 아니라 **그래프 구조 자체를 바꿔야 하는 신호**였다.

### 첫 번째 시도(실패): 최적화 레벨 올리기
```
[warning] Reducing optimization level to 0 ... because there's no available GPU
```
이 경고를 보고 "GPU가 없어서 압축이 꺼졌고, 그래서 모델이 커서 안 들어가는구나"라고 추측하여
model script에 다음을 추가해봤다:
```
model_optimization_flavor(optimization_level=1, compression_level=1)
```
결과: `Reducing compression ratio to 0 because the number of parameters ... not large enough
(3M and need at least 20M)`. 즉 이 모델(3M 파라미터)은 애초에 압축 대상이 아니어서
**이 가설은 틀렸다** — 컴파일은 여전히 실패했다. (배운 점: 로그의 warning을 원인으로
성급히 단정하지 말고, 고쳐본 뒤 실제로 증상이 바뀌는지 확인해야 한다.)

### 진짜 원인과 해결
`concat14`와 `depth_to_space1`은 정확히 3장에서 설명한 **DFL 박스 브랜치의 concat+reshape**였다.
Hailo가 `[1,4,16,8400] → [1,16,8400,4]` 같은 축 재배열(reshape)을 `depth_to_space`로
에뮬레이션하는데, 이게 concat과 결합되면서 자원 요구량이 튀어 이 칩에서 배치가 불가능했다.
→ 3장에서 한 것처럼 **concat 이전에서 그래프를 자르는 것**이 근본 해결책이었다.

### compiler_optimization_level=max
```
performance_param(compiler_optimization_level=max)
```
컴파일러가 더 많은 partition 조합을 탐색하도록 하는 옵션. 컴파일 시간이 늘어난다
(이번엔 4-context partition을 찾는 데 약 6분, 202번의 iteration을 시도했다).
자원이 빠듯한 hailo8l 같은 타겟에서는 켜두는 게 유리하다.

---

## 5. 그래프 구조를 실제로 들여다보는 법

"문서를 찾아서 답을 추측"하는 대신, 설치된 DFC 패키지와 ONNX 파일을 직접 열어서
사실을 확인하는 방식으로 문제를 풀었다. 재사용 가능한 패턴들:

**ONNX 그래프의 노드 이름/shape 확인:**
```python
import onnx
m = onnx.load("best.onnx")
for n in m.graph.node:
    if n.name.startswith("/model.22/cv2"):
        print(n.op_type, n.name, "->", list(n.output))
```

**HAR(.hn) 안의 레이어 정의 확인:**
```bash
tar -xf best.har -C extracted/   # HAR는 그냥 tar 아카이브
```
```python
import json
d = json.load(open("extracted/best.hn"))
print(d["net_params"]["output_layers_order"])
for name, layer in d["layers"].items():
    print(name, layer["type"], layer["output_shapes"])
```

**DFC가 지원하는 model script 명령을 소스에서 확인:**
```bash
grep -rn "class.*Command" hailo_sdk_client/sdk_backend/script_parser/*.py
```
공식 문서보다 설치된 패키지의 실제 코드가 그 버전에서 뭐가 되고 안 되는지 더 정확하다.

**실패 원인을 로그 파일에서 추적:**
DFC는 실행 디렉토리에 `hailo_sdk.core.log`, `hailo_sdk.client.log`, `allocator.log`를 남긴다.
CLI 표준출력보다 훨씬 상세한 타임스탬프/스택 정보가 있다.

---

## 6. Optimize 단계: 캘리브레이션과 정규화

### 정규화(normalization)를 모델 스크립트에 넣는 이유
ONNX 그래프 자체에는 정규화가 없다 (input → 바로 conv). Ultralytics 학습/추론 파이프라인은
호스트 코드에서 `image / 255.0`을 하고 모델에 넣는다. Hailo는 이 정규화를 **칩 안에 레이어로
구워 넣을 수 있어서**, 호스트는 그냥 원본 uint8 [0,255] 이미지를 넘기면 된다 (대역폭도 절약됨).

```
normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])
```
`(x - mean) / std` 형태. mean=0, std=255 → `x/255`와 동일 (per-channel mean subtraction 없음,
Ultralytics 기본 전처리와 일치).

### --use-random-calib-set의 실제 동작
캘리브레이션 이미지가 없어서 이 플래그를 썼는데, 도움말에 이런 문구가 있었다:

> In a case where the model has 3 input channels, **real RGB images will be used
> instead of random data**.

실행 로그에서도 확인됨:
```
[info] Found model with 3 input channels, using real RGB images for calibration
       instead of sampling random data.
```
즉 "랜덤"이라는 이름과 달리, RGB 3채널 모델에서는 **DFC 내장 실사 이미지 세트**로 대체된다.
순수 white noise로 캘리브레이션하면 activation 분포가 실제 이미지와 너무 달라 양자화가
심하게 어긋나기 때문에, Hailo가 이런 안전장치를 넣어둔 것으로 보인다.
그래도 **실제 debris 이미지 도메인과는 다르므로, 정확도는 검증되지 않은 상태**다.

### 남은 warning
```
The expected calibration set should be [0, 255] when using an in-net normalization layer,
but the range received is [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)].
```
내장 대체 이미지가 이미 [0,1]로 정규화되어 들어온 것으로 보임 — 우리가 추가한
`normalization1` 레이어(255로 나누는)와 이중으로 겹쳤을 가능성이 있다. 파이프라인은
끝까지 돌았지만, **실제 캘리브레이션 이미지로 다시 돌릴 때는 이 warning이 사라지는지
확인**하는 게 좋다.

---

## 7. 다음에 실제 이미지로 다시 할 때 체크리스트

1. **캘리브레이션 데이터셋 준비**: debris 이미지 수십~수백 장을 640x640으로 리사이즈,
   `[N,640,640,3]` uint8 numpy 배열로 저장 → `hailo optimize ... --calib-set-path calib.npy`
   (`--use-random-calib-set` 대신).
2. 정규화 warning이 없어지는지 확인 (`[0,255]` 범위로 제대로 들어가는지).
3. 양자화 후 `Layer Noise Analysis`의 SNR 값들을 확인 (dB가 높을수록 좋음. `activation1`이
   0.0dB로 나온 건 sigmoid 출력이 강제로 [0,1] 범위로 클리핑되기 때문 — 정상).
4. 라즈베리파이 쪽 후처리 코드에서 6개 출력 텐서를 3장의 표대로 파싱해서
   DFL 디코드 + NMS + 마스크 조립을 구현해야 실제 세그멘테이션 결과가 나온다.
   (HEF 자체는 "박스/클래스/마스크 후보"만 뱉지, 최종 그림은 안 그려준다.)

---

## 8. 최종 산출물

- `best.hef` (14.8MB, hailo8l 타겟, 4-context)
- SHA256: `87aae055c39775e676436b880624ea3f81bb7be43691ae147f230326bc4bb0cf`
- 위치: `/home/linux/best.hef` (Ubuntu-20.04), `C:\Users\Public\hailo_transfer\best.hef` (Windows)
