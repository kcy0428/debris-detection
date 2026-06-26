"""
YOLOv8n-seg 전이학습 — 부유물(debris) Instance Segmentation 모델
실행: python train.py

[전제조건]
  debris.v1i.yolov8/train/images/  ← 학습 이미지 (240장)
  debris.v1i.yolov8/train/labels/  ← YOLO segmentation 형식 .txt (폴리곤)
  ※ valid/ 디렉터리가 없으면 train에서 20%를 자동 분리합니다.

[라벨 형식 — 각 .txt 파일 한 줄]
  class_id x1 y1 x2 y2 ... (정규화 좌표 0~1, 폴리곤 꼭짓점)
  클래스 0 = bottle, 1 = debris
"""
import random
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

DATASET_DIR     = Path(r"D:\GitHub\debris_detection\dbrids.v1i.yolov8")
DATA_YAML       = DATASET_DIR / "data.yaml"
VAL_RATIO       = 0.2
VAL_SPLIT_SEED  = 42

LR_FLAT_PATIENCE = 10
LR_FLAT_TOL      = 1e-7


# --------------------------------------------------------------------------- #
# Val 분할
# --------------------------------------------------------------------------- #
def prepare_val_split():
    """train 데이터의 VAL_RATIO 비율을 valid/ 로 복사해 검증셋을 생성합니다."""
    val_img = DATASET_DIR / "valid" / "images"
    val_lbl = DATASET_DIR / "valid" / "labels"

    if val_img.exists() and any(val_img.iterdir()):
        print(f"[Dataset] valid/ 이미 존재 ({len(list(val_img.iterdir()))}장)")
        return

    val_img.mkdir(parents=True, exist_ok=True)
    val_lbl.mkdir(parents=True, exist_ok=True)

    train_img = DATASET_DIR / "train" / "images"
    train_lbl = DATASET_DIR / "train" / "labels"

    images = sorted(train_img.glob("*.jpg"))
    random.seed(VAL_SPLIT_SEED)
    random.shuffle(images)
    n_val = max(1, int(len(images) * VAL_RATIO))
    val_images = images[:n_val]

    for img_path in val_images:
        shutil.copy2(str(img_path), str(val_img / img_path.name))
        lbl_path = train_lbl / img_path.with_suffix(".txt").name
        if lbl_path.exists():
            shutil.copy2(str(lbl_path), str(val_lbl / lbl_path.name))

    n_train = len(images) - n_val
    print(f"[Dataset] val 분할 완료 — train: {n_train}장 / valid: {n_val}장")


# --------------------------------------------------------------------------- #
# LR 기반 조기종료 콜백
# --------------------------------------------------------------------------- #
class LRFlatEarlyStopper:
    """학습률 변화량이 tol 미만으로 patience epoch 연속 유지되면 학습을 중단합니다."""

    def __init__(self, patience: int = 10, tol: float = 1e-7):
        self.patience   = patience
        self.tol        = tol
        self.prev_lr    = None
        self.flat_count = 0

    def on_train_epoch_end(self, trainer):
        current_lr = trainer.optimizer.param_groups[0]["lr"]

        if self.prev_lr is not None:
            delta = abs(current_lr - self.prev_lr)
            if delta < self.tol:
                self.flat_count += 1
                print(
                    f"  [LR-Monitor] lr={current_lr:.3e}  Δlr={delta:.2e}"
                    f"  flat {self.flat_count}/{self.patience}"
                )
                if self.flat_count >= self.patience:
                    print(
                        f"\n[EarlyStop] LR이 {self.patience} epoch 동안 변화 없음"
                        f" (Δ < {self.tol:.0e}). 학습을 종료합니다."
                    )
                    trainer.stop = True
            else:
                self.flat_count = 0

        self.prev_lr = current_lr


# --------------------------------------------------------------------------- #
# 메인
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    prepare_val_split()

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"학습 장치: {'GPU (cuda:0)' if device == 0 else 'CPU (느림 — GPU 권장)'}")

    model = YOLO("yolov8n-seg.pt")  # instance segmentation 모델

    stopper = LRFlatEarlyStopper(patience=LR_FLAT_PATIENCE, tol=LR_FLAT_TOL)
    model.add_callback("on_train_epoch_end", stopper.on_train_epoch_end)

    results = model.train(
        data=str(DATA_YAML),
        epochs=300,
        imgsz=640,
        batch=8 if device == 0 else 2,
        device=device,
        project=r"D:\GitHub\debris_detection\runs",
        name="debris_seg_v2",
        workers=4,
        patience=9999,
        # --- 데이터 증강 ---
        augment=True,
        degrees=15,
        flipud=0.3,
        fliplr=0.5,
        mosaic=0.8,
        mixup=0.1,
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.3,
        translate=0.15,
        scale=0.4,
        # --- 저장 ---
        save_period=50,
        plots=True,
        verbose=True,
    )

    best = r"D:\GitHub\debris_detection\runs\debris_seg_v2\weights\best.pt"
    print(f"\n학습 완료! 최적 모델: {best}")
    print("다음: python inference.py")
