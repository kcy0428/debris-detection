"""
YoloWorldXL + osam으로 frames_for_labeling/ 폴더의 이미지를 자동 라벨링.
결과: 각 이미지와 같은 경로에 labelme JSON 파일 생성.
이후 `labelme frames_for_labeling/` 으로 열어서 수정 가능.
"""
import json
import os
import base64
import cv2
import numpy as np
import osam
import osam.apis
import osam.types
from pathlib import Path

IMAGE_DIR = Path(__file__).parent / "frames_for_labeling"
SCORE_THRESHOLD = 0.05  # 낮을수록 더 많이 감지 (오탐 가능), 높을수록 보수적

# 부유물을 표현하는 텍스트 프롬프트 (모두 debris로 매핑)
PROMPTS = [
    "debris",
    "garbage",
    "trash",
    "bottle",
    "plastic bag",
    "branch",
    "leaf",
    "litter",
]


def mask_to_polygon(mask: np.ndarray, epsilon_ratio: float = 0.01) -> list[list[float]]:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    epsilon = epsilon_ratio * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    return [[float(p[0][0]), float(p[0][1])] for p in approx]


def bbox_to_rectangle_points(xmin, ymin, xmax, ymax) -> list[list[float]]:
    return [
        [float(xmin), float(ymin)],
        [float(xmax), float(ymin)],
        [float(xmax), float(ymax)],
        [float(xmin), float(ymax)],
    ]


def image_to_base64(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def create_labelme_json(
    image_path: Path, shapes: list[dict], image_hw: tuple[int, int]
) -> dict:
    return {
        "version": "5.5.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path.name,
        "imageData": None,
        "imageHeight": image_hw[0],
        "imageWidth": image_hw[1],
    }


def main():
    print("YoloWorldXL 모델 로딩...")
    model = osam.apis.get_model_type_by_name("yoloworld:latest")()

    image_paths = sorted(IMAGE_DIR.glob("*.jpg")) + sorted(IMAGE_DIR.glob("*.png"))
    print(f"총 {len(image_paths)}장 처리 시작\n")

    total_detected = 0

    for i, img_path in enumerate(image_paths):
        json_path = img_path.with_suffix(".json")

        # 이미 라벨이 있으면 건너뜀 (수동 수정 보존)
        if json_path.exists():
            print(f"[{i+1}/{len(image_paths)}] 건너뜀 (이미 JSON 존재): {img_path.name}")
            continue

        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            print(f"[{i+1}/{len(image_paths)}] 읽기 실패: {img_path.name}")
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]

        response = model.generate(
            request=osam.types.GenerateRequest(
                model=model.name,
                image=image_rgb,
                prompt=osam.types.Prompt(
                    texts=PROMPTS,
                    iou_threshold=0.5,
                    score_threshold=SCORE_THRESHOLD,
                    max_annotations=50,
                ),
            )
        )

        shapes = []
        for ann in response.annotations:
            if ann.bounding_box is None:
                continue
            bb = ann.bounding_box
            points = bbox_to_rectangle_points(bb.xmin, bb.ymin, bb.xmax, bb.ymax)
            shapes.append({
                "label": "debris",
                "points": points,
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
                "description": ann.text,  # 감지된 원래 텍스트 기록
                "score": float(ann.score),
            })

        labelme_data = create_labelme_json(img_path, shapes, (h, w))
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(labelme_data, f, indent=2, ensure_ascii=False)

        total_detected += len(shapes)
        print(f"[{i+1}/{len(image_paths)}] {img_path.name} → {len(shapes)}개 감지")

    print(f"\n완료! 총 {total_detected}개 객체 감지")
    print(f"\n이제 labelme로 검토하세요:")
    print(f'  labelme "{IMAGE_DIR}"')
    print("\n수정 후 Step 2 실행:")
    print(f'  labelme2yolo --json_dir "{IMAGE_DIR}" --val_size 0.2 --output_format polygon')


if __name__ == "__main__":
    main()
