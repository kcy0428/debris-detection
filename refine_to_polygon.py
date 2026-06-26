"""
EfficientSAM으로 기존 rectangle JSON을 polygon으로 변환.
각 bbox 중심점을 SAM 포인트 프롬프트로 사용해 정밀한 마스크 생성.
yolov8n-seg 학습에 필요한 polygon 형식으로 업데이트.
"""
import json
import cv2
import numpy as np
import osam
import osam.apis
import osam.types
from pathlib import Path

IMAGE_DIR = Path(__file__).parent / "frames_for_labeling"
MIN_POLYGON_POINTS = 4   # 폴리곤 최소 꼭짓점 수
MIN_MASK_AREA = 200      # 마스크 최소 픽셀 수 (너무 작은 감지 제거)
EPSILON_RATIO = 0.02     # 폴리곤 근사 정밀도 (높을수록 단순화)


def mask_to_polygon(mask: np.ndarray, epsilon_ratio: float = EPSILON_RATIO):
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_MASK_AREA:
        return None
    epsilon = epsilon_ratio * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    if len(approx) < MIN_POLYGON_POINTS:
        return None
    return [[float(p[0][0]), float(p[0][1])] for p in approx]


def bbox_center(points: list) -> tuple[float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def main():
    print("EfficientSAM 모델 로딩...")
    sam_model = osam.apis.get_model_type_by_name("efficientsam:10m")()

    json_paths = sorted(IMAGE_DIR.glob("*.json"))
    print(f"총 {len(json_paths)}개 JSON 처리 시작\n")

    total_converted = 0
    total_removed = 0

    for i, json_path in enumerate(json_paths):
        img_path = json_path.with_suffix(".jpg")
        if not img_path.exists():
            img_path = json_path.with_suffix(".png")
        if not img_path.exists():
            print(f"[{i+1}/{len(json_paths)}] 이미지 없음: {json_path.name}")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        rectangles = [s for s in data["shapes"] if s["shape_type"] == "rectangle"]
        polygons_existing = [s for s in data["shapes"] if s["shape_type"] == "polygon"]

        if not rectangles:
            print(f"[{i+1}/{len(json_paths)}] 건너뜀 (rectangle 없음): {json_path.name}")
            continue

        image_bgr = cv2.imread(str(img_path))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # SAM 이미지 임베딩 계산 (이미지당 1번)
        embedding = sam_model.encode_image(image=image_rgb)

        new_shapes = list(polygons_existing)  # 기존 polygon은 유지
        converted = 0
        removed = 0

        for shape in rectangles:
            cx, cy = bbox_center(shape["points"])

            response = sam_model.generate(
                request=osam.types.GenerateRequest(
                    model=sam_model.name,
                    image=image_rgb,
                    image_embedding=embedding,
                    prompt=osam.types.Prompt(
                        points=np.array([[cx, cy]], dtype=np.float32),
                        point_labels=np.array([1], dtype=np.intp),
                    ),
                )
            )

            if not response.annotations or response.annotations[0].mask is None:
                removed += 1
                continue

            polygon = mask_to_polygon(response.annotations[0].mask)
            if polygon is None:
                removed += 1
                continue

            new_shapes.append({
                "label": shape["label"],
                "points": polygon,
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
                "description": shape.get("description", ""),
            })
            converted += 1

        data["shapes"] = new_shapes
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        total_converted += converted
        total_removed += removed
        print(
            f"[{i+1}/{len(json_paths)}] {json_path.name}: "
            f"변환 {converted}개, 제거 {removed}개"
        )

    print(f"\n완료! 총 {total_converted}개 polygon 변환, {total_removed}개 제거")
    print(f"\nlabelme로 검토하세요:")
    print(f'  labelme "{IMAGE_DIR}"')
    print(f"\n수정 후 Step 2 실행:")
    print(f'  labelme2yolo --json_dir "{IMAGE_DIR}" --val_size 0.2 --output_format polygon')


if __name__ == "__main__":
    main()
