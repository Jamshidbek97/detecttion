import argparse
import os
from typing import List, Tuple

from PIL import Image

# Lazy imports for heavy deps
_clip_model = None
_clip_processor = None
_yolo_model = None


def load_clip() -> Tuple["CLIPModel", "CLIPProcessor"]:
    global _clip_model, _clip_processor
    if _clip_model is None or _clip_processor is None:
        from transformers import CLIPModel, CLIPProcessor
        model_name = "openai/clip-vit-large-patch14"
        _clip_model = CLIPModel.from_pretrained(model_name)
        _clip_processor = CLIPProcessor.from_pretrained(model_name)
    return _clip_model, _clip_processor


def load_yolo():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO("yolov8n.pt")
    return _yolo_model


def classify_style_with_clip(image_path: str) -> Tuple[str, float, float]:
    image = Image.open(image_path).convert("RGB")
    model, processor = load_clip()
    texts = [
        "a real photograph",
        "an anime webtoon style illustration",
    ]
    inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)
    with torch_no_grad():
        outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=-1)[0].tolist()
    label = "photo" if probs[0] >= probs[1] else "anime/webtoon"
    return label, float(probs[0]), float(probs[1])


class torch_no_grad:
    def __enter__(self):
        import torch
        self.guard = torch.no_grad()
        return self.guard.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self.guard.__exit__(exc_type, exc_val, exc_tb)


def detect_person_yolo(image_path: str) -> bool:
    model = load_yolo()
    results = model(image_path, classes=[0])  # class 0 is person
    return len(results[0].boxes) > 0


def gather_images(input_path: str) -> List[str]:
    supported = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    if os.path.isdir(input_path):
        files = [
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if os.path.splitext(f.lower())[1] in supported
        ]
        files.sort()
        return files
    if os.path.isfile(input_path):
        ext = os.path.splitext(input_path.lower())[1]
        if ext in supported:
            return [input_path]
    raise FileNotFoundError(f"No supported images at: {input_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Classify style (anime/webtoon vs photo) and detect humans in images"
    )
    parser.add_argument(
        "path",
        help="Image file or folder containing images",
    )
    parser.add_argument(
        "--show-probs",
        action="store_true",
        help="Print CLIP probabilities for photo vs anime/webtoon",
    )
    args = parser.parse_args()

    images = gather_images(args.path)
    print(f"Found {len(images)} image(s)")

    for img in images:
        try:
            style, p_photo, p_anime = classify_style_with_clip(img)
            has_person = detect_person_yolo(img)
            if args.show_probs:
                print(
                    f"{os.path.basename(img)} | style={style} | probs(photo={p_photo:.3f}, anime={p_anime:.3f}) | human={has_person}"
                )
            else:
                print(f"{os.path.basename(img)} | style={style} | human={has_person}")
        except Exception as e:
            print(f"Error processing {img}: {e}")


if __name__ == "__main__":
    main()


