"""Dùng YOLO26 tạo XML nhãn gợi ý, bỏ box thấp hơn 16 px."""
import argparse
import importlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from core import (HEIGHT, MIN_CONF, MIN_HEIGHT, ROOT, WIDTH, Box, LabError,
                  image_path, load_frames, read_ids, split_names, write_text, xml_text)

ALIASES = {"car": "car", "truck": "truck", "person": "pedestrian", "pedestrian": "pedestrian"}


def selected_names(selection, split):
    frames = load_frames()
    if selection is None:
        return split_names(split)
    if not selection.is_file():
        raise LabError(f"Không tìm thấy danh sách ảnh: {selection}")
    names = read_ids(selection)
    if not names:
        raise LabError(f"Danh sách ảnh đang trống: {selection}")
    if len(names) != len(set(names)):
        raise LabError(f"Danh sách ảnh có tên trùng: {selection}")
    invalid = [name for name in names if name not in frames or frames[name][2] != split]
    if invalid:
        raise LabError(f"Chỉ nhận ảnh trong data/{split}/images; sai: " + ", ".join(invalid[:5]))
    return sorted(names)


def class_map(names):
    if not isinstance(names, dict):
        raise LabError("Model không có danh sách lớp dạng dictionary.")
    mapping = {
        int(index): ALIASES[name.strip().lower()]
        for index, name in names.items()
        if isinstance(name, str) and name.strip().lower() in ALIASES
    }
    if not mapping:
        raise LabError("Model không có lớp car, truck, person hoặc pedestrian.")
    return mapping


def predict(model, names, mapping, conf, imgsz, device):
    predictions = {}
    for start in range(0, len(names), 16):
        chunk = names[start:start + 16]
        outputs = model.predict(
            [str(image_path(name)) for name in chunk],
            conf=conf, imgsz=imgsz, classes=sorted(mapping), device=device, verbose=False,
        )
        if len(outputs) != len(chunk):
            raise LabError("YOLO trả về số kết quả không khớp số ảnh đầu vào.")
        for name, output in zip(chunk, outputs):
            boxes = []
            if output.boxes is not None:
                for x1, y1, x2, y2, score, category in output.boxes.data.cpu().tolist():
                    label = mapping.get(int(category))
                    if label is None:
                        continue
                    x1, x2 = max(0.0, x1), min(float(WIDTH), x2)
                    y1, y2 = max(0.0, y1), min(float(HEIGHT), y2)
                    if x1 < x2 and y1 < y2 and y2 - y1 >= MIN_HEIGHT:
                        boxes.append(Box(label, x1, y1, x2, y2, score))
            predictions[name] = boxes
    return predictions


def prelabel_xml(predictions):
    root = ET.fromstring(xml_text(predictions))
    for image in root.findall("image"):
        image.set("reviewed", "0")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def editor_with_predictions(path, predictions):
    if not path.is_file():
        raise LabError(f"Không tìm thấy trang editor: {path}")
    content = path.read_text(encoding="utf-8")
    marker = '<script type="application/json" id="dataset">'
    start = content.find(marker)
    end = content.find("</script>", start + len(marker)) if start >= 0 else -1
    if start < 0 or end < 0:
        raise LabError(f"Không tìm thấy dữ liệu lô trong {path.name}.")
    payload_start = start + len(marker)
    try:
        dataset = json.loads(content[payload_start:end])
    except json.JSONDecodeError:
        raise LabError(f"Dữ liệu lô trong {path.name} không phải JSON hợp lệ.") from None
    frames = dataset.get("frames") if isinstance(dataset, dict) else None
    if (not isinstance(frames, list) or len(frames) != len(predictions) or
            {frame.get("name") for frame in frames if isinstance(frame, dict)} != set(predictions)):
        raise LabError("Danh sách ảnh của editor không khớp với dự đoán.")
    for frame in frames:
        frame["boxes"] = [
            {"label": box.label, "x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2}
            for box in predictions[frame["name"]]
        ]
        frame["reviewed"] = False
    encoded = json.dumps(dataset).replace("</", "<\\/")
    return content[:payload_start] + encoded + content[end:]


def load_model(weights):
    try:
        ultralytics = importlib.import_module("ultralytics")
    except ModuleNotFoundError as error:
        if error.name != "ultralytics":
            raise
        raise LabError("Thiếu ultralytics. Cài bằng: pip install ultralytics==8.4.215") from None
    return ultralytics.YOLO(str(weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--selection", type=Path, help="Tệp .txt gồm tên ảnh pool, mỗi dòng một ảnh")
    source.add_argument("--all-pool", action="store_true", help="Dự đoán trên toàn bộ ảnh pool")
    source.add_argument("--all-test", action="store_true",
                        help="Tạo XML dự đoán riêng cho test; không dùng làm nhãn chuẩn")
    parser.add_argument("--weights", default="yolo26n.pt", help="Checkpoint Ultralytics (mặc định: yolo26n.pt)")
    parser.add_argument("--output", type=Path, required=True, help="Tệp XML đầu ra")
    parser.add_argument("--editor", type=Path, help="Tùy chọn: nạp dự đoán vào trang editor có cùng danh sách ảnh")
    parser.add_argument("--conf", type=float, default=MIN_CONF, help="Ngưỡng confidence (mặc định: 0.25)")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh YOLO (mặc định: 640)")
    parser.add_argument("--device", help="Thiết bị Ultralytics, ví dụ cpu, 0 hoặc mps")
    parser.add_argument("--force", action="store_true", help="Cho phép ghi đè tệp XML đã có")
    args = parser.parse_args()

    try:
        if not 0 <= args.conf <= 1:
            raise LabError("--conf phải nằm trong khoảng 0 đến 1.")
        if args.imgsz <= 0:
            raise LabError("--imgsz phải lớn hơn 0.")
        split = "test" if args.all_test else "pool"
        names = selected_names(args.selection, split)
        output = args.output.expanduser()
        if output.suffix.lower() != ".xml":
            raise LabError("--output phải là tệp .xml.")
        if output.resolve() in {ROOT / "labels/test.xml", ROOT / "labels/test.sha256"}:
            raise LabError("Không ghi nhãn dự đoán đè lên nhãn test đã chốt.")
        if output.exists() and not args.force:
            raise LabError(f"Đã có {output}. Dùng --force nếu muốn tạo lại.")

        model = load_model(args.weights)
        mapping = class_map(model.names)
        predictions = predict(model, names, mapping, args.conf, args.imgsz, args.device)
        editor_content = editor_with_predictions(args.editor, predictions) if args.editor else None
        write_text(output, prelabel_xml(predictions))
        if editor_content is not None:
            write_text(args.editor, editor_content)
        count = sum(len(boxes) for boxes in predictions.values())
        print(f"Đã tạo {output} cho {len(names)} ảnh: giữ {count} box cao từ {MIN_HEIGHT} px.")
        print("Hãy kiểm tra và sửa nhãn gợi ý trước khi dùng.")
    except (LabError, OSError, UnicodeError) as error:
        raise SystemExit(f"Lỗi. {error}") from None


if __name__ == "__main__":
    main()
