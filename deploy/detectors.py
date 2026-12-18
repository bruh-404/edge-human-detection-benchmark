import pathlib
import cv2
import numpy as np


def detect_backend(weights_path, requested):
    if requested and requested != "auto":
        return requested.lower()
    p = pathlib.Path(weights_path)
    name = p.name.lower()
    suffix = p.suffix.lower()
    if p.is_dir():
        if "openvino" in name or any(p.glob("*.xml")):
            return "openvino"
        if "ncnn" in name or any(p.glob("*.param")):
            return "ncnn"
        return "ultralytics"
    if suffix == ".engine":
        return "tensorrt"
    if suffix == ".xml":
        return "openvino"
    if suffix == ".onnx":
        return "onnx"
    if suffix == ".tflite":
        return "tflite"
    if suffix == ".torchscript":
        return "torchscript"
    return "ultralytics"


def _nms_boxes(boxes, scores, iou_thresh):
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _letterbox(image, new_shape):
    h, w = image.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw = (new_shape[1] - nw) / 2.0
    dh = (new_shape[0] - nh) / 2.0
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, (dw, dh)


class UltralyticsBackend:
    def __init__(self, weights_path, imgsz, device, conf_thresh, iou_thresh, person_class_id):
        from ultralytics import YOLO
        self.model = YOLO(str(weights_path), task="detect")
        self.imgsz = int(imgsz)
        self.device = None if device in (None, "", "auto") else device
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.person_class_id = int(person_class_id)

    def predict(self, frame):
        kwargs = {
            "source": frame,
            "imgsz": self.imgsz,
            "conf": self.conf_thresh,
            "iou": self.iou_thresh,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        results = self.model.predict(**kwargs)
        detections = []
        if not results or results[0].boxes is None:
            return detections
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()
        num_classes = len(getattr(self.model, "names", {}) or {})
        for box, score, cid in zip(xyxy, confs, clss):
            if num_classes > 1 and int(cid) != self.person_class_id:
                continue
            detections.append((int(box[0]), int(box[1]), int(box[2]), int(box[3]), float(score)))
        return detections


class OnnxRuntimeBackend:
    def __init__(self, weights_path, imgsz, device, conf_thresh, iou_thresh, person_class_id):
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(weights_path), providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.imgsz = (shape[2], shape[3])
        else:
            self.imgsz = (int(imgsz), int(imgsz))
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.person_class_id = int(person_class_id)

    def predict(self, frame):
        h, w = frame.shape[:2]
        padded, ratio, (dw, dh) = _letterbox(frame, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        out = self.session.run(None, {self.input_name: blob})[0]
        arr = np.squeeze(out, axis=0)
        if arr.ndim != 2:
            return []
        if arr.shape[1] == 6:
            boxes_out = []
            for row in arr:
                score = float(row[4])
                cid = int(row[5])
                if score < self.conf_thresh:
                    continue
                if cid != self.person_class_id:
                    continue
                x1 = int(np.clip((row[0] - dw) / ratio, 0, w - 1))
                y1 = int(np.clip((row[1] - dh) / ratio, 0, h - 1))
                x2 = int(np.clip((row[2] - dw) / ratio, 0, w - 1))
                y2 = int(np.clip((row[3] - dh) / ratio, 0, h - 1))
                boxes_out.append((x1, y1, x2, y2, score))
            return boxes_out
        if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128:
            arr = arr.T
        if arr.shape[1] == 5:
            scores = arr[:, 4]
            mask = scores >= self.conf_thresh
            arr = arr[mask]
            scores = scores[mask]
        elif arr.shape[1] > 5:
            cls_scores = arr[:, 4:]
            if cls_scores.shape[1] > self.person_class_id:
                scores = cls_scores[:, self.person_class_id]
            else:
                scores = cls_scores.max(axis=1)
            mask = scores >= self.conf_thresh
            arr = arr[mask]
            scores = scores[mask]
        else:
            return []
        if len(arr) == 0:
            return []
        cx, cy, bw, bh = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        x1 = (cx - bw / 2.0 - dw) / ratio
        y1 = (cy - bh / 2.0 - dh) / ratio
        x2 = (cx + bw / 2.0 - dw) / ratio
        y2 = (cy + bh / 2.0 - dh) / ratio
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
        keep = _nms_boxes(boxes, scores, self.iou_thresh)
        return [(int(boxes[i, 0]), int(boxes[i, 1]), int(boxes[i, 2]), int(boxes[i, 3]), float(scores[i])) for i in keep]


class TFLiteBackend:
    def __init__(self, weights_path, conf_thresh, person_class_id):
        interpreter_cls = None
        for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite"):
            try:
                mod = __import__(mod_name, fromlist=["Interpreter"])
                interpreter_cls = getattr(mod, "Interpreter")
                break
            except Exception:
                continue
        if interpreter_cls is None:
            raise RuntimeError("No TFLite runtime available (install tflite-runtime or ai-edge-litert).")
        self.interpreter = interpreter_cls(model_path=str(weights_path))
        self.interpreter.allocate_tensors()
        self.in_details = self.interpreter.get_input_details()[0]
        self.out_details = self.interpreter.get_output_details()
        self.in_h = int(self.in_details["shape"][1])
        self.in_w = int(self.in_details["shape"][2])
        self.in_dtype = self.in_details["dtype"]
        self.conf_thresh = float(conf_thresh)
        self.person_class_id = int(person_class_id)

    def predict(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.in_w, self.in_h))
        if self.in_dtype == np.uint8:
            tensor = np.expand_dims(resized.astype(np.uint8), axis=0)
        else:
            tensor = np.expand_dims((resized.astype(np.float32) - 127.5) / 127.5, axis=0)
        self.interpreter.set_tensor(self.in_details["index"], tensor)
        self.interpreter.invoke()
        outs = [self.interpreter.get_tensor(d["index"]) for d in self.out_details]
        boxes, classes, scores = None, None, None
        for arr in outs:
            sq = np.squeeze(arr)
            if sq.ndim == 2 and sq.shape[-1] == 4:
                boxes = sq
            elif sq.ndim == 1 and sq.size > 1:
                if float(np.max(sq)) <= 1.0 and float(np.min(sq)) >= 0.0 and scores is None:
                    scores = sq
                elif classes is None:
                    classes = sq
        if boxes is None or scores is None:
            return []
        if classes is None:
            classes = np.zeros(len(scores), dtype=np.int32)
        detections = []
        for box, cid, sc in zip(boxes, classes, scores):
            score = float(sc)
            if score < self.conf_thresh:
                continue
            if int(round(float(cid))) != self.person_class_id:
                continue
            ymin, xmin, ymax, xmax = box
            x1 = int(np.clip(xmin * w, 0, w - 1))
            y1 = int(np.clip(ymin * h, 0, h - 1))
            x2 = int(np.clip(xmax * w, 0, w - 1))
            y2 = int(np.clip(ymax * h, 0, h - 1))
            detections.append((x1, y1, x2, y2, score))
        return detections


class EdgeDetector:
    def __init__(self, model_cfg):
        weights_path = model_cfg.get("weights", "")
        if not weights_path or not pathlib.Path(weights_path).exists():
            raise FileNotFoundError(f"Model weights not found: {weights_path}")
        self.weights_path = str(weights_path)
        self.backend_name = detect_backend(self.weights_path, model_cfg.get("backend", "auto"))
        imgsz = model_cfg.get("imgsz", 640)
        device = model_cfg.get("device", "auto")
        conf_thresh = model_cfg.get("conf_threshold", 0.35)
        iou_thresh = model_cfg.get("iou_threshold", 0.45)
        person_class_id = model_cfg.get("person_class_id", 0)

        if self.backend_name == "tflite":
            try:
                self.engine = TFLiteBackend(self.weights_path, conf_thresh, person_class_id)
            except Exception:
                self.engine = UltralyticsBackend(self.weights_path, imgsz, device, conf_thresh, iou_thresh, person_class_id)
        elif self.backend_name == "onnx":
            try:
                self.engine = UltralyticsBackend(self.weights_path, imgsz, device, conf_thresh, iou_thresh, person_class_id)
            except Exception:
                self.engine = OnnxRuntimeBackend(self.weights_path, imgsz, device, conf_thresh, iou_thresh, person_class_id)
        else:
            self.engine = UltralyticsBackend(self.weights_path, imgsz, device, conf_thresh, iou_thresh, person_class_id)

    def detect(self, frame):
        return self.engine.predict(frame)
