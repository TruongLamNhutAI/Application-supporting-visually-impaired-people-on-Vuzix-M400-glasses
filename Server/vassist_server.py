import os
import time
import base64
from collections import Counter, deque
from dataclasses import dataclass, field
from threading import Lock
from typing import Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from openai import OpenAI

# =========================================================
# CONFIG CHUNG
# =========================================================

# ---- Money Mode models ----
MONEY_DET_WEIGHTS = r"D:\2026\VuzixM400\Money mode\det+cls\det_image1k_lan2.pt"
MONEY_CLS_WEIGHTS = r"D:\2026\VuzixM400\Money mode\det+cls\cls_au_nhe.pt"

# ---- OpenAI ----
# Khuyên dùng biến môi trường:
# setx OPENAI_API_KEY "API_KEY_MOI_CUA_BAN"
OPENAI_API_KEY = "YOUR_OPENAI_API_KEY_HERE"

VISION_MODEL = "gpt-5.4-mini"
TTS_MODEL = "gpt-4o-mini-tts"
TTS_VOICE = "marin"

# PCM output config
PCM_SAMPLE_RATE = 16000
PCM_CHANNELS = 1
PCM_ENCODING = "pcm16"

# GPU cho YOLO
DEVICE = 0

# =========================================================
# CONFIG MONEY MODE
# =========================================================
MONEY_IMGSZ_DET = 640
MONEY_IMGSZ_CLS = 320
MONEY_CONF_DET = 0.25
MONEY_IOU_DET = 0.5
MONEY_MAX_DET = 10
MONEY_PAD = 16

MONEY_VOTE_WIN = 15
MONEY_CLS_MIN_CONF = 0.75
MONEY_SWITCH_CONF = 0.90
MONEY_KEEP_LAST_MS = 700

# =========================================================
# CONFIG API TEXT MODES
# =========================================================
SAFETY_MIN_INTERVAL_MS = 10000
SCENE_MIN_INTERVAL_MS = 10000
SAFETY_REPEAT_AUDIO_MS = 8000
API_JPEG_QUALITY = 75

SAFETY_PROMPT = (
    "Bạn là hệ thống hỗ trợ an toàn cho người khiếm thị."
    "Hãy nhìn ảnh và chỉ trả về đúng 1 câu tiếng Việt thật ngắn gọn, ưu tiên cảnh báo an toàn để di chuyển."
    "Chỉ cảnh báo các nguy cơ rõ ràng và gần như: bậc thang, cầu thang đi lên hoặc đi xuống, bàn ghế."
    "Ví dụ: phía trước có cầu thang đi xuống."
    "Ví dụ: phía trước có cầu thang đi lên."
    "Ví dụ: phía trước có bàn nhiều hoặc ghế nhiều hoặc bàn ghế nhiều"
    "Nếu cảnh khá an toàn và không có nguy cơ rõ ràng, trả về: Lối đi tạm ổn"
    "Tối đa 13 từ, không dài dòng, không giải thích."
)




SCENE_PROMPT = (
    "Hãy mô tả thật ngắn gọn bằng tiếng Việt cho người khiếm thị về cảnh trước mặt. "
    "Chỉ nói những gì nhìn thấy rõ và chắc chắn."
    "Ưu tiên người, cửa, cầu thang, bàn ghế, lối đi, đường, xe, hồ, sông và môi trường gần. "
    "Chỉ trả về đúng 1 câu ngắn, tối đa 15 từ, không dài dòng."
)

# =========================================================
# LOAD MODEL
# =========================================================
money_det_model = YOLO(MONEY_DET_WEIGHTS)
money_cls_model = YOLO(MONEY_CLS_WEIGHTS)

openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

app = FastAPI(title="V-Assist Unified Server")
infer_lock = Lock()

# =========================================================
# STATE CHO MONEY MODE
# =========================================================
@dataclass
class MoneyClientState:
    vote_buf: deque = field(default_factory=lambda: deque(maxlen=MONEY_VOTE_WIN))
    stable_label: str = "unknown"
    stable_cls_conf: float = 0.0
    stable_det_conf: float = 0.0
    last_seen_ts: float = 0.0
    last_box_norm: Optional[dict] = None
    last_audio_label: str = ""


money_states: Dict[str, MoneyClientState] = {}


def get_money_state(client_id: str) -> MoneyClientState:
    if client_id not in money_states:
        money_states[client_id] = MoneyClientState()
    return money_states[client_id]


# =========================================================
# STATE CHO SAFETY MODE
# =========================================================
@dataclass
class SafetyClientState:
    last_text: str = "Dang danh gia an toan..."
    last_seen_ts: float = 0.0
    last_audio_text: str = ""
    last_audio_ts: float = 0.0


safety_states: Dict[str, SafetyClientState] = {}


def get_safety_state(client_id: str) -> SafetyClientState:
    if client_id not in safety_states:
        safety_states[client_id] = SafetyClientState()
    return safety_states[client_id]


# =========================================================
# STATE CHO SCENE MODE
# =========================================================
@dataclass
class SceneClientState:
    last_text: str = "Dang mo ta canh..."
    last_seen_ts: float = 0.0
    last_audio_text: str = ""


scene_states: Dict[str, SceneClientState] = {}


def get_scene_state(client_id: str) -> SceneClientState:
    if client_id not in scene_states:
        scene_states[client_id] = SceneClientState()
    return scene_states[client_id]


# =========================================================
# HÀM HỖ TRỢ CHUNG
# =========================================================
def clamp_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w - 1))
    y2 = max(0, min(int(y2), h - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def pick_largest_box(boxes):
    best = None
    best_area = 0.0
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
        if area > best_area:
            best_area = area
            best = b
    return best


def decode_upload_to_frame(raw_bytes: bytes):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


def frame_to_data_url(frame_bgr: np.ndarray, jpeg_quality: int = 75) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise ValueError("Khong ma hoa duoc frame thanh JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def clean_text(text: str, fallback: str) -> str:
    if not text:
        return fallback
    text = text.strip().replace("\n", " ")
    while "  " in text:
        text = text.replace("  ", " ")
    if not text:
        return fallback
    return text


def call_openai_caption(frame: np.ndarray, prompt: str) -> str:
    if openai_client is None:
        raise RuntimeError("Chua co OPENAI_API_KEY tren may tinh")

    image_data_url = frame_to_data_url(frame, jpeg_quality=API_JPEG_QUALITY)

    response = openai_client.responses.create(
        model=VISION_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": image_data_url,
                    },
                ],
            }
        ],
        max_output_tokens=60,
    )

    return response.output_text


def text_to_pcm_base64(text: str) -> str:
    if openai_client is None:
        raise RuntimeError("Chua co OPENAI_API_KEY tren may tinh")

    speech = openai_client.audio.speech.create(
        model=TTS_MODEL,
        voice=TTS_VOICE,
        input=text,
        instructions="Speak fast, clear, concise, with very short pauses, Vietnamese pronunciation.",
        speed=1.2,
        response_format="pcm",
    )
    audio_bytes = bytes(speech.read())
    return base64.b64encode(audio_bytes).decode("utf-8")


def money_label_to_speech(label: str) -> str:
    x = label.strip()
    mapping = {
        "001000": "Một nghìn đồng",
        "1000": "Một nghìn đồng",
        "002000": "Hai nghìn đồng",
        "2000": "Hai nghìn đồng",
        "005000": "Năm nghìn đồng",
        "5000": "Năm nghìn đồng",
        "010000": "Mười nghìn đồng",
        "10000": "Mười nghìn đồng",
        "020000": "Hai mươi nghìn đồng",
        "20000": "Hai mươi nghìn đồng",
        "050000": "Năm mươi nghìn đồng",
        "50000": "Năm mươi nghìn đồng",
        "100000": "Một trăm nghìn đồng",
        "200000": "Hai trăm nghìn đồng",
        "500000": "Năm trăm nghìn đồng",
    }
    return mapping.get(x, x)


def is_danger_safety_text(text: str) -> bool:
    t = text.strip().lower()
    return t not in {"loi di tam on.", "loi di tam on", "safe", "an toan"}


def empty_audio_fields():
    return {
        "audio_base64": None,
        "audio_mime": None,
        "audio_id": None,
        "audio_sample_rate": None,
        "audio_channels": None,
        "audio_encoding": None,
    }


def pcm_audio_fields(audio_base64: str, audio_id: str):
    return {
        "audio_base64": audio_base64,
        "audio_mime": "audio/pcm",
        "audio_id": audio_id,
        "audio_sample_rate": PCM_SAMPLE_RATE,
        "audio_channels": PCM_CHANNELS,
        "audio_encoding": PCM_ENCODING,
    }


# =========================================================
# HEALTH CHECK
# =========================================================
@app.get("/health")
def health():
    return {
        "ok": True,
        "money_det_names": money_det_model.names,
        "vision_model": VISION_MODEL,
        "tts_model": TTS_MODEL,
        "vision_api_ready": bool(OPENAI_API_KEY),
        "pcm_sample_rate": PCM_SAMPLE_RATE,
        "pcm_channels": PCM_CHANNELS,
        "pcm_encoding": PCM_ENCODING,
        "device": DEVICE,
    }


# =========================================================
# MONEY MODE
# =========================================================
def infer_money_mode(frame, client_id: str):
    h, w = frame.shape[:2]
    state = get_money_state(client_id)
    now_ts = time.time()

    det_results = money_det_model.predict(
        source=frame,
        imgsz=MONEY_IMGSZ_DET,
        conf=MONEY_CONF_DET,
        iou=MONEY_IOU_DET,
        max_det=MONEY_MAX_DET,
        device=DEVICE,
        verbose=False,
    )

    got_det = False
    roi = None
    det_conf = 0.0

    if len(det_results) > 0:
        r = det_results[0]
        boxes = r.boxes

        if boxes is not None and len(boxes) > 0:
            b = pick_largest_box(boxes)
            if b is not None:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                det_conf = float(b.conf[0].item()) if b.conf is not None else 0.0

                x1 -= MONEY_PAD
                y1 -= MONEY_PAD
                x2 += MONEY_PAD
                y2 += MONEY_PAD

                cb = clamp_box(x1, y1, x2, y2, w, h)
                if cb is not None:
                    x1i, y1i, x2i, y2i = cb
                    roi = frame[y1i:y2i, x1i:x2i]

                    if roi is not None and roi.size > 0:
                        got_det = True
                        state.last_seen_ts = now_ts
                        state.stable_det_conf = det_conf
                        state.last_box_norm = {
                            "x1": x1i / float(w),
                            "y1": y1i / float(h),
                            "x2": x2i / float(w),
                            "y2": y2i / float(h),
                        }

    cls_conf = 0.0
    current_label = "unknown"

    if got_det:
        cls_results = money_cls_model.predict(
            source=roi,
            imgsz=MONEY_IMGSZ_CLS,
            device=DEVICE,
            verbose=False,
        )

        if len(cls_results) > 0:
            cr = cls_results[0]
            if cr.probs is not None:
                top1 = int(cr.probs.top1)
                cls_conf = float(cr.probs.top1conf.item())
                current_label = money_cls_model.names.get(top1, str(top1)) if money_cls_model.names else str(top1)

        if cls_conf >= MONEY_CLS_MIN_CONF:
            state.vote_buf.append(current_label)

        if len(state.vote_buf) > 0:
            voted_label, voted_cnt = Counter(state.vote_buf).most_common(1)[0]
            majority = (MONEY_VOTE_WIN // 2) + 1

            if (
                voted_label == state.stable_label
                or voted_cnt >= majority
                or cls_conf >= MONEY_SWITCH_CONF
            ):
                state.stable_label = voted_label
                state.stable_cls_conf = cls_conf

    age_ms = (now_ts - state.last_seen_ts) * 1000.0
    show_stable = age_ms <= MONEY_KEEP_LAST_MS

    audio_fields = empty_audio_fields()

    if show_stable:
        text = f"{state.stable_label}"
        bbox = state.last_box_norm
        label = state.stable_label

        if label and label != "unknown" and label != state.last_audio_label:
            speak_text = money_label_to_speech(label)
            audio_fields = pcm_audio_fields(
                audio_base64=text_to_pcm_base64(speak_text),
                audio_id=f"money_{client_id}_{int(now_ts * 1000)}",
            )
            state.last_audio_label = label
    else:
        text = "no money"
        bbox = None
        label = "unknown"

    result = {
        "ok": True,
        "mode": "money",
        "label": label,
        "text": text,
        "det_conf": round(state.stable_det_conf, 4),
        "cls_conf": round(state.stable_cls_conf, 4),
        "bbox": bbox,
        "got_det": got_det,
        "show_stable": show_stable,
    }
    result.update(audio_fields)
    return result


# =========================================================
# SAFETY MODE - DÙNG OPENAI API + PCM AUDIO
# =========================================================
def infer_safety_mode(frame, client_id: str):
    state = get_safety_state(client_id)
    now_ts = time.time()

    if openai_client is None:
        result = {
            "ok": False,
            "mode": "safety",
            "label": "safety_api_missing_key",
            "text": "Chua co OPENAI_API_KEY tren may tinh.",
            "det_conf": 0.0,
            "cls_conf": 0.0,
            "bbox": None,
            "got_det": False,
            "show_stable": False,
        }
        result.update(empty_audio_fields())
        return result

    age_ms = (now_ts - state.last_seen_ts) * 1000.0
    if state.last_text and age_ms < SAFETY_MIN_INTERVAL_MS:
        text = state.last_text
        result = {
            "ok": True,
            "mode": "safety",
            "label": "safety_cached",
            "text": text,
            "det_conf": 0.0,
            "cls_conf": 0.0,
            "bbox": None,
            "got_det": False,
            "show_stable": True,
        }

        audio_fields = empty_audio_fields()
        repeat_elapsed_ms = (now_ts - state.last_audio_ts) * 1000.0
        if is_danger_safety_text(text) and repeat_elapsed_ms >= SAFETY_REPEAT_AUDIO_MS:
            audio_fields = pcm_audio_fields(
                audio_base64=text_to_pcm_base64(text),
                audio_id=f"safety_repeat_{client_id}_{int(now_ts * 1000)}",
            )
            state.last_audio_text = text
            state.last_audio_ts = now_ts

        result.update(audio_fields)
        return result

    try:
        text = call_openai_caption(frame, SAFETY_PROMPT)
        text = clean_text(text, "Loi di tam on.")
        state.last_text = text
        state.last_seen_ts = now_ts

        audio_fields = empty_audio_fields()
        changed = text != state.last_audio_text
        repeat_elapsed_ms = (now_ts - state.last_audio_ts) * 1000.0

        if changed or (is_danger_safety_text(text) and repeat_elapsed_ms >= SAFETY_REPEAT_AUDIO_MS):
            audio_fields = pcm_audio_fields(
                audio_base64=text_to_pcm_base64(text),
                audio_id=f"safety_{client_id}_{int(now_ts * 1000)}",
            )
            state.last_audio_text = text
            state.last_audio_ts = now_ts

        result = {
            "ok": True,
            "mode": "safety",
            "label": "safety_ok",
            "text": text,
            "det_conf": 0.0,
            "cls_conf": 0.0,
            "bbox": None,
            "got_det": False,
            "show_stable": True,
        }
        result.update(audio_fields)
        return result

    except Exception as e:
        result = {
            "ok": False,
            "mode": "safety",
            "label": "safety_api_error",
            "text": f"Safety API error: {str(e)}",
            "det_conf": 0.0,
            "cls_conf": 0.0,
            "bbox": None,
            "got_det": False,
            "show_stable": False,
        }
        result.update(empty_audio_fields())
        return result


# =========================================================
# SCENE MODE - DÙNG OPENAI API + PCM AUDIO
# =========================================================
def infer_scene_mode(frame, client_id: str, force_refresh: bool = False):
    state = get_scene_state(client_id)
    now_ts = time.time()

    if openai_client is None:
        result = {
            "ok": False,
            "mode": "scene",
            "label": "scene_api_missing_key",
            "text": "Chua co OPENAI_API_KEY tren may tinh.",
            "det_conf": 0.0,
            "cls_conf": 0.0,
            "bbox": None,
            "got_det": False,
            "show_stable": False,
        }
        result.update(empty_audio_fields())
        return result

    age_ms = (now_ts - state.last_seen_ts) * 1000.0
    if (not force_refresh) and state.last_text and age_ms < SCENE_MIN_INTERVAL_MS:
        result = {
            "ok": True,
            "mode": "scene",
            "label": "scene_cached",
            "text": state.last_text,
            "det_conf": 0.0,
            "cls_conf": 0.0,
            "bbox": None,
            "got_det": False,
            "show_stable": True,
        }
        result.update(empty_audio_fields())
        return result

    try:
        text = call_openai_caption(frame, SCENE_PROMPT)
        text = clean_text(text, "Khong mo ta duoc canh.")
        state.last_text = text
        state.last_seen_ts = now_ts

        audio_fields = empty_audio_fields()
        if force_refresh or text != state.last_audio_text:
            audio_fields = pcm_audio_fields(
                audio_base64=text_to_pcm_base64(text),
                audio_id=f"scene_{client_id}_{int(now_ts * 1000)}",
            )
            state.last_audio_text = text

        result = {
            "ok": True,
            "mode": "scene",
            "label": "scene_ok",
            "text": text,
            "det_conf": 0.0,
            "cls_conf": 0.0,
            "bbox": None,
            "got_det": False,
            "show_stable": True,
        }
        result.update(audio_fields)
        return result

    except Exception as e:
        result = {
            "ok": False,
            "mode": "scene",
            "label": "scene_api_error",
            "text": f"Scene API error: {str(e)}",
            "det_conf": 0.0,
            "cls_conf": 0.0,
            "bbox": None,
            "got_det": False,
            "show_stable": False,
        }
        result.update(empty_audio_fields())
        return result


# =========================================================
# API NHẬN ẢNH TỪ KÍNH
# =========================================================
@app.post("/infer")
async def infer(
    client_id: str = Form("m400_01"),
    mode: str = Form("safety"),
    image: UploadFile = File(...),
    force_refresh: int = Form(0),
):
    start = time.time()
    raw = await image.read()
    frame = decode_upload_to_frame(raw)

    if frame is None:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "text": "bad image"}
        )

    with infer_lock:
        if mode == "money":
            result = infer_money_mode(frame, client_id)
        elif mode == "safety":
            result = infer_safety_mode(frame, client_id)
        elif mode == "scene":
            result = infer_scene_mode(frame, client_id, force_refresh=bool(force_refresh))
        else:
            result = {
                "ok": False,
                "mode": mode,
                "label": "invalid_mode",
                "text": f"unsupported mode: {mode}",
                "det_conf": 0.0,
                "cls_conf": 0.0,
                "bbox": None,
                "got_det": False,
                "show_stable": False,
            }
            result.update(empty_audio_fields())

    result["server_ms"] = int((time.time() - start) * 1000)
    result["client_id"] = client_id
    return result