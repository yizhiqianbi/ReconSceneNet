from __future__ import annotations

import argparse
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional

import requests

try:
    from pipeline_utils import get_logger
except ImportError:
    import sys

    _CUR_DIR = os.path.abspath(os.path.dirname(__file__))
    _FALLBACK_DIR = os.path.abspath(os.path.join(_CUR_DIR, "..", "ansible"))
    if _FALLBACK_DIR not in sys.path:
        sys.path.append(_FALLBACK_DIR)
    from pipeline_utils import get_logger  # type: ignore

# server_url = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
# API_KEY = f64e5d17-8881-4974-a82a-5c7515273a72
# model= doubao-seed-1-6-flash-250828 
# print(response.choices[0])

def _default_prompt() -> str:
    return (
        """
You will receive two aligned inputs for the same view:
- Image #1: original (raw)
- Image #2: segmented (masked) — foreground kept; background is black or transparent.

Goal: Determine if the mask requires completion and classify the primary cause.

Key definitions (decide using Image #2 boundaries and content consistency with Image #1):
- occlusion: Foreground is internally missing due to other objects blocking it. The masked foreground does NOT have to touch the frame edge. Look for contours interrupted by non-target objects, overlapping edges, or target parts hidden behind other items.
- out_of_bounds: Foreground is truncated by the image frame (touches/bleeds to any image edge) implying missing content outside the field of view.

Tie-breaking:
- If both occlusion and out_of_bounds exist, set "type" to the cause that removes more of the target’s area. Record evidence for both in their respective fields.
- If uncertainty is high, favor occlusion only if there is a visible blocking object; otherwise prefer out_of_bounds.

Naming:
- tag: a single noun (lowercase, singular where possible), e.g., "mug", "bicycle".
- caption: 1 short sentence describing the target (appearance, pose, attributes), no background details.

What to extract:
- occlusion_by: list of occluding objects with optional position/size notes (e.g., "hand (top-right, small)", "tree branch (center, thin)").
- occlusion_descrip: list of how/where the target is blocked (e.g., "rim covered by hand", "left wheel hidden by curb").
- out_of_bounds flag and out_of_bounds_descrip: indicate edges touched and what parts are missing (e.g., "cropped at left and top; handle outside frame").

Constraints and formatting:
- Output JSON only (no prose). Follow the exact schema below.
- reason: ≤140 characters; state why completion is needed or why not.
- If needs_completion=false, set type=null and leave occlusion_by/occlusion_descrip empty; set out_of_bounds=false and out_of_bounds_descrip="".
- Avoid guesses for object names; use generic terms if unsure (e.g., "box", "person").

Schema (output exactly this structure):
{
  "needs_completion": boolean,
  "type": null | "occlusion" | "out_of_bounds",
  "reason": string,
  "tag": string,
  "caption": string,
  "occlusion_by": list[string],
  "occlusion_descrip": list[string],
  "out_of_bounds": boolean,
  "out_of_bounds_descrip": string,
  "boundary_touch_sides": list["left" | "right" | "top" | "bottom"],
  "confidence": number
}

Population rules for added fields:
- boundary_touch_sides: list all frame edges where the foreground mask touches.
- confidence: 0.0–1.0 reflecting certainty of the overall judgment.

"""
    ).strip()


@dataclass
class APIConfig:
    """Configuration for an OpenAI-compatible endpoint."""

    endpoint: str
    model: str
    api_key: Optional[str] = None
    timeout: int = 60
    extra_headers: Optional[Dict[str, str]] = None


@dataclass
class RunConfig:
    """Execution controls for concurrency and rate limiting."""

    concurrency: int = 1
    requests_per_minute: Optional[int] = None


class RateLimiter:
    """Thread-safe per-minute limiter suitable for a small worker pool."""

    def __init__(self, max_per_minute: Optional[int]):
        self.max_per_minute = max_per_minute if max_per_minute and max_per_minute > 0 else None
        if self.max_per_minute:
            import threading
            from collections import deque

            self._lock = threading.Lock()
            self._records = deque()
        else:
            self._lock = None
            self._records = None

    def acquire(self) -> None:
        if not self.max_per_minute:
            return
        assert self._lock is not None and self._records is not None
        while True:
            with self._lock:
                now = time.monotonic()
                while self._records and now - self._records[0] >= 60.0:
                    self._records.popleft()
                if len(self._records) < self.max_per_minute:
                    self._records.append(now)
                    return
                wait = 60.0 - (now - self._records[0])
            time.sleep(max(wait, 0.01))


def _load_prompt(prompt_file: Optional[str]) -> str:
    if not prompt_file:
        return _default_prompt()
    try:
        with open(os.path.expanduser(prompt_file), "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        logger = get_logger("stage_to_inpaint")
        logger.warning("Failed to read prompt file %s, fallback to default.", prompt_file)
        return _default_prompt()


def _encode_image_to_data_url(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    ext = os.path.splitext(path)[1].lower()
    if ext in (".png", ".apng"):
        mime = "image/png"
    else:
        # default to jpeg; works for jpg, jpeg, others still acceptable
        mime = "image/jpeg"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_message_text(resp: Dict) -> str:
    choices = resp.get("choices")
    if not choices:
        return json.dumps(resp, ensure_ascii=False)
    message = choices[0].get("message", {})
    content = message.get("content")
    if isinstance(content, list):
        text_parts: List[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in {"text", "output_text"} and "text" in part:
                text_parts.append(str(part["text"]))
        if text_parts:
            return "".join(text_parts)
    if isinstance(content, str):
        return content
    if "text" in message:
        return str(message["text"])
    return json.dumps(message, ensure_ascii=False)


def _try_parse_json(text: str) -> Optional[Dict]:
    snippet = text.strip()
    if not snippet:
        return None
    start = snippet.find("{")
    end = snippet.rfind("}")
    if start != -1 and end > start:
        snippet = snippet[start : end + 1]
    try:
        return json.loads(snippet)
    except Exception:
        return None


def _call_vlm_api(
    raw_path: str,
    masked_path: str,
    cfg: APIConfig,
    prompt_text: str,
    limiter: Optional[RateLimiter] = None,
) -> Dict:
    logger = get_logger("stage_to_inpaint")
    if not cfg.endpoint:
        return {"error": "missing_endpoint"}
    if not cfg.model:
        return {"error": "missing_model"}
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    if cfg.extra_headers:
        headers.update(cfg.extra_headers)

    try:
        raw_data_url = _encode_image_to_data_url(raw_path)
        masked_data_url = _encode_image_to_data_url(masked_path)
    except Exception as exc:
        logger.warning("Encode image failed: %s", exc)
        return {"error": f"encode_failed: {exc}"}

    payload = {
        "model": cfg.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": raw_data_url}},
                    {"type": "image_url", "image_url": {"url": masked_data_url}},
                ],
            }
        ],
        "temperature": 0.0,
    }

    try:
        if limiter:
            limiter.acquire()
        resp = requests.post(
            cfg.endpoint,
            headers=headers,
            json=payload,
            timeout=cfg.timeout,
        )
    except Exception as exc:
        logger.warning("Request failed: %s", exc)
        return {"error": f"request_failed: {exc}"}

    if resp.status_code != 200:
        detail = resp.text
        try:
            detail = json.dumps(resp.json(), ensure_ascii=False)
        except Exception:
            detail = resp.text
        logger.warning("API error %s: %s", resp.status_code, detail)
        return {"error": f"http_{resp.status_code}", "detail": detail}

    try:
        data = resp.json()
    except Exception as exc:
        logger.warning("Invalid JSON response: %s", exc)
        return {"error": f"invalid_json: {exc}"}

    text = _extract_message_text(data)
    parsed = _try_parse_json(text)
    result: Dict[str, object] = {"text": text}
    if parsed is not None:
        result["json"] = parsed
    return result


def _match_raw_image(raw_dir: str, stem: str) -> Optional[str]:
    for ext in (".jpg", ".jpeg", ".png"):
        cand = os.path.join(raw_dir, stem + ext)
        if os.path.isfile(cand):
            return cand
    return None


def _collect_for_object(
    obj_dir: str,
    mask_source: str,
    cfg: APIConfig,
    prompt_text: str,
    run_cfg: RunConfig,
    limiter: Optional[RateLimiter],
) -> List[Dict]:
    logger = get_logger("stage_to_inpaint")

    parts = obj_dir.strip(os.sep).split(os.sep)
    if len(parts) < 2:
        logger.warning("Skip invalid obj_dir %s", obj_dir)
        return []
    obj_id = parts[-1]
    scene_id = parts[-2]

    masked_dir = os.path.join(obj_dir, "masked_image", mask_source)
    raw_dir = os.path.join(obj_dir, "raw_jpg")
    if not os.path.isdir(masked_dir):
        return []

    names = [n for n in os.listdir(masked_dir) if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    names.sort()

    total = len(names)
    if total == 0:
        return []

    concurrency = max(1, run_cfg.concurrency)
    limiter_obj = limiter if limiter is not None else RateLimiter(run_cfg.requests_per_minute)
    ordered: List[Optional[Dict]] = [None] * total

    def process(idx: int, name: str) -> Dict:
        masked_path = os.path.join(masked_dir, name)
        stem, _ = os.path.splitext(name)
        timestamp = stem
        raw_path = _match_raw_image(raw_dir, stem) if os.path.isdir(raw_dir) else None

        record: Dict[str, object] = {
            "scene_id": scene_id,
            "obj_id": obj_id,
            "timestamp": timestamp,
            "item_id": f"{scene_id}/{obj_id}/{timestamp}",
        }

        logger.info(
            "[API] %s/%s object=%s (%d/%d) timestamp=%s",
            scene_id,
            obj_id,
            os.path.basename(obj_dir),
            idx + 1,
            total,
            timestamp,
        )

        if not raw_path:
            record["model_output"] = {"error": "raw_image_not_found"}
            logger.warning("[API] raw image missing for %s/%s/%s", scene_id, obj_id, timestamp)
            return record

        api_result = _call_vlm_api(raw_path, masked_path, cfg, prompt_text, limiter_obj)
        if "json" in api_result:
            record["model_output"] = api_result["json"]
        else:
            record["model_output"] = api_result.get("text") or api_result
        return record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = []
        for idx, name in enumerate(names):
            futures.append((idx, pool.submit(process, idx, name)))
        for idx, future in futures:
            ordered[idx] = future.result()

    return [rec for rec in ordered if rec is not None]


def run_to_inpaint_for_scene(
    scene_dir: str,
    out_root: str,
    mask_source: str = "sam_mask_sam2",
    api_endpoint: Optional[str] = None,
    api_model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_timeout: int = 60,
    prompt_file: Optional[str] = None,
    concurrency: Optional[int] = None,
    requests_per_minute: Optional[int] = None,
) -> None:
    """
    Iterate through all objects under a scene, call an OpenAI-format vision model,
    and persist per-scene outputs with only the required identifiers and model response.
    """
    logger = get_logger("stage_to_inpaint")
    logger.info("to_inpaint scene start: %s", scene_dir)

    endpoint = api_endpoint or os.getenv("TO_INPAINT_API_ENDPOINT", "")
    model = api_model or os.getenv("TO_INPAINT_API_MODEL", "")
    key = api_key or os.getenv("TO_INPAINT_API_KEY")
    extra_headers_env = os.getenv("TO_INPAINT_API_EXTRA_HEADERS", "")
    extra_headers: Optional[Dict[str, str]] = None
    if extra_headers_env:
        try:
            extra_headers = json.loads(extra_headers_env)
            if not isinstance(extra_headers, dict):
                raise ValueError("extra headers must be JSON object")
        except Exception as exc:
            logger.warning("Ignore invalid TO_INPAINT_API_EXTRA_HEADERS: %s", exc)
            extra_headers = None

    cfg = APIConfig(endpoint=endpoint, model=model, api_key=key, timeout=api_timeout, extra_headers=extra_headers)
    prompt_text = _load_prompt(prompt_file)

    env_concurrency = os.getenv("TO_INPAINT_CONCURRENCY")
    env_rpm = os.getenv("TO_INPAINT_REQUESTS_PER_MINUTE")

    concurrency_value: Optional[int] = None
    if env_concurrency:
        try:
            concurrency_value = int(env_concurrency)
        except ValueError as exc:
            logger.warning("Invalid TO_INPAINT_CONCURRENCY=%s (%s); fallback to defaults.", env_concurrency, exc)
    if concurrency is not None:
        concurrency_value = concurrency
    if concurrency_value is None or concurrency_value <= 0:
        concurrency_value = 1

    rpm_value: Optional[int] = None
    if env_rpm:
        try:
            rpm_value = int(env_rpm)
        except ValueError as exc:
            logger.warning("Invalid TO_INPAINT_REQUESTS_PER_MINUTE=%s (%s); ignoring.", env_rpm, exc)
    if rpm_value is not None and rpm_value <= 0:
        rpm_value = None
    if requests_per_minute is not None:
        rpm_value = requests_per_minute if requests_per_minute > 0 else None

    run_cfg = RunConfig(concurrency=concurrency_value, requests_per_minute=rpm_value)
    global_limiter = RateLimiter(rpm_value)

    is_obj_dir = os.path.isdir(os.path.join(scene_dir, "masked_image", mask_source))
    if is_obj_dir:
        obj_dirs = [scene_dir]
        scene_root = os.path.dirname(scene_dir)
    else:
        scene_root = scene_dir
        obj_dirs = []
        for name in sorted(os.listdir(scene_root)):
            p = os.path.join(scene_root, name)
            if os.path.isdir(os.path.join(p, "masked_image", mask_source)):
                obj_dirs.append(p)

    aggregated: List[Dict] = []
    for obj_dir in obj_dirs:
        aggregated.extend(_collect_for_object(obj_dir, mask_source, cfg, prompt_text, run_cfg, global_limiter))

    scene_id = os.path.basename(scene_root.rstrip(os.sep))
    out_root = os.path.expanduser(out_root)
    index_dir = os.path.join(out_root, "index")
    os.makedirs(index_dir, exist_ok=True)
    out_json = os.path.join(index_dir, f"scene_{scene_id}.json")

    try:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"scene": scene_id, "items": aggregated}, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.warning("write index failed: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inpaint classification via OpenAI-format API.")
    parser.add_argument("scene_dir", help="Path to scene directory or specific object directory.")
    parser.add_argument("out_root", help="Directory where output index files are written.")
    parser.add_argument("--mask-source", default="sam_mask_sam2", help="Masked image subdirectory name.")
    parser.add_argument("--api-endpoint", default=None, help="API endpoint URL.")
    parser.add_argument("--api-model", default=None, help="Model identifier.")
    parser.add_argument("--api-key", default=None, help="API key; fallback to TO_INPAINT_API_KEY env.")
    parser.add_argument("--api-timeout", type=int, default=60, help="HTTP timeout in seconds.")
    parser.add_argument("--prompt-file", default=None, help="Custom prompt file.")
    parser.add_argument("--concurrency", type=int, default=None, help="Number of parallel requests (default from env or 1).")
    parser.add_argument(
        "--requests-per-minute",
        type=int,
        default=None,
        help="Global request cap per minute; unset to disable additional throttling.",
    )
    args = parser.parse_args()

    run_to_inpaint_for_scene(
        scene_dir=os.path.expanduser(args.scene_dir),
        out_root=os.path.expanduser(args.out_root),
        mask_source=args.mask_source,
        api_endpoint=args.api_endpoint,
        api_model=args.api_model,
        api_key=args.api_key,
        api_timeout=args.api_timeout,
        prompt_file=args.prompt_file,
        concurrency=args.concurrency,
        requests_per_minute=args.requests_per_minute,
    )


if __name__ == "__main__":
    main()
