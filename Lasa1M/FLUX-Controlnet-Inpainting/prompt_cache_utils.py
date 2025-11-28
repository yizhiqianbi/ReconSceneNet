import os, json, hashlib
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import torch

@dataclass
class PromptCacheEntry:
    # 必要：推理所需的五个张量
    prompt_embeds_path: str
    pooled_prompt_embeds_path: str
    negative_prompt_embeds_path: Optional[str]
    negative_pooled_prompt_embeds_path: Optional[str]
    text_ids_path: str

    # 元信息：用于一致性校验和复用判定
    meta: Dict[str, Any]

def _hash_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

def build_cache_key(
    base_model_id: str,
    clip_name: str,
    t5_name: str,
    prompt: str,
    prompt_2: Optional[str],
    negative_prompt: Optional[str],
    negative_prompt_2: Optional[str],
    max_sequence_length: int,
    lora_scale: Optional[float],
    tokenizer_max_length: int,
) -> str:
    payload = json.dumps({
        "base_model_id": base_model_id,
        "clip": clip_name,
        "t5": t5_name,
        "prompt": prompt,
        "prompt_2": prompt_2,
        "neg": negative_prompt,
        "neg2": negative_prompt_2,
        "max_seq_len": max_sequence_length,
        "lora_scale": lora_scale,
        "tokenizer_max_length": tokenizer_max_length,
    }, sort_keys=True, ensure_ascii=False)
    return _hash_str(payload)

def save_prompt_cache(
    cache_dir: str,
    key: str,
    tensors: Dict[str, torch.Tensor],
    meta: Dict[str, Any],
    dtype: torch.dtype = torch.float16,
) -> PromptCacheEntry:
    os.makedirs(cache_dir, exist_ok=True)

    # 全部移到 CPU 并转 dtype（减少显存 + 体积）
    cpu_tensors = {k: v.detach().to("cpu", dtype=dtype) for k, v in tensors.items()}

    names = {
        "prompt_embeds": f"{key}_prompt_embeds.pt",
        "pooled_prompt_embeds": f"{key}_pooled_prompt_embeds.pt",
        "negative_prompt_embeds": f"{key}_negative_prompt_embeds.pt",
        "negative_pooled_prompt_embeds": f"{key}_negative_pooled_prompt_embeds.pt",
        "text_ids": f"{key}_text_ids.pt",
    }

    paths = {}
    for k, fname in names.items():
        t = cpu_tensors.get(k, None)
        if t is None:
            paths[k] = None
            continue
        path = os.path.join(cache_dir, fname)
        torch.save(t, path)
        paths[k] = path

    entry = PromptCacheEntry(
        prompt_embeds_path=paths["prompt_embeds"],
        pooled_prompt_embeds_path=paths["pooled_prompt_embeds"],
        negative_prompt_embeds_path=paths["negative_prompt_embeds"],
        negative_pooled_prompt_embeds_path=paths["negative_pooled_prompt_embeds"],
        text_ids_path=paths["text_ids"],
        meta=meta,
    )
    with open(os.path.join(cache_dir, f"{key}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return entry

def load_prompt_cache(
    cache_dir: str,
    key: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[Dict[str, torch.Tensor]]:
    meta_path = os.path.join(cache_dir, f"{key}_meta.json")
    if not os.path.exists(meta_path):
        return None

    def _load(path):
        return torch.load(path, map_location="cpu").to(device=device, dtype=dtype)

    paths = {
        "prompt_embeds": os.path.join(cache_dir, f"{key}_prompt_embeds.pt"),
        "pooled_prompt_embeds": os.path.join(cache_dir, f"{key}_pooled_prompt_embeds.pt"),
        "negative_prompt_embeds": os.path.join(cache_dir, f"{key}_negative_prompt_embeds.pt"),
        "negative_pooled_prompt_embeds": os.path.join(cache_dir, f"{key}_negative_pooled_prompt_embeds.pt"),
        "text_ids": os.path.join(cache_dir, f"{key}_text_ids.pt"),
    }
    # 必要文件缺失则视为不存在
    if not (os.path.exists(paths["prompt_embeds"]) and os.path.exists(paths["pooled_prompt_embeds"]) and os.path.exists(paths["text_ids"])):
        return None

    out = {}
    for k, p in paths.items():
        if os.path.exists(p):
            out[k] = _load(p)
        else:
            out[k] = None
    return out
