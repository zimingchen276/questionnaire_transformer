import base64
import json
import mimetypes
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
from PIL import Image
from io import BytesIO

def image_to_data_url(path: str, max_side: int = 1024, jpeg_quality: int = 85) -> str:
    """
    读取本地图片 -> 等比缩放(仅当长边>max_side) -> JPEG压缩 -> data URL
    """
    p = Path(path)

    # 1) 用 PIL 打开
    img = Image.open(p)

    # 2) 等比缩放：仅下采样（长边 > max_side 才缩）
    w, h = img.size
    m = max(w, h)

    scale = max_side / float(m)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    img = img.resize((new_w, new_h), Image.BICUBIC)

    # 3) 统一转 JPEG（问卷场景一般没透明通道需求）
    img = img.convert("RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)

    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"

def call_vision_chat_completions(
    base_url: str,
    prompt: str,
    image_paths: List[str],
    model: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.1,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    """
    Compatible with your FastAPI OpenAI-like endpoint:
    POST {base_url}/v1/chat/completions
    messages[].content is a list of {type:text} + {type:image_url,url:data:...}
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"

    content = [{"type": "text", "text": prompt}]
    for ip in image_paths:
        content.append({
            "type": "image_url",
            "image_url": {"url": image_to_data_url(ip)}
        })

    payload = {
        "model": model or "qwen25vl-lora",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }

    r = requests.post(url, json=payload, timeout=timeout_sec)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text}")

    return r.json()


def extract_assistant_text(resp: Dict[str, Any]) -> str:
    try:
        return resp["choices"][0]["message"]["content"]
    except Exception:
        return json.dumps(resp, ensure_ascii=False, indent=2)
