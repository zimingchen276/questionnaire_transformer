import base64, re
from io import BytesIO
from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch

from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import PeftModel

BASE_MODEL = "/root/models/Qwen2.5-VL-7B-Instruct"
LORA_DIR   = "/root/qwen25vl_lora_out"

DEVICE = "cuda"
DTYPE  = torch.bfloat16

app = FastAPI()

import json
import re

_SCHEMA_MARKER = "【目标JSON结构】"
_SPLIT_RE = re.compile(r"[、，,;；\s]+")

def try_parse_json(s: str):
    if not s:
        return None
    s2 = s.replace("\ufeff", "").strip()
    s2 = s2.replace(",}", "}").replace(",]", "]")
    try:
        return json.loads(s2)
    except Exception:
        pass
    first = s2.find("{")
    last = s2.rfind("}")
    if first != -1 and last != -1 and last > first:
        chunk = s2[first:last+1].strip()
        chunk = chunk.replace(",}", "}").replace(",]", "]")
        try:
            return json.loads(chunk)
        except Exception:
            return None
    return None

def extract_first_json_object(text: str) -> str | None:
    """
    从任意文本中提取第一段“括号平衡”的 JSON 对象 {...}
    能处理前后夹杂 system/user/解释文字/多段输出 的情况
    """
    if not text:
        return None
    s = text.replace("\ufeff", "")
    in_str = False
    esc = False
    depth = 0
    start = -1
    for i, ch in enumerate(s):
        if start == -1:
            if ch == "{":
                start = i
                depth = 1
            continue

        # 已经进入 { ... } 之后
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        else:
            if ch == '"':
                in_str = True
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i+1].strip()
    return None

def strict_json_only(text: str) -> str:
    """
    抽取 + 解析 + 轻微修复（尾逗号）；
    若仍失败，返回 "{}" 兜底（保证客户端永远拿到合法 JSON）
    """
    chunk = extract_first_json_object(text) or text.strip()
    chunk = chunk.replace(",}", "}").replace(",]", "]")
    try:
        obj = json.loads(chunk)
        return json.dumps(obj, ensure_ascii=False, indent=2)
    except Exception:
        return "{}"


def extract_schema_from_prompt(prompt: str):
    if not prompt:
        return None
    idx = prompt.rfind(_SCHEMA_MARKER)
    if idx < 0:
        return None
    tail = prompt[idx + len(_SCHEMA_MARKER):]
    first = tail.find("{")
    last = tail.rfind("}")
    if first < 0 or last < 0 or last <= first:
        return None
    chunk = tail[first:last+1].strip()
    return try_parse_json(chunk)

def sanitize_leaf_value_generic(v):
    """
    方案A：不写死选项集合，不校验 1-5，只做：
    - None/空 -> ""
    - strip
    - 多选统一分隔符为 '、'（去重保序）
    """
    if v is None:
        return ""
    if not isinstance(v, str):
        v = str(v)
    v = v.strip()
    if v == "":
        return ""
    parts = [p.strip() for p in _SPLIT_RE.split(v) if p.strip()]
    if len(parts) <= 1:
        return v
    uniq = []
    for p in parts:
        if p not in uniq:
            uniq.append(p)
    return "、".join(uniq)

def align_to_schema(schema, output):
    """
    递归对齐：只保留 schema 中存在的键；缺失补默认；leaf 用 sanitize_leaf_value_generic。
    schema 的叶子在你的模板里通常用 "" 作为占位。
    """
    if not isinstance(schema, dict):
        return sanitize_leaf_value_generic(output)

    if not isinstance(output, dict):
        output = {}

    clean = {}
    for k, sub_schema in schema.items():
        if isinstance(sub_schema, dict):
            clean[k] = align_to_schema(sub_schema, output.get(k))
        else:
            clean[k] = sanitize_leaf_value_generic(output.get(k, ""))
    return clean


# ---------- utils ----------
_data_url_re = re.compile(r"^data:(.*?);base64,(.*)$")

def data_url_to_pil(url: str) -> Image.Image:
    m = _data_url_re.match(url.strip())
    if not m:
        raise ValueError("image_url.url 不是 data URL")
    b64 = m.group(2)
    raw = base64.b64decode(b64)
    img = Image.open(BytesIO(raw)).convert("RGB")
    return img

# ---------- openai-like schemas ----------
class ChatReq(BaseModel):
    model: str | None = None
    messages: list
    max_tokens: int | None = 1024
    temperature: float | None = 0.1

# ---------- load model once ----------
print("[serve] loading processor...")
processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)

print("[serve] loading base model...")
base = AutoModelForVision2Seq.from_pretrained(
    BASE_MODEL,
    torch_dtype=DTYPE,
    device_map="auto",
    trust_remote_code=True,
)

print("[serve] attaching LoRA...")
model = PeftModel.from_pretrained(base, LORA_DIR)
model.eval()

@app.post("/v1/chat/completions")
def chat_completions(req: ChatReq):
    try:
        user_msg = None
        for m in req.messages[::-1]:
            if m.get("role") == "user":
                user_msg = m
                break
        if not user_msg:
            raise ValueError("messages 中没有 user")

        content = user_msg.get("content")
        if not isinstance(content, list):
            raise ValueError("messages[].content 不是 list（需要 OpenAI-Vision 格式）")

        texts = []
        images = []
        for part in content:
            if part.get("type") == "text":
                texts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                url = part["image_url"]["url"]
                images.append(data_url_to_pil(url))

        prompt = "\n".join([t for t in texts if t.strip()]).strip()
        if not prompt:
            raise ValueError("prompt 为空")

        #用 Qwen2.5-VL 的 chat template 自动插入 <image> token
        mm_content = [{"type": "text", "text": prompt}] + [{"type": "image", "image": im} for im in images]
        messages = [{"role": "user", "content": mm_content}]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = processor(
            text=[text],
            images=images,        # 多图直接传list
            return_tensors="pt",
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}


        gen = model.generate(
            **inputs,
            max_new_tokens=int(req.max_tokens or 1024),
            do_sample=False,
        )

        out = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()

        schema = extract_schema_from_prompt(prompt)

        #先把模型输出强制规整成
        out_json = strict_json_only(out)
        obj = try_parse_json(out_json)

        #如果schema存在，则对齐schema
        if isinstance(schema, dict) and obj is not None:
            # schema 是 {} 的话，按规则模型只能输出 {}，直接返回 {}
            if len(schema) == 0:
                out_clean = "{}"
            else:
                clean_obj = align_to_schema(schema, obj)
                out_clean = json.dumps(clean_obj, ensure_ascii=False, indent=2)
        else:
            # schema 不存在/解析失败：仍保证是合法 JSON
            out_clean = out_json


        # 返回out_clean而不是out
        return {
            "id": "chatcmpl-qwen25vl",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": out_clean},
                "finish_reason": "stop"
            }],
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
