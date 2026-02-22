import torch, json
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

BASE = "models/Qwen2.5-VL-7B-Instruct"
LORA = "/root/qwen25vl_lora_out"

processor = AutoProcessor.from_pretrained(BASE, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(model, LORA)
model.eval()

def load_and_resize(path, max_side=1024):
    img = Image.open(path).convert("RGB")
    w,h = img.size
    scale = max_side / max(w,h)
    if scale < 1:
        img = img.resize((int(w*scale), int(h*scale)))
    return img

def run(images, prompt_text):
    content = [{"type":"image","image": im} for im in images] + [{"type":"text","text": prompt_text}]
    messages = [{"role":"user","content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            temperature=0.0,
        )
    ans = processor.batch_decode(out, skip_special_tokens=True)[0]
    return ans

if __name__ == "__main__":
    img_paths = [
        # "/root/问卷数据集/20/5a8bad32a2ae466cef80befccf1e405d.jpg",
        # "/root/问卷数据集/20/cc58a5e4f42416cefad51a011b0519fd.jpg",
        "/root/认知情绪调节量表_01.jpg",
    ]
    images = [load_and_resize(p, 1024) for p in img_paths]

    prompt = """你将看到一份纸质问卷图片（可能多页）。
请严格输出JSON，不要输出任何多余文字。
字段名必须来自题干原文；选择题输出选项文本；量表题输出数字；未填写输出空字符串。
"""
    print(run(images, prompt))
