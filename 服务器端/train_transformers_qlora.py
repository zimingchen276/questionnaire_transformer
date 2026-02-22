import json
from dataclasses import dataclass
from typing import List, Dict, Any

import torch
from torch.utils.data import Dataset

from PIL import Image

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from transformers import Qwen2_5_VLForConditionalGeneration

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

import os
from peft import PeftModel


MODEL_PATH = "/root/models/Qwen2.5-VL-7B-Instruct"
TRAIN_JSONL = "/root/dataset_out/train.jsonl"
VAL_JSONL = "/root/dataset_out/val.jsonl"
OUT_DIR = "/root/qwen25vl_lora_out"
RESUME_LORA_DIR = os.environ.get("RESUME_LORA_DIR", "")

MAX_LEN = 4096  # OOM 就降到 3072


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


class QwenVLMJsonlDataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.rows = read_jsonl(jsonl_path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        msgs = row["messages"]

        # messages:
        # user: content is list of {"type":"text"} + {"type":"image","image": path}
        user_content = msgs[0]["content"]
        assistant_content = msgs[1]["content"]
        assistant_text = ""
        for c in assistant_content:
            if c.get("type") == "text":
                assistant_text += c.get("text", "")

        # extract images + user instruction text
        images = []
        user_text_parts = []
        for c in user_content:
            if c.get("type") == "image":
                images.append(c["image"])
            elif c.get("type") == "text":
                user_text_parts.append(c.get("text", ""))

        user_text = "\n".join(user_text_parts).strip()

        return {
            "id": row.get("id", str(idx)),
            "user_text": user_text,
            "images": images,
            "assistant_text": assistant_text,
        }


@dataclass
class Collator:
    processor: Any
    tokenizer: Any
    max_len: int = 4096
    image_max_side: int = 1024

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        prompt_texts = []
        images_list = []

        for ex in batch:
            user_only_messages = [
                {"role": "user", "content": [{"type": "text", "text": ex["user_text"]}]}
            ]
            # 用 {"type":"image"} 占位，chat_template 会生成对应 image tokens
            MAX_IMAGES_PER_SAMPLE = 4
            imgs = (ex["images"] or [])[:MAX_IMAGES_PER_SAMPLE]

            if imgs:
                user_only_messages[0]["content"] = [{"type": "text", "text": ex["user_text"]}] + [
                    {"type": "image"} for _ in imgs
                ]

            prompt_text = self.processor.apply_chat_template(
                user_only_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_texts.append(prompt_text)

            def load_and_resize(path: str, max_side: int):
                img = Image.open(path).convert("RGB")
                w, h = img.size
                scale = max_side / max(w, h)
                if scale < 1.0:
                    img = img.resize((int(w * scale), int(h * scale)))
                return img

            pil_imgs = [load_and_resize(p, max_side=self.image_max_side) for p in imgs] if imgs else []
            images_list.append(pil_imgs)

        #先编码 prompt 得到每条 prompt_len
        enc_prompt = self.processor(
            text=prompt_texts,
            images=images_list,
            padding=True,
            return_tensors="pt",
        )
        prompt_lens = (enc_prompt["attention_mask"] == 1).sum(dim=1).tolist()

        #控制prompt长度
        MIN_ANS_TOKENS = 256
        MAX_PROMPT_LEN = self.max_len - MIN_ANS_TOKENS

        need_rebuild = False
        for i, ex in enumerate(batch):
            p_len = int(prompt_lens[i])
            if p_len <= MAX_PROMPT_LEN:
                continue

            # prompt超长则截断user_text（按 token 截断）
            user_ids = self.tokenizer.encode(ex["user_text"], add_special_tokens=False)

            # 估算需要砍掉多少token
            overflow = p_len - MAX_PROMPT_LEN
            keep = max(16, len(user_ids) - overflow - 16)  # 留点余量
            new_user_text = self.tokenizer.decode(user_ids[:keep], skip_special_tokens=True)

            # 重建该样本的prompt_text
            user_only_messages = [
                {"role": "user", "content": [{"type": "text", "text": new_user_text}]}
            ]
            if imgs:
                user_only_messages[0]["content"] = [{"type": "text", "text": new_user_text}] + [
                    {"type": "image"} for _ in imgs
                ]

            prompt_texts[i] = self.processor.apply_chat_template(
                user_only_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            # 同步更新 batch 里的 user_text，避免后续还用旧的
            ex["user_text"] = new_user_text
            need_rebuild = True

        # 如果有超长样本，重新 encode 一次 prompt，拿到新的 prompt_lens
        if need_rebuild:
            enc_prompt = self.processor(
                text=prompt_texts,
                images=images_list,
                padding=True,
                return_tensors="pt",
            )
            prompt_lens = (enc_prompt["attention_mask"] == 1).sum(dim=1).tolist()
        # 构造 full_text：只截断 assistant_text（用 tokenizer 截断到可用预算内）
        safe_full_texts = []
        for i, ex in enumerate(batch):
            p_len = int(prompt_lens[i])
            ans = ex.get("assistant_text", "") or ""

            # 给答案留一点余量
            available = self.max_len - p_len
            if available <= 8:
                # prompt 已经几乎塞满：不加答案
                safe_full_texts.append(prompt_texts[i])
                continue

            # 截断答案的 token 数，确保不会超过 available
            ans_ids = self.tokenizer.encode(ans, add_special_tokens=False)
            if len(ans_ids) > available:
                ans_ids = ans_ids[:available]
                ans = self.tokenizer.decode(ans_ids, skip_special_tokens=True)

            safe_full_texts.append(prompt_texts[i] + ans)

        #编码 full（仍然不使用 truncation=max_length！）
        enc_full = self.processor(
            text=safe_full_texts,
            images=images_list,
            padding=True,
            return_tensors="pt",
        )

        input_ids = enc_full["input_ids"]
        attn_mask = enc_full["attention_mask"]

        #labels：mask 掉 prompt 部分 + padding
        labels = input_ids.clone()
        for i in range(len(batch)):
            p_len = int(prompt_lens[i])
            seq_len = int((attn_mask[i] == 1).sum().item())

            # prompt 部分不算 loss
            if p_len >= seq_len:
                labels[i, :seq_len] = -100
            else:
                labels[i, :p_len] = -100

            # padding 不算 loss
            labels[i, attn_mask[i] == 0] = -100

        enc_full["labels"] = labels

        num_label_toks = (labels != -100).sum(dim=1).tolist()
        print("[debug] prompt_lens=", prompt_lens, "label_toks=", num_label_toks)

        return enc_full


def main():
    # 4bit QLoRA
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )

    #checkpointing 需要
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    try:
        model.enable_input_require_grads()
    except Exception:
        pass

    # 挂LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    if RESUME_LORA_DIR and os.path.isdir(RESUME_LORA_DIR):
        print("[resume] loading LoRA from:", RESUME_LORA_DIR)
        model = PeftModel.from_pretrained(model, RESUME_LORA_DIR, is_trainable=True)
    else:
        model = get_peft_model(model, lora_config)

    #确认一下确实有可训练参数
    try:
        model.print_trainable_parameters()
    except Exception:
        pass


    # model.print_trainable_parameters()

    train_ds = QwenVLMJsonlDataset(TRAIN_JSONL)
    val_ds = QwenVLMJsonlDataset(VAL_JSONL)

    args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=1e-4,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=200,
        save_steps=200,          
        save_total_limit=2,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True, 
        fp16=False,
        report_to=[],
        optim="paged_adamw_8bit",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )


    IMAGE_MAX_SIDE = int(os.environ.get("IMAGE_MAX_SIDE", "1024"))
    print(f"[cfg] IMAGE_MAX_SIDE={IMAGE_MAX_SIDE}")
    collator = Collator(
    processor=processor,
    tokenizer=tokenizer,
    max_len=MAX_LEN,
    image_max_side=IMAGE_MAX_SIDE,)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(OUT_DIR)
    print("Saved to:", OUT_DIR)
    metrics = trainer.evaluate()
    print("final eval:", metrics)



if __name__ == "__main__":
    main()
