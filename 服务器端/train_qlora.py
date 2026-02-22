import json
from datasets import load_dataset
from transformers import AutoProcessor, AutoTokenizer
from transformers import BitsAndBytesConfig
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
import torch

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
TRAIN_PATH = "./dataset_out/train.jsonl"
VAL_PATH = "./dataset_out/val.jsonl"
OUT_DIR = "./qwen25vl_lora_out"

# 4bit 量化
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

# LoRA 配置
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

ds_train = load_dataset("json", data_files=TRAIN_PATH, split="train")
ds_val = load_dataset("json", data_files=VAL_PATH, split="train")

def format_example(example):
    # TRL SFTTrainer 需要一个 text 字段，最简单方式：用模型自带 chat_template
    # 这里把 messages 转成一段 prompt 文本；图片由 processor 在 collate 中读取
    messages = example["messages"]
    # 注意：这里 content 内含 {"type":"image","image":"/path"} 这种结构
    # Qwen 的 processor 能处理这种 multimodal chat 内容
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": prompt}

ds_train = ds_train.map(format_example, remove_columns=ds_train.column_names)
ds_val = ds_val.map(format_example, remove_columns=ds_val.column_names)

# 训练配置：先跑 1~2 epoch 看效果
cfg = SFTConfig(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=2,
    learning_rate=2e-4,
    logging_steps=10,
    eval_steps=200,
    save_steps=200,
    save_total_limit=2,
    bf16=True,
    optim="paged_adamw_8bit",
    report_to=[],
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=ds_train,
    eval_dataset=ds_val,
    args=cfg,
    max_seq_length=4096,
)

trainer.train()
trainer.save_model(OUT_DIR)
print("saved to", OUT_DIR)
