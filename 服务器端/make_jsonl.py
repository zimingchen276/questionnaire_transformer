import json, random
from pathlib import Path

DATA_ROOT = Path("/root/autodl-tmp/.autodl/data_full")
OUT_DIR = Path("./dataset_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
random.seed(42)

SYSTEM_TEXT = (
"你是纸质调查问卷识别助手。输入为同一份问卷的多页图片（1-多页，页序可能不可靠）。\n"
"只根据图片中“可见信息”提取作答结果，输出严格 JSON（只输出JSON本体，不要任何解释文字/Markdown/代码块）。\n"
"\n"
"【作答判定】\n"
"1) 选中判定：✔/√/✅ 勾选、⭕画圈圈住选项或数字、■●涂黑填涂、清晰手写字母(A/B/C/...)或数字 -> 视为已选/已填。\n"
"2) 反例：印刷的圆点/括号/表格线/底纹/装饰符号不算作答；若笔迹很淡或模糊无法确认 -> 视为不确定。\n"
"\n"
"【冲突与多页合并】\n"
"3) 页序不可靠：不要假设输入顺序等于页码顺序。\n"
"4) 同一字段在多页/多处出现：以“更清晰且有明确作答痕迹”的为准；若冲突且无法判断先后 -> 输出空字符串\"\"。\n"
"5) 单选题出现多个选中：若可见取消痕迹（×/涂掉/写改/取消）则忽略被取消项；否则输出\"\"。\n"
"6) 多选题：输出所有明显选中的选项，用逗号分隔，例如 \"A,C\"；若无法确定是否多选 -> 输出\"\"。\n"
"\n"
"【缺失与不确定】\n"
"7) 未作答/看不清/遮挡/不确定：一律输出空字符串\"\"（禁止猜测、禁止补全、禁止编造）。\n"
"\n"
"【结构约束】\n"
"8) 若提供【目标JSON结构】(schema)：输出JSON的键结构必须与schema完全一致，严禁新增/缺失键；schema中的每个字段都必须出现。\n"
"9) 若schema为空{}：允许自由键，但仍必须输出单个JSON对象。\n"
"\n"
"【输出格式】\n"
"10) 输出必须以“{”开头，以“}”结尾；只输出JSON。\n"
)


IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

import re, ast

def _try_json_load(s: str):
    return json.loads(s)

#修复标注问题
def _fix_common_json_issues(s: str) -> str:
    s = s.replace("\ufeff", "").strip()
    s = re.sub(r'(")\s*\n(\s*")', r'\1,\n\2', s)
    s = re.sub(r",(\s*[}\]])", r"\1", s)

    return s

def _py_literal_fallback(s: str):
    obj = ast.literal_eval(s)
    if not isinstance(obj, (dict, list)):
        raise ValueError("literal_eval not dict/list")
    return obj

def load_answer(ans_path: Path):
    raw = ans_path.read_text(encoding="utf-8").strip()
    try:
        return _try_json_load(raw)
    except Exception:
        pass
    fixed = _fix_common_json_issues(raw)
    try:
        return _try_json_load(fixed)
    except Exception:
        pass
    try:
        return _py_literal_fallback(fixed)
    except Exception as e:
        raise ValueError(f"Bad answer file: {ans_path} | {e}")


def iter_samples_recursive(root: Path):
    """
    递归扫描：任何目录只要同时满足
      - 存在 答案.txt
      - 存在 >=1 张图片
    就认为是一个样本目录。
    """
    for d in root.rglob("*"):
        if not d.is_dir():
            continue
        ans = d / "答案.txt"
        if not ans.exists():
            continue
        imgs = sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
        if not imgs:
            continue
        sid = str(d.relative_to(root)).replace("\\", "/")
        yield sid, imgs, ans

def make_record(sample_id, img_paths, answer_json):
    user_content = [{"type":"text", "text": SYSTEM_TEXT + "\n请识别并输出该问卷的JSON："}]
    for ip in img_paths:
        user_content.append({"type":"image", "image": str(ip)})

    assistant_content = [{"type": "text", "text": json.dumps(answer_json, ensure_ascii=False)}]

    return {
        "id": sample_id,
        "messages": [
            {"role":"user", "content": user_content},
            {"role":"assistant", "content": assistant_content}
        ]
    }

all_samples = list(iter_samples_recursive(DATA_ROOT))
print("found samples:", len(all_samples))
if all_samples[:3]:
    print("example sample ids:", [s[0] for s in all_samples[:3]])

random.shuffle(all_samples)

n = len(all_samples)
if n == 0:
    print("\n[ERROR] 没找到任何样本。请检查：")
    print("1) DATA_ROOT 是否指向正确目录")
    print("2) 每个样本目录里是否确实叫 '答案.txt'（大小写/全角半角）")
    print("3) 图片扩展名是否在", IMG_EXTS)
    raise SystemExit(1)

n_val = max(1, int(n * 0.2))
val_samples = all_samples[:n_val]
train_samples = all_samples[n_val:]

def dump_jsonl(samples, out_path: Path, bad_log_path: Path):
    bad = 0
    with open(out_path, "w", encoding="utf-8") as f, open(bad_log_path, "w", encoding="utf-8") as badf:
        for sid, imgs, ans_path in samples:
            try:
                ans = load_answer(ans_path)
            except Exception as e:
                bad += 1
                badf.write(f"{sid}\t{ans_path}\t{e}\n")
                continue

            rec = make_record(sid, imgs, ans)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[dump] wrote {out_path} | bad_answers={bad} (logged in {bad_log_path})")


dump_jsonl(train_samples, OUT_DIR/"train.jsonl", OUT_DIR/"bad_train_answers.txt")
dump_jsonl(val_samples,   OUT_DIR/"val.jsonl",   OUT_DIR/"bad_val_answers.txt")


print("train:", len(train_samples), "val:", len(val_samples))
print("wrote:", OUT_DIR.resolve())
