import json
import re
from typing import Dict, Any, Tuple

# ====== 1) 默认基础提示词（你原来的 DEFAULT_PROMPT） ======
DEFAULT_PROMPT = """你是纸质调查问卷识别助手。输入为同一份问卷的多页图片（可能1-多页）。
【强制规则】
1) 只输出 JSON，不要输出任何解释文字。
2) 你将看到一个【目标JSON结构】(schema)。你的输出 JSON 的“键结构”必须与 schema 完全一致：
   - schema 里有哪些键（包括顶层键/分区键/题目键），你就只能输出这些键；
   - 严禁新增任何 schema 中不存在的键（例如你自作主张补“第二部分/量表二/测评二”等）。
3) 对于 schema 中存在但图片里看不清/未填写/无法确认的字段：输出空字符串 ""，严禁猜测。
4) 多选允许用分隔符表达（如 “A、C” 或 “A，C” 或 “A,C” 或 “A C”）；如果无法确定是否多选，同样输出 ""（不要猜）。
"""

# ====== 2) ✅ 新增：默认判定规则块（固定拼在提示词前面） ======
DEFAULT_RULES_KB = """【填写判定规则（通用）】
1) 选择题选中判定：✅勾选 / ⭕画圈 / ■●涂黑填涂 / 明显划线强调 / 明显箭头指向 -> 视为“选中”（箭头/下划线置信度略低）。
2) 单选题冲突：若出现多个选中
   - 若可见取消痕迹（×、涂掉、写“不选/改/取消”）：忽略被取消项，以最后未取消项为准；
   - 若无法判定先后：该字段输出为空。
3) 多选题：所有明显选中且未被取消的选项以及填写均要被当作答案输出；若出现“全选/都选”：按其语义输出（例如 choices="全部" 或 all=true，具体按模板字段约定）。
4) 量表题（如 0-4 / 1-5）：
   - 勾选/画圈/涂黑落在哪个数字格 -> 取该数字；
   - 若写了手写数字且清晰 -> 以手写数字为准；
   - 标记落在两格之间 -> 取更靠近者；仍不确定输出"（不确定）"并写入 _uncertain；
   - 没有填写 -> 输出""。
5) 填空/开放题：识别手写内容；若涂改，优先未被划掉/未大面积涂黑者；若两段都像有效内容，全部输出并标注"（可能有涂改）"，并写入 _uncertain。
6) 输出约束：只输出JSON。无法判断/未填写输出空字符串 "" 或 null（按字段类型一致）；有冲突则输出并记录 _uncertain 数组。"""

# ====== 3) outline 解析逻辑（保持不变） ======
def parse_outline(text: str) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """
    Parse outline -> (schema_dict, meta_dict)
    schema_dict is a nested dict where leaf fields are set to "" (placeholder).
    meta_dict stores @k=v lines.
    """
    meta = {}
    schema: Dict[str, Any] = {}
    current_section = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        if line.startswith("@"):
            m = re.match(r"^@([^=]+)=(.*)$", line)
            if m:
                meta[m.group(1).strip()] = m.group(2).strip()
            continue

        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            title = line[level:].strip()
            if level == 1:
                current_section = title
                schema.setdefault(current_section, {})
            else:
                if current_section is None:
                    current_section = "未命名"
                    schema.setdefault(current_section, {})
                schema[current_section].setdefault(title, {})
                current_section = f"{current_section}::{title}"
            continue

        # field line
        if current_section is None:
            current_section = "默认"
            schema.setdefault(current_section, {})

        if "::" in current_section:
            sec, sub = current_section.split("::", 1)
            schema.setdefault(sec, {}).setdefault(sub, {})
            schema[sec][sub][line] = ""
        else:
            schema.setdefault(current_section, {})
            schema[current_section][line] = ""

    return schema, meta

# ====== 4) ✅ 核心改动：build_prompt 固定拼入 DEFAULT_RULES_KB ======
def build_prompt(outline_text: str, custom_base_prompt: str | None) -> str:
    """
    生成最终提示词：
    base_prompt（默认或自定义）
    + 默认判定规则块（固定）
    + （可选）用户补充信息
    + （可选）目标JSON结构
    """
    base = (custom_base_prompt or "").strip() or DEFAULT_PROMPT

    # ✅ 关键：规则块固定拼进去（永远生效）
    prompt = base.strip() + "\n\n" + DEFAULT_RULES_KB.strip()

    outline_text = (outline_text or "").strip()
    if not outline_text:
        # 用户没填结构时，直接返回 base + rules
        return prompt + "\n\n【最终要求】只输出JSON，不要输出解释文字。"

    schema, meta = parse_outline(outline_text)
    schema_json = json.dumps(schema, ensure_ascii=False, indent=2)

    # 用户补充信息（@页数= / @填答方式= ...）
    if meta:
        meta_lines = ["【补充信息】"]
        for k, v in meta.items():
            meta_lines.append(f"- {k}: {v}")
        prompt += "\n\n" + "\n".join(meta_lines)

    # 目标结构
    prompt += (
        "\n\n【目标JSON结构】请严格按以下结构输出对应答案（只输出JSON本体，不要包裹解释）：\n"
        + schema_json
    )

    # 最终强调
    prompt += "\n\n【最终要求】只输出JSON，不要输出解释文字；字段名必须与目标结构一致；如不确定按规则输出并写入 _uncertain。"
    return prompt

def build_prompt_from_schema(schema: Dict[str, Any], meta: Dict[str, str], custom_base_prompt: str | None) -> str:
    base = (custom_base_prompt or "").strip() or DEFAULT_PROMPT

    prompt = base.strip() + "\n\n" + DEFAULT_RULES_KB.strip()

    if meta:
        meta_lines = ["【补充信息】"]
        for k, v in meta.items():
            if v is None or str(v).strip() == "":
                continue
            meta_lines.append(f"- {k}: {v}")
        prompt += "\n\n" + "\n".join(meta_lines)

    schema_json = json.dumps(schema or {}, ensure_ascii=False, indent=2)
    prompt += "\n\n【目标JSON结构】请严格按以下结构输出对应答案（只输出JSON本体，不要包裹解释）：\n" + schema_json
    prompt += "\n\n【最终要求】只输出JSON，不要输出解释文字；字段名必须与目标结构一致；如不确定按规则输出并写入 _uncertain。"
    return prompt

