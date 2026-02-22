#源数据json标注存在问题，故尝试修复
import re, json, ast
from pathlib import Path

DATA_ROOT = Path("/root/autodl-tmp/data_full")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def iter_answer_files(root: Path):
    for d in root.rglob("*"):
        if d.is_dir():
            ans = d / "答案.txt"
            if ans.exists():
                imgs = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
                if imgs:
                    yield ans

def sanitize_text(s: str) -> str:
    s = s.replace("\ufeff", "")
    s = s.replace("\u00a0", " ")
    s = "".join(ch for ch in s if ch == "\n" or ch == "\t" or (ord(ch) >= 32))
    return s.strip()

def fix_common_json_issues(s: str) -> str:
    s = s.replace("\ufeff", "").replace("\u00a0", " ").strip()
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("：", ":").replace("，", ",")
    s = re.sub(r':\s*""\s*([0-9]+)\s*', r': "\1"', s)
    s = re.sub(r':\s*([0-9]+)\s*"\s*', r': "\1"', s)
    s = re.sub(r':\s*([0-9]+)\s*"\s*([,}\]])', r': "\1"\2', s)
    s = re.sub(r'(")\s*\n(\s*")', r'\1,\n\2', s)
    s = re.sub(r'(":\s*".*?")\s*\n(\s*")', r'\1,\n\2', s)
    s = re.sub(r",(\s*[}\]])", r"\1", s)

    return s


def parse_any(s: str):
    try:
        return json.loads(s)
    except Exception:
        pass
    s2 = fix_common_json_issues(s)
    try:
        return json.loads(s2)
    except Exception:
        pass
    try:
        obj = ast.literal_eval(s2)
        if isinstance(obj, (dict, list)):
            return obj
    except Exception:
        pass
    raise ValueError("cannot parse as json or python literal")

def main():
    ok = 0
    fixed = 0
    bad = 0
    bad_list = []

    for ans_path in iter_answer_files(DATA_ROOT):
        raw = ans_path.read_text(encoding="utf-8", errors="ignore")
        raw2 = sanitize_text(raw)

        try:
            obj = parse_any(raw2)
        except Exception:
            bad += 1
            bad_list.append(str(ans_path))
            continue

        new_txt = json.dumps(obj, ensure_ascii=False, indent=2)
        if new_txt.strip() != raw.strip():
            ans_path.write_text(new_txt, encoding="utf-8")
            fixed += 1
        ok += 1

    print(f"OK parse: {ok}, rewritten(fixed): {fixed}, still bad: {bad}")
    if bad_list:
        out = Path("./still_bad_answers.txt")
        out.write_text("\n".join(bad_list), encoding="utf-8")
        print("Wrote bad list to:", out.resolve())

if __name__ == "__main__":
    main()
