import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional


@dataclass
class Project:
    name: str = "未命名项目"
    server_url: str = "http://127.0.0.1:8000"
    model: str = "仅调试使用"
    outline_text: str = ""
    schema: Dict[str, Any] = None
    meta: Dict[str, Any] = None

    custom_prompt: str = ""
    image_paths: List[str] = None
    last_result_text: str = ""
    last_result_json: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["image_paths"] = d["image_paths"] or []
        d["last_result_json"] = d["last_result_json"] or {}
        d["schema"] = d.get("schema") or {}
        d["meta"] = d.get("meta") or {}
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Project":
        p = Project()
        p.name = d.get("name", p.name)
        p.server_url = d.get("server_url", p.server_url)
        p.model = d.get("model", p.model)
        p.outline_text = d.get("outline_text", "")
        p.custom_prompt = d.get("custom_prompt", "")
        p.image_paths = d.get("image_paths", []) or []
        p.last_result_text = d.get("last_result_text", "")
        p.last_result_json = d.get("last_result_json", {}) or {}
        p.schema = d.get("schema", {}) or {}
        p.meta = d.get("meta", {}) or {}
        return p


def save_project(path: str, project: Project):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(project.to_dict(), f, ensure_ascii=False, indent=2)


def load_project(path: str) -> Project:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return Project.from_dict(d)
