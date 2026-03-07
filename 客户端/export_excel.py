from typing import Any, Dict, List, Tuple
from openpyxl import Workbook


def flatten_json(obj: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_json(v, p))
    elif isinstance(obj, list):
        # store list as JSON string to avoid exploding columns too much
        out[prefix or "list"] = str(obj)
    else:
        out[prefix or "value"] = obj
    return out


def export_records_to_excel(rows: List[Tuple[dict, dict]], out_path: str):
    """
    rows: list of (meta_dict, result_json_dict)
    """
    flat_rows = []
    all_cols = set()

    for meta, result in rows:
        flat = flatten_json(result)
        # include metadata
        flat["_id"] = meta.get("id")
        flat["_created_at"] = meta.get("created_at")
        flat["_project_name"] = meta.get("project_name")
        flat_rows.append(flat)
        all_cols.update(flat.keys())

    cols = sorted(all_cols)

    wb = Workbook()
    ws = wb.active
    ws.title = "records"

    ws.append(cols)
    for r in flat_rows:
        ws.append([r.get(c, "") for c in cols])

    wb.save(out_path)
