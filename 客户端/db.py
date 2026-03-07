import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class DB:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init()

    def _init(self):
        cur = self.conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT (datetime('now')),
            project_name TEXT,
            image_paths TEXT,
            prompt TEXT,
            result_json TEXT
        )
        """)
        self.conn.commit()

    def add_record(self, project_name: str, image_paths: List[str], prompt: str, result_obj: Any) -> int:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO records(project_name,image_paths,prompt,result_json) VALUES(?,?,?,?)",
            (project_name, json.dumps(image_paths, ensure_ascii=False), prompt, json.dumps(result_obj, ensure_ascii=False))
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list_records(self, project_name: Optional[str] = None) -> List[sqlite3.Row]:
        cur = self.conn.cursor()
        if project_name:
            cur.execute("SELECT * FROM records WHERE project_name=? ORDER BY id DESC", (project_name,))
        else:
            cur.execute("SELECT * FROM records ORDER BY id DESC")
        return cur.fetchall()

    def delete_record(self, rid: int):
        cur = self.conn.cursor()
        cur.execute("DELETE FROM records WHERE id=?", (rid,))
        self.conn.commit()

    def update_result_json(self, rid: int, result_obj: Any):
        cur = self.conn.cursor()
        cur.execute("UPDATE records SET result_json=? WHERE id=?", (json.dumps(result_obj, ensure_ascii=False), rid))
        self.conn.commit()

    def rename_project(self, old_name: str, new_name: str) -> int:
        cur = self.conn.cursor()
        cur.execute(
            "UPDATE records SET project_name=? WHERE project_name=?",
            (new_name, old_name)
        )
        self.conn.commit()
        return cur.rowcount

    def get_record(self, rid: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        cur = self.conn.cursor()
        cur.execute("SELECT * FROM records WHERE id=?", (rid,))
        row = cur.fetchone()
        if not row:
            raise KeyError(rid)
        meta = dict(row)
        result = json.loads(row["result_json"]) if row["result_json"] else {}
        return meta, result

    def clear_all_records(self) -> int:
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(1) AS c FROM records")
        n = int(cur.fetchone()["c"])
        cur.execute("DELETE FROM records")
        self.conn.commit()
        return n

