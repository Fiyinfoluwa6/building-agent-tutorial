"""Persist conversation state per thread_id so an agent survives restarts and can resume."""
import json
import sqlite3
import time


class SqliteCheckpointer:
    def __init__(self, path: str = "agent_state.sqlite"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS checkpoints(
            thread_id TEXT, seq INTEGER, ts REAL, messages TEXT, PRIMARY KEY(thread_id, seq))""")
        self.db.commit()

    def save(self, thread_id: str, messages: list[dict]) -> int:
        row = self.db.execute("SELECT COALESCE(MAX(seq), 0) FROM checkpoints WHERE thread_id=?",
                              (thread_id,)).fetchone()
        seq = row[0] + 1
        self.db.execute("INSERT INTO checkpoints VALUES (?,?,?,?)",
                        (thread_id, seq, time.time(), json.dumps(messages)))
        self.db.commit()
        return seq

    def load(self, thread_id: str, seq: int | None = None) -> list[dict]:
        """Latest checkpoint, or a specific one (time travel). Empty list for a new thread."""
        q, a = ("SELECT messages FROM checkpoints WHERE thread_id=? AND seq=?", (thread_id, seq)) if seq else (
            "SELECT messages FROM checkpoints WHERE thread_id=? ORDER BY seq DESC LIMIT 1", (thread_id,))
        row = self.db.execute(q, a).fetchone()
        return json.loads(row[0]) if row else []
