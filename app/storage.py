from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS knowledge_bases (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  description TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  filename TEXT NOT NULL,
  media_type TEXT NOT NULL,
  source_uri TEXT NOT NULL DEFAULT '',
  sha256 TEXT NOT NULL,
  status TEXT NOT NULL,
  error TEXT NOT NULL DEFAULT '',
  char_count INTEGER NOT NULL DEFAULT 0,
  parent_count INTEGER NOT NULL DEFAULT 0,
  child_count INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(knowledge_base_id, sha256)
);

CREATE TABLE IF NOT EXISTS parent_chunks (
  id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  ordinal INTEGER NOT NULL,
  content TEXT NOT NULL,
  section_path TEXT NOT NULL DEFAULT '',
  page_number INTEGER,
  source_label TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS child_chunks (
  id TEXT PRIMARY KEY,
  parent_id TEXT NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  ordinal INTEGER NOT NULL,
  content TEXT NOT NULL,
  section_path TEXT NOT NULL DEFAULT '',
  page_number INTEGER,
  embedding TEXT NOT NULL DEFAULT '[]'
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
  chunk_id UNINDEXED,
  knowledge_base_id UNINDEXED,
  content,
  tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_knowledge_bases (
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  PRIMARY KEY(session_id, knowledge_base_id)
);

CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  role TEXT NOT NULL,
  mode TEXT NOT NULL DEFAULT 'qa',
  content TEXT NOT NULL,
  confidence REAL,
  refused INTEGER NOT NULL DEFAULT 0,
  trace_json TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS citations (
  id TEXT PRIMARY KEY,
  message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  child_chunk_id TEXT NOT NULL REFERENCES child_chunks(id) ON DELETE CASCADE,
  rank INTEGER NOT NULL,
  score REAL NOT NULL,
  quote TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
  id TEXT PRIMARY KEY,
  message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  rating INTEGER NOT NULL,
  comment TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS graph_nodes (
  id TEXT PRIMARY KEY,
  knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  label TEXT NOT NULL,
  node_type TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  source_count INTEGER NOT NULL DEFAULT 1,
  UNIQUE(knowledge_base_id, label, node_type)
);

CREATE TABLE IF NOT EXISTS graph_edges (
  id TEXT PRIMARY KEY,
  knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  source_node_id TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
  target_node_id TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
  relation TEXT NOT NULL,
  source_chunk_id TEXT NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
  confidence REAL NOT NULL DEFAULT 0.5,
  UNIQUE(source_node_id, target_node_id, relation, source_chunk_id)
);

CREATE TABLE IF NOT EXISTS processing_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  stage TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '',
  progress REAL NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_kb ON documents(knowledge_base_id);
CREATE INDEX IF NOT EXISTS idx_child_kb ON child_chunks(knowledge_base_id);
CREATE INDEX IF NOT EXISTS idx_parent_doc ON parent_chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_graph_nodes_kb ON graph_nodes(knowledge_base_id);
CREATE INDEX IF NOT EXISTS idx_graph_edges_kb ON graph_edges(knowledge_base_id);
"""


class Storage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
            if "source_uri" not in columns:
                conn.execute("ALTER TABLE documents ADD COLUMN source_uri TEXT NOT NULL DEFAULT ''")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock, self.connect() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    @staticmethod
    def rows(rows: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
        return [dict(row) for row in rows]

    def create_knowledge_base(self, name: str, description: str = "") -> dict[str, Any]:
        kb_id, now = new_id("kb"), utcnow()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO knowledge_bases(id,name,description,created_at,updated_at) VALUES(?,?,?,?,?)",
                (kb_id, name.strip(), description.strip(), now, now),
            )
        return self.get_knowledge_base(kb_id)

    def get_knowledge_base(self, kb_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute(
                """SELECT kb.*, COUNT(DISTINCT d.id) document_count,
                COUNT(DISTINCT c.id) chunk_count
                FROM knowledge_bases kb
                LEFT JOIN documents d ON d.knowledge_base_id=kb.id
                LEFT JOIN child_chunks c ON c.knowledge_base_id=kb.id
                WHERE kb.id=? GROUP BY kb.id""",
                (kb_id,),
            ).fetchone()
        if row is None:
            raise KeyError(kb_id)
        return dict(row)

    def list_knowledge_bases(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return self.rows(conn.execute(
                """SELECT kb.*, COUNT(DISTINCT d.id) document_count,
                COUNT(DISTINCT c.id) chunk_count
                FROM knowledge_bases kb
                LEFT JOIN documents d ON d.knowledge_base_id=kb.id
                LEFT JOIN child_chunks c ON c.knowledge_base_id=kb.id
                GROUP BY kb.id ORDER BY kb.updated_at DESC"""
            ))

    def update_knowledge_base(self, kb_id: str, name: str | None, description: str | None) -> dict[str, Any]:
        current = self.get_knowledge_base(kb_id)
        with self.transaction() as conn:
            conn.execute(
                "UPDATE knowledge_bases SET name=?, description=?, updated_at=? WHERE id=?",
                (name.strip() if name is not None else current["name"],
                 description.strip() if description is not None else current["description"], utcnow(), kb_id),
            )
        return self.get_knowledge_base(kb_id)

    def delete_knowledge_base(self, kb_id: str) -> None:
        with self.transaction() as conn:
            chunk_ids = [r[0] for r in conn.execute("SELECT id FROM child_chunks WHERE knowledge_base_id=?", (kb_id,))]
            if chunk_ids:
                conn.executemany("DELETE FROM chunk_fts WHERE chunk_id=?", [(i,) for i in chunk_ids])
            cursor = conn.execute("DELETE FROM knowledge_bases WHERE id=?", (kb_id,))
            if cursor.rowcount == 0:
                raise KeyError(kb_id)

    def create_document(self, kb_id: str, filename: str, media_type: str, sha256: str,
                        source_uri: str = "") -> dict[str, Any]:
        doc_id, now = new_id("doc"), utcnow()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO documents(id,knowledge_base_id,filename,media_type,source_uri,sha256,status,created_at,updated_at)
                VALUES(?,?,?,?,?,?,'queued',?,?)""",
                (doc_id, kb_id, filename, media_type, source_uri, sha256, now, now),
            )
        return self.get_document(doc_id)

    def find_document_by_hash(self, kb_id: str, sha256: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE knowledge_base_id=? AND sha256=?", (kb_id, sha256)
            ).fetchone()
        return dict(row) if row else None

    def get_document(self, doc_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if row is None:
            raise KeyError(doc_id)
        return dict(row)

    def list_documents(self, kb_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return self.rows(conn.execute(
                "SELECT * FROM documents WHERE knowledge_base_id=? ORDER BY created_at DESC", (kb_id,)
            ))

    def delete_document(self, doc_id: str) -> None:
        with self.transaction() as conn:
            chunk_ids = [r[0] for r in conn.execute("SELECT id FROM child_chunks WHERE document_id=?", (doc_id,))]
            if chunk_ids:
                conn.executemany("DELETE FROM chunk_fts WHERE chunk_id=?", [(item,) for item in chunk_ids])
            cursor = conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            if cursor.rowcount == 0:
                raise KeyError(doc_id)
            conn.execute(
                "DELETE FROM graph_nodes WHERE id NOT IN (SELECT source_node_id FROM graph_edges UNION SELECT target_node_id FROM graph_edges)"
            )

    def set_document_status(self, doc_id: str, status: str, *, error: str = "", **counts: int) -> None:
        allowed = {"char_count", "parent_count", "child_count"}
        parts, values = ["status=?", "error=?", "updated_at=?"], [status, error, utcnow()]
        for key, value in counts.items():
            if key in allowed:
                parts.append(f"{key}=?")
                values.append(int(value))
        values.append(doc_id)
        with self.transaction() as conn:
            conn.execute(f"UPDATE documents SET {', '.join(parts)} WHERE id=?", values)

    def add_processing_event(self, doc_id: str, stage: str, detail: str, progress: float) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO processing_events(document_id,stage,detail,progress,created_at) VALUES(?,?,?,?,?)",
                (doc_id, stage, detail, progress, utcnow()),
            )

    def list_processing_events(self, doc_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return self.rows(conn.execute(
                "SELECT stage,detail,progress,created_at FROM processing_events WHERE document_id=? ORDER BY id", (doc_id,)
            ))

    def replace_document_chunks(self, doc_id: str, parents: list[dict[str, Any]], children: list[dict[str, Any]]) -> None:
        with self.transaction() as conn:
            old_ids = [r[0] for r in conn.execute("SELECT id FROM child_chunks WHERE document_id=?", (doc_id,))]
            if old_ids:
                conn.executemany("DELETE FROM chunk_fts WHERE chunk_id=?", [(i,) for i in old_ids])
            conn.execute("DELETE FROM parent_chunks WHERE document_id=?", (doc_id,))
            conn.executemany(
                """INSERT INTO parent_chunks(id,document_id,knowledge_base_id,ordinal,content,section_path,page_number,source_label)
                VALUES(:id,:document_id,:knowledge_base_id,:ordinal,:content,:section_path,:page_number,:source_label)""", parents,
            )
            conn.executemany(
                """INSERT INTO child_chunks(id,parent_id,document_id,knowledge_base_id,ordinal,content,section_path,page_number,embedding)
                VALUES(:id,:parent_id,:document_id,:knowledge_base_id,:ordinal,:content,:section_path,:page_number,:embedding)""", children,
            )
            conn.executemany(
                "INSERT INTO chunk_fts(chunk_id,knowledge_base_id,content) VALUES(?,?,?)",
                [(c["id"], c["knowledge_base_id"], c["content"]) for c in children],
            )

    def all_child_chunks(self, kb_ids: list[str]) -> list[dict[str, Any]]:
        if not kb_ids:
            return []
        marks = ",".join("?" for _ in kb_ids)
        with self.connect() as conn:
            return self.rows(conn.execute(
                f"""SELECT c.*, p.content parent_content, p.source_label, d.filename,
                kb.name knowledge_base_name
                FROM child_chunks c JOIN parent_chunks p ON p.id=c.parent_id
                JOIN documents d ON d.id=c.document_id
                JOIN knowledge_bases kb ON kb.id=c.knowledge_base_id
                WHERE c.knowledge_base_id IN ({marks})""", kb_ids,
            ))

    def get_chunks(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        marks = ",".join("?" for _ in chunk_ids)
        with self.connect() as conn:
            rows = self.rows(conn.execute(
                f"""SELECT c.*, p.content parent_content, p.source_label, d.filename, kb.name knowledge_base_name
                FROM child_chunks c JOIN parent_chunks p ON p.id=c.parent_id
                JOIN documents d ON d.id=c.document_id
                JOIN knowledge_bases kb ON kb.id=c.knowledge_base_id
                WHERE c.id IN ({marks})""", chunk_ids,
            ))
        positions = {value: index for index, value in enumerate(chunk_ids)}
        return sorted(rows, key=lambda row: positions[row["id"]])

    def bm25_search(self, query: str, kb_ids: list[str], limit: int) -> list[dict[str, Any]]:
        if not query.strip() or not kb_ids:
            return []
        marks = ",".join("?" for _ in kb_ids)
        sql = f"""SELECT chunk_id, -bm25(chunk_fts) score
        FROM chunk_fts WHERE chunk_fts MATCH ? AND knowledge_base_id IN ({marks})
        ORDER BY bm25(chunk_fts) LIMIT ?"""
        try:
            with self.connect() as conn:
                return self.rows(conn.execute(sql, [query, *kb_ids, limit]))
        except sqlite3.OperationalError:
            safe = " OR ".join(token for token in query.replace('"', ' ').split() if token)
            if not safe:
                return []
            with self.connect() as conn:
                return self.rows(conn.execute(sql, [safe, *kb_ids, limit]))

    def create_session(self, title: str, kb_ids: list[str]) -> dict[str, Any]:
        session_id, now = new_id("session"), utcnow()
        with self.transaction() as conn:
            conn.execute("INSERT INTO sessions(id,title,created_at,updated_at) VALUES(?,?,?,?)", (session_id,title,now,now))
            conn.executemany(
                "INSERT INTO session_knowledge_bases(session_id,knowledge_base_id) VALUES(?,?)",
                [(session_id, kb_id) for kb_id in dict.fromkeys(kb_ids)],
            )
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                raise KeyError(session_id)
            data = dict(row)
            data["knowledge_base_ids"] = [r[0] for r in conn.execute(
                "SELECT knowledge_base_id FROM session_knowledge_bases WHERE session_id=?", (session_id,)
            )]
        return data

    def list_sessions(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            sessions = self.rows(conn.execute("SELECT * FROM sessions ORDER BY updated_at DESC"))
            for session in sessions:
                session["knowledge_base_ids"] = [r[0] for r in conn.execute(
                    "SELECT knowledge_base_id FROM session_knowledge_bases WHERE session_id=?", (session["id"],)
                )]
        return sessions

    def mount_session(self, session_id: str, kb_ids: list[str]) -> dict[str, Any]:
        with self.transaction() as conn:
            conn.execute("DELETE FROM session_knowledge_bases WHERE session_id=?", (session_id,))
            conn.executemany(
                "INSERT INTO session_knowledge_bases(session_id,knowledge_base_id) VALUES(?,?)",
                [(session_id, kb_id) for kb_id in dict.fromkeys(kb_ids)],
            )
            conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (utcnow(), session_id))
        return self.get_session(session_id)

    def add_message(self, session_id: str, role: str, content: str, *, mode: str = "qa",
                    confidence: float | None = None, refused: bool = False,
                    trace: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        message_id, now = new_id("msg"), utcnow()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO messages(id,session_id,role,mode,content,confidence,refused,trace_json,created_at)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (message_id, session_id, role, mode, content, confidence, int(refused), json.dumps(trace or [], ensure_ascii=False), now),
            )
            conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
        return {"id": message_id, "session_id": session_id, "role": role, "content": content,
                "mode": mode, "confidence": confidence, "refused": refused, "created_at": now}

    def add_citations(self, message_id: str, citations: list[dict[str, Any]]) -> None:
        with self.transaction() as conn:
            conn.executemany(
                "INSERT INTO citations(id,message_id,child_chunk_id,rank,score,quote) VALUES(?,?,?,?,?,?)",
                [(new_id("cite"), message_id, c["chunk_id"], i + 1, float(c["score"]), c["quote"])
                 for i, c in enumerate(citations)],
            )

    def list_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            messages = self.rows(conn.execute(
                "SELECT * FROM messages WHERE session_id=? ORDER BY created_at", (session_id,)
            ))
            for message in messages:
                message["trace"] = json.loads(message.pop("trace_json", "[]"))
                message["citations"] = self.rows(conn.execute(
                    """SELECT ci.rank,ci.score,ci.quote,c.page_number,c.section_path,d.filename,kb.name knowledge_base_name
                    FROM citations ci JOIN child_chunks c ON c.id=ci.child_chunk_id
                    JOIN documents d ON d.id=c.document_id JOIN knowledge_bases kb ON kb.id=c.knowledge_base_id
                    WHERE ci.message_id=? ORDER BY ci.rank""", (message["id"],)
                ))
        return messages

    def add_feedback(self, message_id: str, rating: int, comment: str) -> dict[str, Any]:
        feedback_id, now = new_id("feedback"), utcnow()
        with self.transaction() as conn:
            conn.execute("INSERT INTO feedback(id,message_id,rating,comment,created_at) VALUES(?,?,?,?,?)",
                         (feedback_id,message_id,rating,comment,now))
        return {"id": feedback_id, "message_id": message_id, "rating": rating, "comment": comment, "created_at": now}

    def upsert_graph_node(self, conn: sqlite3.Connection, kb_id: str, label: str, node_type: str,
                          description: str = "") -> str:
        row = conn.execute(
            "SELECT id FROM graph_nodes WHERE knowledge_base_id=? AND label=? AND node_type=?",
            (kb_id, label, node_type),
        ).fetchone()
        if row:
            conn.execute("UPDATE graph_nodes SET source_count=source_count+1 WHERE id=?", (row[0],))
            return str(row[0])
        node_id = new_id("node")
        conn.execute(
            "INSERT INTO graph_nodes(id,knowledge_base_id,label,node_type,description) VALUES(?,?,?,?,?)",
            (node_id, kb_id, label, node_type, description),
        )
        return node_id

    def replace_document_graph(self, doc_id: str, triples: list[dict[str, Any]]) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM graph_edges WHERE source_chunk_id IN (SELECT id FROM parent_chunks WHERE document_id=?)", (doc_id,))
            for triple in triples:
                source_id = self.upsert_graph_node(conn, triple["knowledge_base_id"], triple["source"], triple.get("source_type", "concept"))
                target_id = self.upsert_graph_node(conn, triple["knowledge_base_id"], triple["target"], triple.get("target_type", "concept"))
                conn.execute(
                    """INSERT OR IGNORE INTO graph_edges(id,knowledge_base_id,source_node_id,target_node_id,relation,source_chunk_id,confidence)
                    VALUES(?,?,?,?,?,?,?)""",
                    (new_id("edge"), triple["knowledge_base_id"], source_id, target_id,
                     triple["relation"], triple["source_chunk_id"], float(triple.get("confidence", 0.6))),
                )

    def graph(self, kb_ids: list[str], document_id: str | None = None, limit: int = 500) -> dict[str, Any]:
        if not kb_ids:
            return {"nodes": [], "edges": []}
        marks = ",".join("?" for _ in kb_ids)
        params: list[Any] = [*kb_ids]
        doc_filter = ""
        if document_id:
            doc_filter = " AND p.document_id=?"
            params.append(document_id)
        params.append(limit)
        with self.connect() as conn:
            edges = self.rows(conn.execute(
                f"""SELECT e.*, s.label source_label,s.node_type source_type,
                t.label target_label,t.node_type target_type,p.document_id,d.filename
                FROM graph_edges e JOIN graph_nodes s ON s.id=e.source_node_id
                JOIN graph_nodes t ON t.id=e.target_node_id
                JOIN parent_chunks p ON p.id=e.source_chunk_id
                JOIN documents d ON d.id=p.document_id
                WHERE e.knowledge_base_id IN ({marks}){doc_filter} LIMIT ?""", params,
            ))
            node_ids = list(dict.fromkeys([v for e in edges for v in (e["source_node_id"], e["target_node_id"])]))
            if not node_ids:
                return {"nodes": [], "edges": []}
            node_marks = ",".join("?" for _ in node_ids)
            nodes = self.rows(conn.execute(f"SELECT * FROM graph_nodes WHERE id IN ({node_marks})", node_ids))
        return {"nodes": nodes, "edges": edges}

    def stats(self) -> dict[str, int]:
        with self.connect() as conn:
            return {
                "knowledge_bases": conn.execute("SELECT COUNT(*) FROM knowledge_bases").fetchone()[0],
                "documents": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
                "chunks": conn.execute("SELECT COUNT(*) FROM child_chunks").fetchone()[0],
                "graph_nodes": conn.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0],
                "graph_edges": conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0],
                "sessions": conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
            }
