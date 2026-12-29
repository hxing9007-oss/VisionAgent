"""Transactional, additive migrations shared by the desktop and isolated evaluations."""
BASE_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS tasks (
        id TEXT PRIMARY KEY, updated REAL NOT NULL, body TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS events (
        seq INTEGER PRIMARY KEY, task TEXT, kind TEXT NOT NULL, detail TEXT NOT NULL, at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS events_by_task ON events(task,seq)",
    """CREATE TABLE IF NOT EXISTS changes (
        seq INTEGER PRIMARY KEY, task TEXT NOT NULL, op TEXT NOT NULL, old TEXT, new TEXT NOT NULL,
        digest TEXT NOT NULL, state TEXT NOT NULL
    )""",
    "CREATE TABLE IF NOT EXISTS preferences (name TEXT PRIMARY KEY, value TEXT NOT NULL)",
)


MIGRATIONS = (
    (
        """CREATE TABLE kb_docs(id TEXT PRIMARY KEY, source_key TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
           digest TEXT UNIQUE NOT NULL, size INTEGER NOT NULL, updated REAL NOT NULL, notes TEXT NOT NULL,
           model TEXT NOT NULL, coverage TEXT NOT NULL)""",
        """CREATE TABLE kb_chunks(id INTEGER PRIMARY KEY, doc TEXT REFERENCES kb_docs(id) ON DELETE CASCADE,
           seq INTEGER NOT NULL, location TEXT NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL,
           hash TEXT NOT NULL, alert TEXT NOT NULL, UNIQUE(doc,seq))""",
        "CREATE INDEX kb_by_hash ON kb_chunks(hash)",
        """CREATE TABLE kb_vectors(model TEXT NOT NULL, hash TEXT NOT NULL, dim INTEGER NOT NULL, data BLOB NOT NULL,
           PRIMARY KEY(model,hash))""",
        """CREATE TABLE kb_snapshot(model TEXT PRIMARY KEY, revision TEXT NOT NULL,
           dim INTEGER NOT NULL, rows INTEGER NOT NULL, ids BLOB NOT NULL, data BLOB NOT NULL, digest TEXT NOT NULL)""",
        """CREATE TABLE memories(id TEXT PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL, fingerprint TEXT UNIQUE NOT NULL,
           source TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, expires REAL, model TEXT, vector BLOB)""",
        "CREATE INDEX memories_expiry ON memories(expires)",
        "CREATE TABLE conversation_summaries(chat TEXT PRIMARY KEY, before_id TEXT NOT NULL, content TEXT NOT NULL)",
        """CREATE TABLE mcp_servers(id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, url TEXT NOT NULL, root TEXT NOT NULL,
           timeout INTEGER NOT NULL, enabled INTEGER NOT NULL, revision TEXT NOT NULL, tools TEXT NOT NULL,
           allowed TEXT NOT NULL, updated REAL NOT NULL)""",
        """CREATE TABLE policy_events(id INTEGER PRIMARY KEY, at REAL NOT NULL, origin TEXT NOT NULL,
           decision TEXT NOT NULL, rule TEXT NOT NULL, ref TEXT NOT NULL)""",
        """CREATE TABLE model_usage(id INTEGER PRIMARY KEY, at REAL NOT NULL, role TEXT NOT NULL,
           model TEXT NOT NULL, backend TEXT NOT NULL, status TEXT NOT NULL, ms INTEGER NOT NULL,
           input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, error TEXT)""",
        "CREATE INDEX usage_by_model ON model_usage(model,role,at)",
        "CREATE TABLE experiment_runs(id TEXT PRIMARY KEY, created REAL NOT NULL, result TEXT NOT NULL)",
    ),
    (
        "CREATE TABLE kb_revision(id INTEGER PRIMARY KEY CHECK(id=1),generation INTEGER NOT NULL)",
        "INSERT INTO kb_revision VALUES(1,0)",
    ),
)


def migrate(connection):
    connection.execute("BEGIN IMMEDIATE")
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version<0:
        raise RuntimeError("数据库版本无效，已停止迁移")
    if version>len(MIGRATIONS):
        raise RuntimeError("数据库由更新版本创建，请使用匹配版本，未降级数据库")
    # executescript() would commit the pending transaction before running its SQL.
    # Include bootstrap tables in the same rollback boundary as versioned migrations.
    for sql in BASE_SCHEMA:
        connection.execute(sql)
    for index in range(version,len(MIGRATIONS)):
        for sql in MIGRATIONS[index]:
            connection.execute(sql)
        connection.execute(f"PRAGMA user_version={index+1}")
    if connection.execute("PRAGMA foreign_key_check").fetchone():
        raise RuntimeError("数据库关联校验失败，迁移已回滚")
