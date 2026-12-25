import time
import os
import secrets
import aiosqlite
from app.config import Preferences

TASKS = ("timers", "alarms", "reminders")


class Database:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dir = cfg.data_dir

    async def start(self):
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        self.db = await aiosqlite.connect(self.dir/"universe.sqlite", isolation_level=None)
        self.db.row_factory = aiosqlite.Row
        await self.db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA secure_delete=ON;
        CREATE TABLE IF NOT EXISTS profiles(id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE IF NOT EXISTS preferences(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY, content TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY, content TEXT, todo INTEGER);
        CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY, started REAL);
        CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, conversation TEXT, role TEXT, content TEXT);
        """)
        for table in TASKS:
            await self.db.execute(f"CREATE TABLE IF NOT EXISTS {table}(id INTEGER PRIMARY KEY, due REAL, label TEXT, done INTEGER DEFAULT 0)")
        await self.db.execute("INSERT OR IGNORE INTO profiles VALUES (1,?)", (self.cfg.owner_name,))
        path = self.dir/"owner-code.txt"
        if not path.exists():
            with path.open("x") as file:
                file.write(f"{secrets.randbelow(100_000_000):08d}\n")
        os.chmod(path, 0o600)
        self.code = path.read_text().strip()
        record = await self.rows("SELECT value FROM settings WHERE key='device'")
        prefs = Preferences.model_validate_json(record[0]["value"]) if record else Preferences(
            language=self.cfg.default_language, city=self.cfg.weather_city, mic=self.cfg.microphone_enabled)
        prefs.research &= self.cfg.enable_web_search
        prefs.memory &= self.cfg.enable_memory
        prefs.camera &= self.cfg.enable_camera
        return prefs

    async def rows(self, sql, args=()):
        async with self.db.execute(sql, args) as cursor:
            return [dict(row) for row in await cursor.fetchall()]

    async def save(self, prefs):
        await self.db.execute("INSERT OR REPLACE INTO settings VALUES ('device',?)", (prefs.model_dump_json(),))

    async def schedule(self, table, due, label):
        if table not in TASKS:
            raise ValueError()
        await self.db.execute(f"INSERT INTO {table}(due,label) VALUES(?,?)", (due, label))

    async def tasks(self, due_only=False):
        result = []
        for table in TASKS:
            rows = await self.rows(f"SELECT id,due,label FROM {table} WHERE done=0 AND due<=? ORDER BY due",
                                   (time.time() if due_only else 1e12,))
            result.extend(dict(row, kind=table) for row in rows)
        return sorted(result, key=lambda row: row["due"])

    async def acknowledge(self, event):
        if event["kind"] in TASKS:
            await self.db.execute(f"UPDATE {event['kind']} SET done=1 WHERE id=?", (event["id"],))

    async def history(self, conversation, question, answer):
        await self.db.execute("INSERT OR IGNORE INTO conversations VALUES (?,?)", (conversation, time.time()))
        await self.db.executemany("INSERT INTO messages(conversation,role,content) VALUES(?,?,?)",
                                  [(conversation,"user",question), (conversation,"assistant",answer)])

    async def forget(self, group):
        tables = {"history": ("conversations", "messages"), "memories": ("memories",),
                  "all": ("conversations","messages","memories","notes","preferences","settings",*TASKS)}
        if group == "last":
            await self.db.execute("DELETE FROM memories WHERE id=(SELECT max(id) FROM memories)")
        else:
            for table in tables[group]:
                await self.db.execute(f"DELETE FROM {table}")
        await self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    async def close(self):
        await self.db.close()
