from pathlib import Path
import os
import sqlite3
import threading
import time
import uuid


class DiskFrameCache:
    def __init__(self, root, limit_bytes):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = int(limit_bytes)
        if self.limit <= 0:
            raise ValueError('Cache capacity must be positive')
        self.lock = threading.Lock()
        self.touches = {}
        self.last_flush = time.monotonic()
        self.db = sqlite3.connect(self.root/'index.sqlite3', check_same_thread=False, timeout=30)
        self.db.execute('CREATE TABLE IF NOT EXISTS frames (name TEXT PRIMARY KEY, episode TEXT, size INTEGER, used REAL)')
        self.db.execute('CREATE INDEX IF NOT EXISTS frames_episode ON frames(episode)')
        self.db.execute('CREATE INDEX IF NOT EXISTS frames_used ON frames(used)')
        self.db.execute('CREATE TABLE IF NOT EXISTS usage (id INTEGER PRIMARY KEY, bytes INTEGER)')
        self.db.execute('INSERT OR IGNORE INTO usage VALUES (1,0)')
        self.db.execute('CREATE TRIGGER IF NOT EXISTS add_usage AFTER INSERT ON frames BEGIN UPDATE usage SET bytes=bytes+NEW.size WHERE id=1; END')
        self.db.execute('CREATE TRIGGER IF NOT EXISTS remove_usage AFTER DELETE ON frames BEGIN UPDATE usage SET bytes=bytes-OLD.size WHERE id=1; END')
        with self.db:
            self.db.execute('UPDATE usage SET bytes=(SELECT COALESCE(SUM(size),0) FROM frames) WHERE id=1')
            names = {p.name for p in self.root.glob('*.jpg')}
            for name, in self.db.execute('SELECT name FROM frames').fetchall():
                if name not in names:
                    self.db.execute('DELETE FROM frames WHERE name=?', (name,))
            self._evict(0)
        indexed = {row[0] for row in self.db.execute('SELECT name FROM frames')}
        for path in self.root.glob('*.jpg'):
            if path.name not in indexed:
                path.unlink(missing_ok=True)
        for path in self.root.glob('*.tmp'):
            if time.time()-path.stat().st_mtime > 3600:
                path.unlink(missing_ok=True)

    def _evict(self, incoming):
        total = self.db.execute('SELECT bytes FROM usage WHERE id=1').fetchone()[0]
        if total+incoming <= self.limit:
            return
        self._flush_touches()
        for name, size in self.db.execute('SELECT name,size FROM frames ORDER BY used').fetchall():
            if total+incoming <= self.limit:
                break
            (self.root/name).unlink(missing_ok=True)
            self.db.execute('DELETE FROM frames WHERE name=?', (name,))
            total -= size

    def get(self, episode, index):
        name = f'{episode}_{index}.jpg'
        with self.lock, self.db:
            row = self.db.execute('SELECT name FROM frames WHERE name=?', (name,)).fetchone()
            if row is None:
                return None
            try:
                image = (self.root/name).read_bytes()
            except FileNotFoundError:
                self.db.execute('DELETE FROM frames WHERE name=?', (name,))
                return None
            self.touches[name] = time.time()
            return image

    def put(self, episode, index, image):
        if len(image) > self.limit:
            return
        name = f'{episode}_{index}.jpg'
        with self.lock, self.db:
            if self.db.execute('SELECT 1 FROM frames WHERE name=?', (name,)).fetchone():
                return
            self._evict(len(image))
            temporary = self.root/(uuid.uuid4().hex+'.tmp')
            try:
                temporary.write_bytes(image)
                os.replace(temporary, self.root/name)
                self.db.execute('INSERT INTO frames VALUES (?,?,?,?)', (name, episode, len(image), time.time()))
            finally:
                temporary.unlink(missing_ok=True)

    def contains(self, episode, index):
        with self.lock:
            return self.db.execute('SELECT 1 FROM frames WHERE name=?', (f'{episode}_{index}.jpg',)).fetchone() is not None

    def _flush_touches(self):
        self.db.executemany('UPDATE frames SET used=? WHERE name=?',
                            [(used, name) for name, used in self.touches.items()])
        self.touches.clear()
        self.last_flush = time.monotonic()

    def stats(self, episode, indices=None):
        with self.lock, self.db:
            if time.monotonic()-self.last_flush >= 30:
                self._flush_touches()
            if indices is None:
                count = self.db.execute('SELECT COUNT(*) FROM frames WHERE episode=?', (episode,)).fetchone()[0]
            else:
                names = {f'{episode}_{index}.jpg' for index in indices}
                count = sum(name in names for name, in self.db.execute(
                    'SELECT name FROM frames WHERE episode=?', (episode,)))
            used = self.db.execute('SELECT bytes FROM usage WHERE id=1').fetchone()[0]
        return dict(cached=count, bytes=used, limit_bytes=self.limit)
