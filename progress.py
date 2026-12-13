import contextlib
import datetime
import hashlib
import json
import os
import sqlite3
from pathlib import Path

folder = Path(os.getenv("SPRECH_DATA", "data"))
folder.mkdir(mode=0o700, parents=True, exist_ok=True)
dbfile = folder / "progress.sqlite3"
course = json.loads(Path("course.json").read_text())
items = {f"{i}-{k}": r for i, g in enumerate(course) for k, r in enumerate(g["rows"])}


def key(p):
    if isinstance(p, list) and len(p) == 2 and all(type(v) == int for v in p):
        s = "%s-%s" % tuple(p)
        if s in items:
            return s


@contextlib.contextmanager
def tx():
    with contextlib.closing(sqlite3.connect(dbfile, timeout=10)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db


with tx() as db:
    db.execute("create table if not exists prefs(k text primary key,v text)")
    db.execute("create table if not exists done(k text primary key)")
    db.execute(
        "create table if not exists attempts(id integer primary key autoincrement, data text, legacy text unique)"
    )
    db.execute("create table if not exists migrated(hash text primary key)")
os.chmod(dbfile, 0o600)


def pref(db, k, v, overwrite=True):
    db.execute(
        ("insert or replace" if overwrite else "insert or ignore")
        + " into prefs values (?,?)",
        (k, json.dumps(v)),
    )


def snapshot(db):
    return dict(
        prefs={k: json.loads(v) for k, v in db.execute("select * from prefs")},
        done=[a[0] for a in db.execute("select k from done") if a[0] in items],
        logs=[
            json.loads(a[0])
            for a in db.execute("select data from attempts order by id desc limit 50")
        ],
    )


def trim(db):
    db.execute(
        "delete from attempts where id not in (select id from attempts order by id desc limit 50)"
    )


def progress(d):
    with tx() as db:
        if d.get("action") == "load":
            old = d.get("old", {})
            for k in old.get("done", []):
                if isinstance(k, str) and k in items:
                    db.execute("insert or ignore into done values (?)", (k,))
            if key(old.get("last")):
                pref(db, "last", old["last"], False)
            for log in reversed(old.get("logs", [])[:50]):
                if (
                    not isinstance(log, list)
                    or len(log) != 4
                    or not isinstance(log[3], list)
                ):
                    continue
                raw = json.dumps(log)
                h = hashlib.sha256(raw.encode()).hexdigest()
                if db.execute(
                    "insert or ignore into migrated values (?)", (h,)
                ).rowcount:
                    db.execute(
                        "insert into attempts(data,legacy) values (?,?)", (raw, h)
                    )
            trim(db)
        elif d.get("action") == "clear":
            db.execute("delete from attempts")
        elif d.get("action") == "save":
            if key(d.get("last")):
                pref(db, "last", d["last"])
            for k, allowed in [
                ("speed", ["95", "120", "155"]),
                ("loops", ["1", "3", "5"]),
                ("delay", ["0", "3", "5", "10"]),
            ]:
                if d.get(k) in allowed:
                    pref(db, k, d[k])
            return {"ok": True}
        else:
            raise ValueError("Unknown progress request")
        return snapshot(db)


def attempt(d, r):
    with tx() as db:
        k = key(d.get("place"))
        if k and r["heard"] and items[k]["de"] == d["target"].strip():
            db.execute("insert or ignore into done values (?)", (k,))
        log = [
            d["target"],
            r["heard"],
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            r["changes"],
        ]
        db.execute("insert into attempts(data) values (?)", (json.dumps(log),))
        trim(db)
        return snapshot(db)
