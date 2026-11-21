"""Apply only request-history storage changes to the staged-return replay."""

import ast
import os
import pickle
import sqlite3
from collections.abc import MutableMapping

import staged_returns


class DiskContexts(MutableMapping):
    """Exact, disk-backed symbolic contexts with SQLite's bounded page cache."""

    def __init__(self, path):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA synchronous=OFF")
        self.db.execute("PRAGMA cache_size=-2048")
        self.db.execute(
            "CREATE TABLE contexts (session TEXT, context TEXT, tokens BLOB, "
            "PRIMARY KEY (session, context)) WITHOUT ROWID"
        )

    def __getitem__(self, key):
        row = self.db.execute(
            "SELECT tokens FROM contexts WHERE session=? AND context=?", key
        ).fetchone()
        if row is None:
            raise KeyError(key)
        return pickle.loads(row[0])

    def __contains__(self, key):
        return self.db.execute(
            "SELECT 1 FROM contexts WHERE session=? AND context=?", key
        ).fetchone() is not None

    def __setitem__(self, key, tokens):
        self.db.execute(
            "INSERT OR REPLACE INTO contexts VALUES (?, ?, ?)",
            (*key, pickle.dumps(tokens, protocol=5)),
        )

    def __delitem__(self, key):
        if not self.db.execute(
            "DELETE FROM contexts WHERE session=? AND context=?", key
        ).rowcount:
            raise KeyError(key)

    def __iter__(self):
        return iter(self.db.execute("SELECT session, context FROM contexts"))

    def __len__(self):
        return self.db.execute("SELECT count(*) FROM contexts").fetchone()[0]


def attach_bounded_history(cell, plane, path):
    assert not cell.history_store.contexts
    cell.history_store.contexts = DiskContexts(path)
    complete_step = plane.complete_step
    abort_request = plane.abort_request

    def complete(step, now, **flags):
        result = complete_step(step, now, **flags)
        for rid in step.schedule.finished_request_ids:
            if rid not in plane.scheduler.requests:
                plane.histories.pop(rid, None)
        return result

    def abort(rid):
        result = abort_request(rid)
        if rid not in plane.scheduler.requests:
            plane.histories.pop(rid, None)
        return result

    plane.complete_step = complete
    plane.abort_request = abort


def retained(cells, planes):
    return {
        cid: {
            "completed": len(cell._completed),
            "completed_input_histories": len(cell._completed.intersection(planes[cid].histories)),
            "input_history_count": len(planes[cid].histories),
            "session_context_count": len(cell.history_store.contexts),
        }
        for cid, cell in cells.items()
    }


def transform(source, variant, window, static_comm=False):
    source = staged_returns.transform(source, variant, window, static_comm)
    replace = staged_returns.replace_once
    if os.environ.get("ASTER_HISTORY_PROBE") == "1":
        source = replace(source, " rpc_env=dict(", """
 source_rows=[r for r in source_rows if 23400<=r['arrival_time_s']<23700]
 rpc_env=dict(""")
        source = replace(source, "primary.end=Time(args.horizon)", "primary.end=Time(23760)")
    source = replace(
        source, " result['cells']={",
        " from bounded_history_replay import retained\n"
        " result['retained_histories']=retained(cells,planes)\n"
        " result['cells']={",
    )
    if os.environ.get("ASTER_HISTORY_CONTROL") != "1":
        source = replace(
            source, "  from day1_history import attach",
            "  from bounded_history_replay import attach_bounded_history\n"
            "  attach_bounded_history(cell,plane,out.with_suffix('.'+cid+'.contexts.sqlite'))\n"
            "  from day1_history import attach",
        )
    ast.parse(source)
    return source


if __name__ == "__main__":
    staged_returns.runner.transform = transform
    staged_returns.runner.main()
