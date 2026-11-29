"""Unit tests for the LocalFhirStore (SQLite offline-first persistence).

These tests verify that the local FHIR store correctly:

    1. Persists observations to SQLite and retrieves them.
    2. Tracks MQTT publication status (published vs unpublished).
    3. Supports idempotent upserts (INSERT OR REPLACE).
    4. Returns correct counts and unpublished observation lists.
"""

import json
import os
import tempfile
import pytest
from src.local_store import LocalFhirStore


_INSERT_RAW = (
    "INSERT INTO observations "
    "(run_id, id, subject_id, timestamp, fhir_json, mqtt_published, created_at) "
    "VALUES ('run-test', {}, 'u1', ?, '{{}}', {}, ?)"
)


@pytest.fixture
def temp_store():
    """Creates a LocalFhirStore backed by a temporary SQLite file.

    The database file is automatically cleaned up after the test completes.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_observations.db")
        store = LocalFhirStore(db_path=db_path)
        yield store
        store.close()


def test_save_and_count(temp_store):
    """Verifies that saving an observation increments the total count."""
    assert temp_store.count_all() == 0

    temp_store.save_observation(
        observation_id="obs-user-01-w0",
        subject_id="user-01",
        timestamp="2026-01-01T10:00:00Z",
        fhir_json='{"resourceType": "Observation", "id": "obs-user-01-w0"}',
        mqtt_published=False,
    )

    assert temp_store.count_all() == 1


def test_unpublished_observations(temp_store):
    """Verifies that unpublished observations are returned correctly."""
    temp_store.save_observation(
        observation_id="obs-01",
        subject_id="user-01",
        timestamp="2026-01-01T10:00:00Z",
        fhir_json='{"id": "obs-01"}',
        mqtt_published=False,
    )
    temp_store.save_observation(
        observation_id="obs-02",
        subject_id="user-01",
        timestamp="2026-01-01T10:00:01Z",
        fhir_json='{"id": "obs-02"}',
        mqtt_published=True,
    )

    unpublished = temp_store.get_unpublished_observations()
    assert len(unpublished) == 1
    assert unpublished[0][0] == "obs-01"


def test_mark_as_published(temp_store):
    """Verifies that marking an observation as published updates its status."""
    temp_store.save_observation(
        observation_id="obs-03",
        subject_id="user-01",
        timestamp="2026-01-01T10:00:00Z",
        fhir_json='{"id": "obs-03"}',
        mqtt_published=False,
    )

    assert len(temp_store.get_unpublished_observations()) == 1

    temp_store.mark_as_published("obs-03")

    assert len(temp_store.get_unpublished_observations()) == 0


def test_idempotent_upsert(temp_store):
    """Verifies that saving the same observation ID twice does not duplicate rows."""
    temp_store.save_observation(
        observation_id="obs-04",
        subject_id="user-01",
        timestamp="2026-01-01T10:00:00Z",
        fhir_json='{"id": "obs-04", "version": 1}',
        mqtt_published=False,
    )
    temp_store.save_observation(
        observation_id="obs-04",
        subject_id="user-01",
        timestamp="2026-01-01T10:00:00Z",
        fhir_json='{"id": "obs-04", "version": 2}',
        mqtt_published=True,
    )

    assert temp_store.count_all() == 1
    # The latest insert should have overwritten the first.
    unpublished = temp_store.get_unpublished_observations()
    assert len(unpublished) == 0  # Now marked as published


def test_lgpd_delete_subject_data(temp_store):
    """Verifies that LGPD Art. 18, VI deletion purges all observations for a subject."""
    temp_store.save_observation("obs-1", "user-01", "2026-01-01T10:00:00Z", "{}", False)
    temp_store.save_observation("obs-2", "user-01", "2026-01-01T10:00:01Z", "{}", True)
    temp_store.save_observation("obs-3", "user-02", "2026-01-01T10:00:02Z", "{}", True)

    assert temp_store.count_all() == 3

    deleted = temp_store.delete_subject_data("user-01")
    assert deleted == 2
    assert temp_store.count_all() == 1

    # Remaining record must belong to user-02
    cursor = temp_store.conn.execute("SELECT subject_id FROM observations")
    assert cursor.fetchone()[0] == "user-02"


def test_lgpd_purge_old_published_observations(temp_store):
    """Verifies that LGPD Art. 16 storage limitation purges only old published records."""
    from datetime import datetime, timezone, timedelta

    old_date = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    recent_date = datetime.now(timezone.utc).isoformat()

    # Old published record (should be purged)
    temp_store.conn.execute(
        _INSERT_RAW.format("'old-pub'", 1),
        (old_date, old_date),
    )
    # Old UNPUBLISHED record (should NOT be purged, zero data loss guarantee)
    temp_store.conn.execute(
        _INSERT_RAW.format("'old-unpub'", 0),
        (old_date, old_date),
    )
    # Recent published record (should NOT be purged, within retention)
    temp_store.conn.execute(
        _INSERT_RAW.format("'rec-pub'", 1),
        (recent_date, recent_date),
    )
    temp_store.conn.commit()

    assert temp_store.count_all() == 3

    purged = temp_store.purge_old_published_observations(retention_days=7)
    assert purged == 1
    assert temp_store.count_all() == 2

    # Remaining records must be old-unpub and rec-pub
    cursor = temp_store.conn.execute("SELECT id FROM observations ORDER BY id")
    ids = [row[0] for row in cursor.fetchall()]
    assert ids == ["old-unpub", "rec-pub"]



# ---------------------------------------------------------------------------
# Per-run accumulation (a new gateway execution must not erase the previous one)
# ---------------------------------------------------------------------------

import sqlite3
from datetime import datetime, timedelta, timezone


def _run(db_path, run_id, n=3, published=True):
    store = LocalFhirStore(db_path=db_path, run_id=run_id)
    store.save_observation("device-tgam-headband-01", "user-01", "2026-11-30T21:00:00Z", '{"resourceType":"Device"}', False)
    for i in range(n):
        store.save_observation(f"obs-user-01-w{i}", "user-01", f"2026-11-30T21:00:0{i}Z", f'{{"run":"{run_id}","w":{i}}}', False)
        if published:
            store.mark_as_published(f"obs-user-01-w{i}")
    return store


def test_second_run_does_not_overwrite_first(tmp_path):
    db = str(tmp_path / "obs.db")
    s1 = _run(db, "run-A"); s1.close()
    s2 = _run(db, "run-B")
    assert s2.count_all() == 8          # 2 runs x (1 device + 3 observations)
    assert s2.count_run("run-A") == 4
    assert s2.count_run() == 4
    payloads = [r[0] for r in s2.conn.execute(
        "SELECT fhir_json FROM observations WHERE id = 'obs-user-01-w0' ORDER BY run_id")]
    assert payloads == ['{"run":"run-A","w":0}', '{"run":"run-B","w":0}']
    runs = [r[0] for r in s2.list_runs()]
    assert runs == ["run-A", "run-B"]
    s2.close()


def test_default_run_ids_are_unique(tmp_path):
    db = str(tmp_path / "obs.db")
    a = LocalFhirStore(db_path=db)
    b = LocalFhirStore(db_path=db)
    assert a.run_id != b.run_id and a.run_id.startswith("run-")
    a.save_observation("obs-x-w0", "x", "t", "{}")
    b.save_observation("obs-x-w0", "x", "t", "{}")
    assert b.count_all() == 2
    a.close(); b.close()


def test_mark_as_published_is_scoped_to_run(tmp_path):
    db = str(tmp_path / "obs.db")
    s1 = _run(db, "run-A", published=False); s1.close()
    s2 = _run(db, "run-B", published=False)
    s2.mark_as_published("obs-user-01-w0")
    rows = dict(s2.conn.execute(
        "SELECT run_id, mqtt_published FROM observations WHERE id = 'obs-user-01-w0'").fetchall())
    assert rows == {"run-A": 0, "run-B": 1}
    s2.mark_as_published("obs-user-01-w0", run_id="run-A")
    assert len([r for r in s2.get_unpublished_observations() if r[0] == "obs-user-01-w0"]) == 0
    s2.close()


def test_retention_purges_expired_runs_keeps_recent(tmp_path):
    db = str(tmp_path / "obs.db")
    old = _run(db, "run-old"); old.close()
    conn = sqlite3.connect(db)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    conn.execute("UPDATE observations SET created_at = ? WHERE run_id = 'run-old'", (old_ts,))
    conn.commit(); conn.close()
    recent = _run(db, "run-new")
    purged = recent.purge_old_published_observations(retention_days=7)
    assert purged == 3                          # published old observations
    assert recent.count_run("run-old") == 1     # old unpublished Device row kept by default
    assert recent.count_run("run-new") == 4
    purged_all = recent.purge_old_published_observations(retention_days=7, include_unpublished=True)
    assert purged_all == 1
    assert [r[0] for r in recent.list_runs()] == ["run-new"]
    recent.close()


def test_migrates_single_key_schema(tmp_path):
    db = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TABLE observations (id TEXT PRIMARY KEY, subject_id TEXT NOT NULL,
        timestamp TEXT NOT NULL, fhir_json TEXT NOT NULL, mqtt_published INTEGER DEFAULT 0,
        created_at TEXT NOT NULL)""")
    conn.execute("INSERT INTO observations VALUES ('obs-u-w0','u','t','{}',1,'2026-11-28T00:00:00+00:00')")
    conn.commit(); conn.close()
    store = LocalFhirStore(db_path=db, run_id="run-new")
    store.save_observation("obs-u-w0", "u", "t", '{"new":1}')
    assert store.count_all() == 2
    assert store.count_run("legacy") == 1
    assert {r[0] for r in store.list_runs()} == {"legacy", "run-new"}
    store.close()
