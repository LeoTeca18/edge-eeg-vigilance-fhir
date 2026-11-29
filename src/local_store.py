"""Local Gateway FHIR Store — Offline-First SQLite Persistence.

WHY THIS MODULE EXISTS
----------------------
Healthcare IoT systems must guarantee **zero data loss** — even when the
MQTT broker is unreachable due to network outages, container restarts, or
infrastructure failures.

This module implements a local SQLite-backed store that persists every
generated FHIR R4 Observation as a JSON document **before** it is published
to the MQTT broker.  This write-ahead strategy ensures that:

    1. Every clinical observation exists on disk immediately after creation.
    2. If MQTT publication fails, the observation is marked ``mqtt_published=0``
       and can be retried later by a sync mechanism.
    3. The complete audit trail is preserved locally on the edge gateway,
       satisfying the offline-first requirement of the IoHT architecture.

HOW IT WORKS
------------
``LocalFhirStore`` wraps a SQLite database with an ``observations`` table
and a ``runs`` table.  Every gateway execution gets its own ``run_id``
(generated automatically, or passed in), and rows are keyed by
``(run_id, id)``.  Observation IDs such as ``obs-<user>-w<idx>`` restart at
``w0`` on every execution; keying by run means a new execution no longer
overwrites the previous one (the history accumulates until the retention
policy removes it).

Each observation row stores:
    - ``run_id``:          Gateway execution / session identifier.
    - ``id``:              FHIR resource ID (unique within a run).
    - ``subject_id``:      Pseudonymised subject identifier.
    - ``timestamp``:       ISO 8601 effective datetime of the observation.
    - ``fhir_json``:       Complete serialised FHIR R4 JSON.
    - ``mqtt_published``:  Boolean flag (0/1) tracking delivery status.
    - ``created_at``:      Row insertion timestamp (UTC) — drives retention.

``save_observation()`` upserts within the current run (idempotent on
restarts of the same run), ``get_unpublished_observations()`` enables
retry/sync workflows across runs, and ``purge_old_published_observations()``
enforces ``privacy.retention_days``.  Databases created by the previous
single-key schema are migrated in place (old rows get ``run_id = 'legacy'``).
"""

import logging
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = "data/fhir_observations.db"
LEGACY_RUN_ID = "legacy"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_run_id() -> str:
    """Returns a sortable, unique run identifier, e.g. ``run-20261130T214000Z-3fa2c1``."""
    return f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"


class LocalFhirStore:
    """SQLite-backed local store for FHIR R4 JSON documents, grouped by run.

    Each row contains the run ID, resource ID, subject reference, timestamp,
    the full FHIR JSON payload, and a flag indicating whether it has been
    forwarded to the MQTT broker.
    """

    def __init__(self, db_path: Optional[str] = None, run_id: Optional[str] = None):
        """Initialises the store, migrates old schemas, and registers the run.

        Args:
            db_path: Filesystem path for the SQLite database file.
                     Defaults to ``data/fhir_observations.db``.
                     Parent directories are created automatically.
            run_id: Identifier of this gateway execution/session.  Generated
                    as ``run-<UTC timestamp>-<random>`` when omitted.
        """
        self.db_path = db_path or _DEFAULT_DB_PATH
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.run_id = run_id or new_run_id()
        self._create_table()
        self._register_run()

    def _create_table(self) -> None:
        """Creates (or migrates) the observations and runs tables."""
        columns = [row[1] for row in self.conn.execute("PRAGMA table_info(observations)")]
        if columns and "run_id" not in columns:
            self._migrate_single_key_schema()
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                run_id         TEXT NOT NULL,
                id             TEXT NOT NULL,
                subject_id     TEXT NOT NULL,
                timestamp      TEXT NOT NULL,
                fhir_json      TEXT NOT NULL,
                mqtt_published INTEGER DEFAULT 0,
                created_at     TEXT NOT NULL,
                PRIMARY KEY (run_id, id)
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id     TEXT PRIMARY KEY,
                started_at TEXT NOT NULL
            )
        """)
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_observations_created ON observations (created_at)"
        )
        self.conn.commit()

    def _migrate_single_key_schema(self) -> None:
        """Moves rows of the pre-run schema (``id`` as sole key) under run 'legacy'."""
        logger.info("Migrating local FHIR store to the per-run schema")
        self.conn.execute("ALTER TABLE observations RENAME TO observations_legacy")
        self.conn.execute("""
            CREATE TABLE observations (
                run_id         TEXT NOT NULL,
                id             TEXT NOT NULL,
                subject_id     TEXT NOT NULL,
                timestamp      TEXT NOT NULL,
                fhir_json      TEXT NOT NULL,
                mqtt_published INTEGER DEFAULT 0,
                created_at     TEXT NOT NULL,
                PRIMARY KEY (run_id, id)
            )
        """)
        self.conn.execute("""
            INSERT INTO observations
                (run_id, id, subject_id, timestamp, fhir_json, mqtt_published, created_at)
            SELECT ?, id, subject_id, timestamp, fhir_json, mqtt_published, created_at
            FROM observations_legacy
        """, (LEGACY_RUN_ID,))
        self.conn.execute("DROP TABLE observations_legacy")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id     TEXT PRIMARY KEY,
                started_at TEXT NOT NULL
            )
        """)
        self.conn.execute(
            "INSERT OR IGNORE INTO runs (run_id, started_at) "
            "SELECT ?, COALESCE(MIN(created_at), ?) FROM observations WHERE run_id = ?",
            (LEGACY_RUN_ID, _utc_now_iso(), LEGACY_RUN_ID),
        )
        self.conn.commit()

    def _register_run(self) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO runs (run_id, started_at) VALUES (?, ?)",
            (self.run_id, _utc_now_iso()),
        )
        self.conn.commit()

    def save_observation(
        self,
        observation_id: str,
        subject_id: str,
        timestamp: str,
        fhir_json: str,
        mqtt_published: bool = False,
    ) -> None:
        """Persists a FHIR R4 JSON document under the current run.

        Uses INSERT OR REPLACE on ``(run_id, id)``: re-saving the same ID in
        the same run is idempotent, while the same ID in a different run is
        stored as a new row (history is never overwritten across runs).

        Args:
            observation_id: FHIR resource ID (e.g. "obs-user-01-w42").
            subject_id: Pseudonymised subject identifier.
            timestamp: ISO 8601 effective datetime of the observation.
            fhir_json: Complete serialised FHIR R4 JSON string.
            mqtt_published: Whether the observation was successfully published
                            to the MQTT broker.
        """
        try:
            self.conn.execute(
                """INSERT OR REPLACE INTO observations
                   (run_id, id, subject_id, timestamp, fhir_json, mqtt_published, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    self.run_id,
                    observation_id,
                    subject_id,
                    timestamp,
                    fhir_json,
                    1 if mqtt_published else 0,
                    _utc_now_iso(),
                ),
            )
            self.conn.commit()
        except sqlite3.Error as e:
            logger.error(f"Failed to persist observation {observation_id}: {e}")

    def get_unpublished_observations(self, limit: int = 100) -> List[Tuple[str, str]]:
        """Retrieves observations (all runs) that have not been published to MQTT.

        Args:
            limit: Maximum number of records to return.

        Returns:
            List of tuples ``(observation_id, fhir_json)``, oldest first.
        """
        cursor = self.conn.execute(
            "SELECT id, fhir_json FROM observations WHERE mqtt_published = 0 "
            "ORDER BY created_at ASC LIMIT ?",
            (limit,),
        )
        return cursor.fetchall()

    def mark_as_published(self, observation_id: str, run_id: Optional[str] = None) -> None:
        """Marks an observation as successfully published to the MQTT broker.

        Args:
            observation_id: The FHIR resource ID to mark.
            run_id: Run the observation belongs to (default: current run).
        """
        self.conn.execute(
            "UPDATE observations SET mqtt_published = 1 WHERE id = ? AND run_id = ?",
            (observation_id, run_id or self.run_id),
        )
        self.conn.commit()

    def count_all(self) -> int:
        """Returns the total number of rows stored locally (all runs)."""
        cursor = self.conn.execute("SELECT COUNT(*) FROM observations")
        return cursor.fetchone()[0]

    def count_run(self, run_id: Optional[str] = None) -> int:
        """Returns the number of rows stored for one run (default: current run)."""
        cursor = self.conn.execute(
            "SELECT COUNT(*) FROM observations WHERE run_id = ?",
            (run_id or self.run_id,),
        )
        return cursor.fetchone()[0]

    def list_runs(self) -> List[Tuple[str, str, int]]:
        """Lists runs as ``(run_id, started_at, n_rows)``, oldest first."""
        cursor = self.conn.execute(
            """SELECT r.run_id, r.started_at, COUNT(o.id)
               FROM runs r LEFT JOIN observations o ON o.run_id = r.run_id
               GROUP BY r.run_id, r.started_at
               ORDER BY r.started_at ASC, r.run_id ASC"""
        )
        return cursor.fetchall()

    def delete_subject_data(self, subject_id: str) -> int:
        """Deletes all observations associated with a specific subject (LGPD Art. 18, VI).

        Supports the data subject's right to erasure / revocation of consent.
        Removes all stored records for ``subject_id`` in every run, regardless
        of publish status.

        Args:
            subject_id: Subject identifier whose data should be purged.

        Returns:
            Number of rows deleted.
        """
        cursor = self.conn.execute(
            "DELETE FROM observations WHERE subject_id = ?",
            (subject_id,),
        )
        self.conn.commit()
        deleted = cursor.rowcount
        logger.info(f"LGPD Erasure: Deleted {deleted} observation(s) for subject '{subject_id}'")
        return deleted

    def purge_old_published_observations(
        self, retention_days: int = 7, include_unpublished: bool = False
    ) -> int:
        """Purges rows older than ``retention_days`` (LGPD Art. 16), across runs.

        By default only rows already confirmed published (``mqtt_published =
        1``) are removed, protecting against data loss; pass
        ``include_unpublished=True`` to enforce the retention limit on every
        row.  Runs left without rows are removed from the ``runs`` table,
        except the current run.

        Args:
            retention_days: Maximum age in days (default: 7).
            include_unpublished: Also purge old rows never published.

        Returns:
            Number of observation rows purged.
        """
        cutoff_date = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
        query = "DELETE FROM observations WHERE created_at < ?"
        if not include_unpublished:
            query += " AND mqtt_published = 1"
        cursor = self.conn.execute(query, (cutoff_date,))
        purged = cursor.rowcount
        self.conn.execute(
            "DELETE FROM runs WHERE run_id != ? AND run_id NOT IN "
            "(SELECT DISTINCT run_id FROM observations)",
            (self.run_id,),
        )
        self.conn.commit()
        if purged > 0:
            logger.info(f"LGPD Retention: Purged {purged} observation(s) older than {retention_days} days")
        return purged

    def close(self) -> None:
        """Closes the SQLite database connection."""
        self.conn.close()
