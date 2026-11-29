"""LGPD Privacy & Data Governance Module (Brazilian Federal Law No. 13.709/2018).

WHY THIS MODULE EXISTS
----------------------
EEG-derived telemetry (band powers, vigilance-state estimates) linked to a
person is treated here as **sensitive personal data**. LGPD Art. 5, II defines
this as "data concerning health or sex life, genetic or biometric data, when
linked to a natural person" (translated from official text:
https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm).
Whether a frontal wellness signal is "health" or "biometric" data is a legal
reading, not a technical fact; the project adopts the conservative reading.

What this module does (technical safeguards, not legal advice):

    1. **Pseudonymisation of subject identifiers** (concept of LGPD Art. 13,
       § 4: processing by which a datum "loses the possibility of direct or
       indirect association with an individual, except through the use of
       additional information kept separately by the controller"). Pseudonymised
       data is still personal data. Anonymisation (Art. 5, XI) is a different,
       stronger concept and is NOT what this module provides.
    2. **Minimisation (Art. 6, III)**: only opaque identifiers reach MQTT
       topics and FHIR resources.
    3. **Security labelling (Art. 46)**: every FHIR resource carries the HL7 v3
       Confidentiality code ``R`` (Restricted).

The declared legal basis lives in ``config.privacy.legal_basis`` and is
discussed in ``docs/lgpd_compliance.md`` (proposed: Art. 11, I — specific and
highlighted consent).
"""

import hashlib
import hmac
import logging
import os
import re
from typing import Optional

from fhir.resources.R4B.coding import Coding
from fhir.resources.R4B.meta import Meta

logger = logging.getLogger(__name__)

# Environment variable holding the secret pseudonymisation key. It must never be
# committed. Without it, the legacy public salt is used (weak: anyone with the
# repository can recompute the pseudonym of a guessed e-mail or name).
PSEUDONYM_KEY_ENV = "BRAINPAUSE_PSEUDONYM_KEY"
_LEGACY_SALT = "edge-eeg-lgpd-salt"

# Identifiers that are already opaque and may be passed through unchanged.
# Anything else (a first name without spaces, a nickname, an e-mail, a tax ID)
# is hashed. Allow-list instead of block-list: a bare first name such as
# "alice" used to pass through unchanged.
_OPAQUE_ID_PATTERN = re.compile(
    r"^(?:"
    r"P\d{2,3}"                       # project participant IDs (P01, P02, ...)
    r"|user-\d{1,6}"                  # demo/synthetic users
    r"|sub(?:ject)?-\d{1,6}"          # public dataset subjects (sub-17)
    r"|anon-[0-9a-f]{8,64}"           # output of this function
    r"|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"  # UUID
    r")$"
)

# HL7 terminology canonical URLs (http://terminology.hl7.org/...).
HL7_CONFIDENTIALITY_SYSTEM = "http://terminology.hl7.org/CodeSystem/v3-Confidentiality"
HL7_ACT_REASON_SYSTEM = "http://terminology.hl7.org/CodeSystem/v3-ActReason"


def is_opaque_identifier(raw_id: str) -> bool:
    """Returns True when ``raw_id`` matches an allow-listed opaque ID format."""
    return bool(_OPAQUE_ID_PATTERN.match(str(raw_id).strip()))


def pseudonymize_identifier(raw_id: str, salt: Optional[str] = None) -> str:
    """Ensures an identifier is pseudonymised before pipeline ingestion.

    Opaque identifiers (``P01``, ``user-01``, ``sub-042``, ``anon-…``, UUIDs)
    are preserved. Any other value is replaced by ``anon-<12 hex chars>``.

    Key handling:
        - If ``salt`` is given, ``sha256(f"{salt}:{raw_id}")`` is used
          (legacy, deterministic; kept for backward compatibility).
        - Else, if the environment variable ``BRAINPAUSE_PSEUDONYM_KEY`` is
          set, ``HMAC-SHA256(key, raw_id)`` is used. This is the recommended
          mode: without the key, a guessed identifier cannot be linked to its
          pseudonym.
        - Else the legacy public salt is used and a warning is logged.

    The result is a pseudonym, not an anonymous identifier: whoever holds the
    key (or the public legacy salt) and a candidate identifier can re-link it.

    Args:
        raw_id: The raw subject/user identifier from config or ingestion.
        salt: Optional explicit salt (legacy mode).

    Returns:
        A pseudonym string suitable for FHIR resource ids and MQTT topics.
    """
    raw_str = str(raw_id).strip()
    if is_opaque_identifier(raw_str):
        return raw_str

    key = os.environ.get(PSEUDONYM_KEY_ENV)
    if salt is None and key:
        digest = hmac.new(key.encode("utf-8"), raw_str.encode("utf-8"), hashlib.sha256).hexdigest()[:12]
    else:
        if salt is None:
            logger.warning(
                "Pseudonymising with the public legacy salt; set %s for keyed HMAC pseudonyms.",
                PSEUDONYM_KEY_ENV,
            )
            salt = _LEGACY_SALT
        digest = hashlib.sha256(f"{salt}:{raw_str}".encode("utf-8")).hexdigest()[:12]
    return f"anon-{digest}"


def get_fhir_lgpd_security_meta() -> Meta:
    """Returns FHIR R4/R4B ``Meta`` with the HL7 v3 Confidentiality 'R' label.

    'R' (Restricted) signals downstream consumers that the resource carries
    sensitive physiological data. The builder adds provenance tags on top.

    Returns:
        A FHIR R4B ``Meta`` element with the security coding.
    """
    return Meta(
        security=[
            Coding(
                system=HL7_CONFIDENTIALITY_SYSTEM,
                code="R",
                display="Restricted",
            )
        ]
    )


def get_test_data_security_coding() -> Coding:
    """HL7 v3 ActReason ``HTEST`` ("test health data") security label.

    Definition (terminology.hl7.org, v3-ActReason): "To perform one or more
    operations on information that is simulated or synthetic health data".
    Applied to Observations produced from the synthetic signal generator.
    """
    return Coding(system=HL7_ACT_REASON_SYSTEM, code="HTEST", display="test health data")
