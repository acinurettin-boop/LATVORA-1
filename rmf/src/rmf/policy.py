"""Seal policy (fragile contract F1).

The research campaign of this repository closes two periods to training / HPO / calibration / selection (the evaluation protocol): daily and longer bars from 2025-01-01, intraday bars from 2025-07-01.  That seal is a fact of the research
the evaluation protocol, not a property of the model, so it lives here and not in the core trainer.

``protocol.seal_policy`` (config key; default ``"research"``; hash-neutral at its default):

* ``"research"``  -- exactly the refusals the trainer always had, on every data path (disk, ``store=``, ``prepared=``) and in
  ``rmf.update``: a cut beyond the seal, or a touched bar at / after it, raises :class:`SealViolation`.
* ``"external"``  -- set explicitly by an integrating application (never by this repository's scripts): the research seal
  is not enforced, so current data can be trained on.  ``sealed_data_used`` is still MEASURED against the research seal
  dates and written (``training.json``, checkpoints), and the artifact carries ``scope.research_evidence = false`` (part of
  its model id), so it can never be scored as evidence of the research protocol (``evaluate.write_records`` refuses it).

The seal DATES are keys: ``protocol.seal_daily`` / ``protocol.seal_intraday`` (tz-aware ISO-8601
strings; defaults = the research dates above; hash-neutral at their defaults), read by :meth:`SealPolicy.from_config`, so
a later campaign states its own seal in its config instead of editing code.  With the defaults everything is exactly the
earlier behaviour.  A date EARLIER than the research date is a stricter seal: the artifact stays research-protocol
evidence and carries ``scope.seal_dates``.  A date LATER than the research date lets training reach into this
campaign's closed period, so such an artifact is NOT evidence of this research protocol whatever the policy name:
``scope.research_evidence = false`` + ``scope.seal_dates`` (part of its model id; ``evaluate.write_records`` refuses it,
exactly as for ``"external"``).  Moving the research protocol's own dates is an evaluation amendment (the defaults of the
two keys), not a run setting.

Only the standard library and ``rmf.config`` are imported here (no torch, no trainer).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .config import iso_to_ns

SEAL_POLICY_RESEARCH = "research"
SEAL_POLICY_EXTERNAL = "external"
SEAL_POLICIES = (SEAL_POLICY_RESEARCH, SEAL_POLICY_EXTERNAL)

# the evaluation protocol (the values the trainer constants always had; ``trainer.SEAL_DAILY_NS`` / ``SEAL_HOURLY_NS`` alias them)
RESEARCH_SEAL_DAILY_NS = iso_to_ns("2025-01-01T00:00:00+00:00")      # FS and everything after
RESEARCH_SEAL_HOURLY_NS = iso_to_ns("2025-07-01T00:00:00+00:00")     # HS and everything after
RESEARCH_SEAL_DAILY_ISO = "2025-01-01T00:00:00+00:00"                # default of protocol.seal_daily
RESEARCH_SEAL_INTRADAY_ISO = "2025-07-01T00:00:00+00:00"             # default of protocol.seal_intraday
DAILY_BAR_SECONDS = 86_400.0


class SealViolation(RuntimeError):
    """A load would touch data at/after the sealed boundary (FS/HS, forward period) of its bar resolution."""


def research_seal_ns(bar_seconds: float) -> int:
    """Research seal of a bar size: daily and longer bars 2025-01-01, intraday bars 2025-07-01 (UTC ns)."""
    return RESEARCH_SEAL_DAILY_NS if float(bar_seconds) >= DAILY_BAR_SECONDS else RESEARCH_SEAL_HOURLY_NS


@dataclass(frozen=True)
class SealPolicy:
    """``name`` in :data:`SEAL_POLICIES`.  The seal DATES are the research protocol's under both policies (they are what
    ``sealed_data_used`` is measured against); the policy decides whether touching them is refused."""
    name: str = SEAL_POLICY_RESEARCH
    daily_ns: int = RESEARCH_SEAL_DAILY_NS
    intraday_ns: int = RESEARCH_SEAL_HOURLY_NS

    def __post_init__(self):
        if self.name not in SEAL_POLICIES:
            raise ValueError(f"protocol.seal_policy must be one of {SEAL_POLICIES}, got {self.name!r}")

    @property
    def enforced(self) -> bool:
        """True iff a touched sealed bar / a cut beyond the seal is refused (``"research"``)."""
        return self.name == SEAL_POLICY_RESEARCH

    @property
    def default_dates(self) -> bool:
        """True iff both seal dates are the research protocol's (the defaults of the two keys)."""
        return self.daily_ns == RESEARCH_SEAL_DAILY_NS and self.intraday_ns == RESEARCH_SEAL_HOURLY_NS

    @property
    def within_research_seal(self) -> bool:
        """True iff no seal date lies after the research protocol's (a stricter or equal seal)."""
        return self.daily_ns <= RESEARCH_SEAL_DAILY_NS and self.intraday_ns <= RESEARCH_SEAL_HOURLY_NS

    @property
    def research_evidence(self) -> bool:
        """True iff a model trained under this policy may be scored as evidence of the research protocol: the
        ``"research"`` policy with seal dates not later than the research protocol's."""
        return self.name == SEAL_POLICY_RESEARCH and self.within_research_seal

    def seal_ns_for(self, bar_seconds: float) -> int:
        return self.daily_ns if float(bar_seconds) >= DAILY_BAR_SECONDS else self.intraday_ns

    def scope_entries(self) -> dict:
        """Entries merged into an artifact's scope: nothing under ``"research"`` with the default dates (the artifact is
        exactly the earlier one); ``research_evidence = false`` and the policy name when the model is not research
        evidence (``"external"``, or a seal date later than the research protocol's); ``seal_dates`` (UTC ns) whenever a
        date is not the default."""
        out: dict = {}
        if not self.research_evidence:
            out.update({"research_evidence": False, "seal_policy": self.name})
        if not self.default_dates:
            out["seal_dates"] = {"daily": int(self.daily_ns), "intraday": int(self.intraday_ns)}
        return out

    @classmethod
    def from_config(cls, cfg: Mapping | None) -> "SealPolicy":
        """``cfg["protocol"]``: ``seal_policy`` (a config without the key, written before it existed, is ``"research"``)
        and the seal dates ``seal_daily`` / ``seal_intraday`` (tz-aware ISO-8601; absent = the research dates)."""
        prot = (cfg or {}).get("protocol") or {}
        name = prot.get("seal_policy", SEAL_POLICY_RESEARCH)
        daily = prot.get("seal_daily")
        intraday = prot.get("seal_intraday")
        return cls(name=str(name),
                   daily_ns=RESEARCH_SEAL_DAILY_NS if daily is None else iso_to_ns(str(daily)),
                   intraday_ns=RESEARCH_SEAL_HOURLY_NS if intraday is None else iso_to_ns(str(intraday)))


RESEARCH = SealPolicy(SEAL_POLICY_RESEARCH)
EXTERNAL = SealPolicy(SEAL_POLICY_EXTERNAL)


def is_research_evidence(scope: Mapping | None) -> bool:
    """An artifact scope without the flag (every artifact written under the research policy) is research evidence
    material; only an explicit ``research_evidence = false`` removes it."""
    return (scope or {}).get("research_evidence", True) is not False
