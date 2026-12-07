from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_nba_pdf_circuit_breaker():
    """The official NBA PDF CDN circuit breaker is process-wide; never let one test's fake outage leak into another."""
    from ingestors.nba_injury_pdf import reset_nba_pdf_circuit_breaker

    reset_nba_pdf_circuit_breaker()
    yield
    reset_nba_pdf_circuit_breaker()
