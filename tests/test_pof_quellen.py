"""Literaturangaben nennen die Stelle, auf die sich der Satz stützt, und dass die Demo keine Zahl daraus übernimmt."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ARXIV = ("2012.15085", "2103.12021", "2204.05275", "1812.02900", "2006.04779")


@pytest.mark.parametrize("datei", ["app.py", "README.md"])
def test_jede_quelle_nennt_die_fundstelle(datei):
    text = (ROOT / datei).read_text(encoding="utf-8")
    assert "die Demo übernimmt keine Zahl daraus" in text
    for nummer in ARXIV:
        zeilen = [z for z in text.splitlines() if nummer in z]
        assert zeilen, nummer
        assert any(re.search(r"Satz \d|Algorithmus \d|Abschnitt \d", z) for z in zeilen), f"{nummer} ohne Fundstelle"


@pytest.mark.parametrize("datei", ["app.py", "README.md"])
def test_abgrenzung_zu_cql_und_keine_garantie(datei):
    text = (ROOT / datei).read_text(encoding="utf-8")
    assert re.search(r"nicht\*{0,2} CQL", text)
    assert "nicht gemessen" in text
