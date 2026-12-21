"""Sichtbare Texte: keine Planungsbegriffe, keine absoluten Pfade, Reihensatz und Links, ASCII-Ersatz für Umlaute."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEXTDATEIEN = sorted([*ROOT.glob("*.py"), *ROOT.glob("tools/*.py"), ROOT / "README.md", *ROOT.glob("daten/*.json")])
GESCHWISTER = ("logdaten-lernen-demo", "abdeckungsluecke-demo", "politik-ohne-test-demo", "datenqualitaet-offline-demo")
# Aus Teilen zusammengesetzt, damit dieser Test sich nicht selbst findet; Kern-Dateien sind wortgleiche Kopien und werden ausgenommen.
VERBOTEN = [r"PL" + r"AN-\d", r"BA" + r"U-\d", r"rl-" + r"erweiterung", r"Vor" + r"messung", r"Ph" + r"ase 0", r"Stü" + r"ck \d", r"\bV[12]\b", r"C:\\", r"C:/", r"/Us" + r"ers/"]
KERN = {"rw_logdaten.py", "rw_rng.py", "rw_welt.py", "rw_loeser.py"}


@pytest.mark.parametrize("datei", [d for d in TEXTDATEIEN if d.name not in KERN], ids=lambda d: d.name)
def test_keine_planungsbegriffe_und_keine_absoluten_pfade(datei):
    text = datei.read_text(encoding="utf-8")
    for muster in VERBOTEN:
        treffer = re.search(muster, text)
        assert not treffer, f"{datei.name}: {treffer.group(0)!r}"


def test_reihensatz_und_links_auf_die_vier_geschwister():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Teil der Reihe „Offline-Reinforcement-Learning“" in readme
    for repo in GESCHWISTER:
        assert f"https://github.com/sebastianhanisch-net/{repo}" in readme
    assert "https://github.com/sebastianhanisch-net/pessimismus-offline-demo" in readme
    assert "https://sebastianhanisch-pessimismus-offline-demo.streamlit.app/" in readme


@pytest.mark.parametrize("datei", [ROOT / "app.py", ROOT / "README.md", ROOT / "pof_auswertung.py"], ids=lambda d: d.name)
def test_echte_umlaute_und_zufalls_seed(datei):
    text = datei.read_text(encoding="utf-8").replace("ueber-mich.html", "")          # Adresse der Website
    assert not re.search(r"\b(fuer|ueber|groesser|koennen|moeglich|Saatwert)\b", text)


def test_requirements_ohne_pin():
    zeilen = [z.strip() for z in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if z.strip()]
    assert zeilen and all("==" not in z for z in zeilen)
