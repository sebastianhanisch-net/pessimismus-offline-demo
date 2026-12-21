"""Bitgleichheit und Wiederholbarkeit: die gemeinsamen Module sind unverändert, die Datensätze haben feste Prüfsummen, die vorgerechneten Zeilen
lassen sich nachrechnen (Gleitkommazahlen mit Toleranz, nie als Text)."""

import hashlib
import json

import numpy as np
import pytest

import pof_auswertung as A
import pof_constants as C
import pof_messung as M
import pof_rechnung as R
import rw_logdaten as L
from conftest import ROOT

MODULE = {
    "rw_logdaten.py": "52cf68301d457bb68a42cd713d9864b7327d79e8a9bbf985c730758039212cc5",
    "rw_rng.py": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186",
    "rw_welt.py": "420e5d031891e0c5cdf60fe2a36ae0497cc3e79c62c54ea7a700675324b72915",
    "rw_loeser.py": "c457b197468502a6f7df51e4fb7dd60a56e03e680c11ccb1cdc7f5927e20c696",
}
PRUEFSUMMEN = [
    (908, "experte", 500, 3001, 511, "25633866272a0ed9bba5b8910f4d5dedd96ff24a08c218be69aeb00cb192bfcc"),
    (908, "schlecht", 2000, 3001, 2010, "32c7ae91f55728e5133f8da0099b88bd7258dea69f540aab5f4c14797cf8f14c"),
    (200, "zufall", 500, 1405, 512, "4ca8b4581ad49603981b1facdfe2bff509ccf80a957f1833e81638e2b26645d9"),
    (211, "mix", 1000, 1482, 1026, "bc471d8d488be05554ad9d6297ecb534d7ad63447c8bf07dd49c266a2ff5485c"),
]


@pytest.mark.parametrize("datei", list(MODULE))
def test_gemeinsame_module_unveraendert(datei):
    inhalt = (ROOT / datei).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(inhalt).hexdigest() == MODULE[datei]


@pytest.mark.parametrize("welt, lage, N, seed, laenge, summe", PRUEFSUMMEN)
def test_datensaetze_haben_feste_pruefsummen(welt, lage, N, seed, laenge, summe):
    D = R.datensatz(R.instanz(welt), lage, N, seed)
    assert D["N"] == laenge
    assert L.pruefsumme(D) == summe


def test_beispielwelt_hat_49_zustaende_und_den_festen_bestwert(inst908):
    assert inst908.S == 49
    assert inst908.vstar == pytest.approx(-6.1948012900775336, abs=1e-9)


def test_datensatzzahlen_und_zeilen():
    haupt, rutschen = A.lade("pof_haupt.csv"), A.lade("pof_rutschen.csv")
    assert len(haupt["welt"]) == C.LAB_ANZAHL * len(C.LAGEN) * len(C.N_WERTE) == 720
    assert len(rutschen["welt"]) == len(C.P_WERTE_MESSUNG) * C.LAB_ANZAHL * len(C.LAGEN) * len(C.N_ALLE) == 5040
    assert sorted(set(haupt["welt"])) == list(range(200, 260))


def _zeile(tab, **filter_):
    m = A.auswahl(tab, **filter_)
    assert m.sum() == 1
    return {k: v[m][0] for k, v in tab.items()}


def _vergleiche(erwartet, gerechnet, spalten):
    for name, wert in zip(spalten, gerechnet):
        if isinstance(wert, str):
            assert erwartet[name] == wert
        elif np.isnan(wert):
            assert np.isnan(erwartet[name]), name
        else:
            assert erwartet[name] == pytest.approx(wert, abs=1e-8), name


@pytest.mark.parametrize("welt, lage, N", [(200, "experte", 500), (213, "schlecht", 2000), (231, "mix", 10000), (259, "zufall", 500)])
def test_hauptzeile_nachrechnen(welt, lage, N):
    inst = R.instanz(welt)
    Dmax = M.fall(inst, welt, lage, max(C.N_WERTE))
    _vergleiche(_zeile(A.lade("pof_haupt.csv"), welt=float(welt), lage=lage, N=float(N)), M.zeile_haupt(inst, welt, lage, N, Dmax), M.SPALTEN_HAUPT)


@pytest.mark.parametrize("p, welt, lage, N", [(0.0, 204, "zufall", 1000), (0.2, 247, "mix", 50000)])
def test_rutschzeile_nachrechnen(p, welt, lage, N):
    inst = R.instanz(welt, p)
    Dmax = M.fall(inst, welt, lage, max(C.N_ALLE))
    _vergleiche(_zeile(A.lade("pof_rutschen.csv"), p=p, welt=float(welt), lage=lage, N=float(N)), M.zeile_rutschen(inst, p, welt, lage, N, Dmax), M.SPALTEN_RUTSCHEN)


@pytest.mark.slow
@pytest.mark.parametrize("welt", [202, 240])
def test_alle_zeilen_einer_welt_nachrechnen(welt):
    inst = R.instanz(welt)
    tab = A.lade("pof_haupt.csv")
    for lage in C.LAGEN:
        Dmax = M.fall(inst, welt, lage, max(C.N_WERTE))
        for N in C.N_WERTE:
            _vergleiche(_zeile(tab, welt=float(welt), lage=lage, N=float(N)), M.zeile_haupt(inst, welt, lage, N, Dmax), M.SPALTEN_HAUPT)


@pytest.mark.parametrize("welt", [200, 233])
def test_zaehlung_nie_belegt_nachrechnen(welt):
    tab = A.lade("pof_niebelegt.csv")
    assert len(tab["welt"]) == C.LAB_ANZAHL * len(C.LAGEN) * len(C.C_NIE) == 960
    for zeile in M.zeilen_niebelegt(welt):
        _vergleiche(_zeile(tab, welt=float(welt), lage=zeile[1], c=float(zeile[2])), zeile, M.SPALTEN_NIE)


def test_gleichheit_in_der_kennzahlendatei():
    g = json.loads((ROOT / "daten" / "pof_kennzahlen.json").read_text(encoding="utf-8"))["gleichheit"]
    assert g["faelle"] == 480
    assert 0.0 <= g["groesste_abweichung"] < 1e-10
