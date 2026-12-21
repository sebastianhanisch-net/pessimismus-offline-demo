"""Vergleich harter Ausschluss (nie Belegtes darf nicht gewählt werden): gegen die Iteration des Datenkerns, Messwerte und die Sätze, die darauf stehen."""

import numpy as np
import pytest

import pof_auswertung as A
import pof_constants as C
import pof_messung as M
import pof_rechnung as R
import rw_logdaten as L
from conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("welt, lage", [(200, "zufall"), (211, "mix"), (233, "schlecht"), (908, "experte")])
@pytest.mark.parametrize("c", [0.0, 1.0, 30.0])
def test_gleich_fitted_q_mit_ausschluss(welt, lage, c):
    """Anderer Rechenweg: Fitted Q Iteration mit Q = -inf für nie belegte Paare."""
    inst = R.instanz(welt)
    D = R.datensatz(inst, lage, 500, 7 * welt + 5)
    Mm = L.zaehlmodell(inst, D)
    prio = L.prioritaet(inst, 7 * welt + 5)
    Q = L.fitted_q(inst, Mm, c=c, ausschluss=True, K=20000, tol=1e-12)["Q"]
    assert inst.gap(R.politik_hart(inst, Mm, prio, c)) == pytest.approx(inst.gap(L.politik_aus_q(Q, prio)), abs=1e-8)


@pytest.mark.parametrize("welt, lage, c", [(200, "zufall", 300.0), (214, "mix", 3000.0), (247, "schlecht", 30.0)])
def test_nie_belegtes_wird_nur_in_leeren_zellen_gewaehlt(welt, lage, c):
    inst = R.instanz(welt)
    Mm = L.zaehlmodell(inst, R.datensatz(inst, lage, 500, 7 * welt + 5))
    pi = R.politik_hart(inst, Mm, L.prioritaet(inst, 7 * welt + 5), c)
    assert not R.nie_belegt_gewaehlt(inst, Mm["n"], pi)[1].any()


@pytest.mark.parametrize("welt", [200, 219, 259])
def test_zeilen_nachrechnen(welt):
    tab = A.lade("pof_hart.csv")
    assert len(tab["welt"]) == 720
    for zeile in M.zeilen_hart(welt):
        maske = A.auswahl(tab, welt=float(welt), lage=zeile[1], N=float(zeile[2]))
        assert maske.sum() == 1
        for name, wert in zip(M.SPALTEN_HART[3:], zeile[3:]):
            assert tab[name][maske][0] == pytest.approx(wert, abs=1e-8), name


def test_kippschwelle_faellt_fast_weg():
    assert A.hart_kippt_zellen() == [("schlecht", 10000, 3000)]
    regel = sum(A.erstes_c_kippt(A.zelle(lage, N)) is not None for lage in C.LAGEN for N in C.N_WERTE)
    assert regel == 11
    assert f"ist der Abzug in {12 - len(A.hart_kippt_zellen())} von 12 gemessenen Zellen bis c = 3000 nie um mehr als 0,05 schlechter als ohne Abzug" in README
    assert f"nach der Regel −100 kippt der Abzug in {regel} von 12 Zellen, beim harten Ausschluss nur in 1" in README


def test_c_dreissig_und_kleiner_abzug_beim_harten_ausschluss():
    zellen = {(lage, N): A.zelle_hart(lage, N) for lage in C.LAGEN for N in C.N_WERTE}
    assert sum(zellen[(lage, 500)][30][0] > zellen[(lage, 500)][0][0] for lage in C.LAGEN) == 1
    assert not any(zellen[(lage, 500)][30][0] > 1 for lage in C.LAGEN)
    assert all(z[1][0] <= z[0][0] for z in zellen.values())
    anteile = []
    for (lage, N), z in zellen.items():
        q0 = A.zelle(lage, N)["batchq"][0]
        if q0 - z[1][0] > C.SCHWELLE_KIPPT:
            anteile.append((q0 - z[0][0]) / (q0 - z[1][0]))
    assert f"im Mittel {A.zahl(float(np.mean(anteile)), 2)} davon ({A.zahl(min(anteile), 2)} bis {A.zahl(max(anteile), 2)})" in README


def test_tabelle_der_readme():
    zeilen = [z for z in README.split("| Datenlage | N | hart, c = 0 |")[1].split("\n\n")[0].splitlines()[2:]]
    assert len(zeilen) == 12
    namen = {name: k for k, name in C.LAGE_NAME.items()}
    for z in zeilen:
        name, n, *werte = [x.strip() for x in z.strip("|").split("|")]
        h = A.zelle_hart(namen[name], int(n.replace(" ", "")))
        k = A.erstes_c_kippt_hart(h)
        assert werte == [A.zahl(h[c][0]) for c in (0, 1, 30, 300)] + ["nie" if k is None else A.c_text(k)], (name, n)


def test_kurz_beantwortet_nennt_die_regel():
    kurz = README.split("**Kurz beantwortet**")[1].split("## Modell")[0]
    assert "Schon wenn nie Belegtes mit −100 zählt" in kurz and "nach dieser Regel" in kurz and "harter Ausschluss" in kurz
    assert "wird ausgeschlossen" not in README


def test_urteil_reiter_1_bindet_das_kippen_an_die_regel():
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            text = A.verdict_misstrauen(lage, N)[1]
            kipp = A.erstes_c_kippt(A.zelle(lage, N))
            hart = A.erstes_c_kippt_hart(A.zelle_hart(lage, N))
            if kipp is None:
                assert "Regel" not in text
            elif hart is None:
                assert "Das liegt an der Regel" in text
            else:
                assert "erst ab c = 3000" in text
