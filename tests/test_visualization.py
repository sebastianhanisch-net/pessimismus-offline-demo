"""Die Bilder: feste Achsen, alle Linien da, Werte wie in den Daten."""

import numpy as np

import pof_auswertung as A
import pof_constants as C
import pof_rechnung as R
import pof_visualization as V
import rw_logdaten as L


def test_misstrauen_hat_zwei_kurven_vier_bezugslinien_und_feste_achsen():
    fig = V.build_misstrauen("experte", 500)
    namen = [t.name for t in fig.data]
    assert namen == ["mit Abzug c (nie Belegtes zählt −100)", "mit Abzug c, nie Belegtes nie wählen (harter Ausschluss)", "Batch-Q(0)", "ohne Abzug (c = 0)",
                     "Referenz (wahrer Lagerplan, nie Belegtes zählt −100)", "wie zufälliges Fahren (gap 1)"]
    h = A.zelle_hart("experte", 500)
    assert list(fig.data[1].y) == [h[c][0] for c in C.C_WERTE]
    z = A.zelle("experte", 500)
    assert list(fig.data[0].y) == [z[A.spalte(c)][0] for c in C.C_WERTE]
    assert fig.layout.xaxis.fixedrange and fig.layout.yaxis.fixedrange
    assert max(fig.data[0].y) < fig.layout.yaxis.range[1]


def test_alle_zellen_passen_in_die_feste_y_achse():
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            z = A.zelle(lage, N)
            assert max(z[A.spalte(c)][0] + z[A.spalte(c)][1] for c in C.C_WERTE) < 1.25
            assert max(A.zelle_hart(lage, N)[c][0] for c in C.C_WERTE) < 1.25


def test_raster_hat_feste_achsen_und_balken_nur_auf_dem_weg(inst908):
    D = R.datensatz(inst908, "experte", 2000, 3001)
    k = R.weg_kennzahlen(inst908, L.zaehlmodell(inst908, D)["n"])
    weg = R.bester_weg(inst908)
    fig = V.build_raster(inst908, weg, k["n_beste"], k["fehlt"], R.abzug_je_zelle(k["n_beste"], 3))
    assert fig.layout.xaxis.fixedrange and fig.layout.yaxis.fixedrange
    balken = [s for s in fig.layout.shapes if s.fillcolor == C.FARBE_ABZUG]
    erwartet = [s for s in weg if s != inst908.welt.ziel and not k["fehlt"][s] and k["n_beste"][s] >= 1]
    assert len(balken) == len(erwartet) > 5
    assert not np.isnan(k["n_beste"]).any()
