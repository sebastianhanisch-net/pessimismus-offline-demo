"""Die Urteilstexte sind reine Funktionen: Schwellen an handgesetzten Werten, die Zahlen an den gemessenen Zellen,
und über alle Regler-Kombinationen darf kein Urteil den angezeigten Zahlen widersprechen."""

import pytest

import pof_auswertung as A
import pof_constants as C
import pof_rechnung as R

SEEDS = (3001, 8, 32, 47, 50, 152)


@pytest.mark.parametrize("c, gap_c, au, ref, art, teil", [
    (30, 0.20, 0.10, 0.01, "warning", "Zu viel Misstrauen"),
    (30, 0.15, 0.10, 0.01, "warning", "**schadet**"),                      # genau 0,05 schlechter: schadet, aber noch nicht "zu viel"
    (300, 0.047, 0.002, 0.0, "warning", "**schadet**"),
    (1, 0.004, 0.001, 0.0, "warning", "**schadet**"),
    (1, 0.001, 0.016, 0.004, "success", "Der Abzug hilft"),
    (1, 0.0158, 0.016, 0.004, "info", "nichts Sichtbares"),                # beide werden als 0,016 angezeigt
    (1, 0.0014, 0.0016, 0.0, "success", "Der Abzug hilft"),                # angezeigt 0,001 gegen 0,002
    (0, 0.016, 0.016, 0.004, "info", "c = 0 heißt: kein Abzug"),
    (1, 0.80, 0.90, 0.10, "info", "bleibt aber weit vom Optimum"),
    (1, 1.049, 1.049, 1.049, "warning", "nicht viel zu machen"),
    (1, 0.001, 1.049, 1.049, "warning", "dennoch 0,001"),
    (0, 0.20, 0.20, 0.90, "warning", "mit c = 0 (ohne Abzug) ist der gap dennoch"),
])
def test_datensatz_urteil_schwellen(c, gap_c, au, ref, art, teil):
    a, text = A.verdict_datensatz(c, gap_c, au, ref)
    assert a == art and teil in text, text


def test_glueck_nennt_die_zellen_ohne_beleg():
    a, text = A.verdict_datensatz(1, 0.001, 1.049, 1.049, nie_belegt=1)
    assert "in 1 Zelle eine nie belegte Richtung" in text and "Glück" in text
    assert "in 7 Zellen eine nie belegte" in A.verdict_datensatz(1, 0.001, 1.049, 1.049, nie_belegt=7)[1]
    assert "Glück" not in A.verdict_datensatz(1, 0.001, 1.049, 1.049, nie_belegt=0)[1]


def _pruefe(c, g, au, ref, art, text):
    """Kein Urteil darf den Zahlen widersprechen, die daneben angezeigt werden."""
    zg, za, zr = float(A.zahl(g).replace(",", ".")), float(A.zahl(au).replace(",", ".")), float(A.zahl(ref).replace(",", "."))
    d = round(zg - za, 3)
    if "nichts Sichtbares" in text:
        assert d == 0 and A.zahl(g) == A.zahl(au), text
    if "Der Abzug hilft" in text:
        assert d < 0, text
    if "**schadet**" in text:
        assert 0 < d <= 0.05, text
    if "Zu viel Misstrauen" in text:
        assert d > 0.05, text
    if "nicht viel zu machen" in text:
        assert zg > 0.5 and zr > 0.5, text
    if "dennoch" in text:
        assert zg <= 0.5 < zr, text
    if zr <= 0.5 and c > 0:
        assert (art == "warning") == (d > 0), (c, g, au, ref, text)
    if zr > 0.5:
        assert art == "warning" and A.zahl(ref) in text and A.zahl(g) in text, text
    if art == "success":
        assert zg <= 0.5 and d < 0, text


@pytest.mark.parametrize("lage", C.LAGEN)
def test_kein_widerspruch_ueber_alle_regler_kombinationen(lage):
    inst = R.instanz()
    geprueft = 0
    for N in C.N_WERTE:
        for seed in SEEDS:
            e = R.live(inst, lage, N, seed, 1)
            for c in C.C_WERTE:
                g, au, ref = e["gaps"][c], e["gaps"][0], e["gap_referenz"]
                art, text = A.verdict_datensatz(c, g, au, ref, e["nie_belegt"][c][0])
                _pruefe(c, g, au, ref, art, text)
                geprueft += 1
    assert geprueft == len(C.N_WERTE) * len(SEEDS) * len(C.C_WERTE) == 144


def test_frueher_falsche_faelle_in_der_beispielwelt():
    inst = R.instanz()
    e = R.live(inst, "experte", 10000, 3001, 300)
    art, text = A.verdict_datensatz(300, e["gaps"][300], e["gaps"][0], e["gap_referenz"], e["nie_belegt"][300][0])
    assert art == "warning" and "schadet" in text and "0,047 gegen 0,002" in text
    e = R.live(inst, "zufall", 10000, 32, 1)
    art, text = A.verdict_datensatz(1, e["gaps"][1], e["gaps"][0], e["gap_referenz"], e["nie_belegt"][1][0])
    assert "nicht viel zu machen" not in text and "dennoch 0,001" in text and "Glück" in text


@pytest.mark.parametrize("lage, N, art, kipp, zufall", [
    ("experte", 500, "success", "30", "100"),
    ("experte", 2000, "success", "100", "1000 (im Bild nicht mehr gezeigt)"),
    ("zufall", 500, "warning", "30", "30"),
    ("mix", 500, "success", "30", "100"),
    ("mix", 10000, "info", None, None),
])
def test_urteil_reiter_1_an_gemessenen_zellen(lage, N, art, kipp, zufall):
    a, text = A.verdict_misstrauen(lage, N)
    assert a == art
    if kipp is None:
        assert "nie um mehr als 0,05 schlechter" in text
    else:
        assert f"Ab c = {kipp}, dem ersten solchen gemessenen Wert" in text
    if zufall is None:
        assert "schlechter als zufälliges Fahren" not in text
    else:
        assert f"Ab c = {zufall} liegt der gap im Mittel über 1" in text


def test_jede_zelle_hat_ein_urteil_das_zu_ihren_zahlen_passt():
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            z = A.zelle(lage, N)
            art, text = A.verdict_misstrauen(lage, N)
            assert art in ("success", "info", "warning") and A.zahl(z["c1"][0]) in text
            assert ("viel zu holen" in text) == (z["batchq"][0] - z["c1"][0] > 0.05)
            assert ("Referenz" in text) == (z["referenz"][0] > 0.3)


def test_zahlformat_ohne_minus_null():
    assert A.zahl(-0.0000001) == "0,000"
    assert A.zahl(-0.25, 2) == "-0,25"
    assert A.c_text(0.3) == "0,3" and A.c_text(100) == "100"


@pytest.mark.parametrize("x, text", [(1.0, "100,0 %"), (0.99999, "über 99,9 %"), (0.9981, "99,8 %"), (0.0, "0,0 %"), (0.0001, "unter 0,1 %"), (0.019, "1,9 %")])
def test_anteile_behaupten_nie_voll_oder_null(x, text):
    assert A.anteil_text(x) == text
