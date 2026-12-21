"""Streamlit-Rauchtests: Standard, jedes Beispiel, Grenzwerte der Regler, neuer Datensatz, Permalink, Reiter."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import pof_constants as C

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**params):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in params.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _metriken(at):
    return {m.label: m.value for m in at.metric}


def test_standard_zeigt_zwei_reiter_und_die_vier_expander():
    at = _app()
    assert [t.label for t in at.tabs] == ["Wie viel Misstrauen?", "Modell mit Abzug"]
    titel = [e.label for e in at.expander]
    for erwartet in ("So funktioniert der Abzug", "✏️ Rechnen von Hand", "🔬 Fachteil: Messung, Voraussetzungen, Literatur", "📐 Mathematische Formulierung"):
        assert erwartet in titel
    assert at.title[0].value == "🧭 Misstrauen gegen Lücken"


def test_standard_experte_500_zeigt_die_gemessenen_zahlen():
    at = _app()
    m = _metriken(at)
    assert m["gap mit c = 1"] == "0,001"
    assert m["gap ohne Abzug"] == "0,016"
    assert m["Referenz"] == "0,004"
    assert m["Batch-Q(0)"] == "1,049"
    assert any("Hier ist viel zu holen" in s.value for s in at.success)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_beispiel_laeuft_und_ist_hervorgehoben(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    preset = C.PRESETS[name]
    assert at.selectbox(key="lage_select").value == preset["lage"]
    assert at.select_slider(key="n_select").value == preset["n"]
    assert at.select_slider(key="c_select").value == preset["c"]
    assert at.sidebar.button(key=f"preset_{name}").proto.type == "primary"
    for anderer in C.PRESETS:
        if anderer != name:
            assert at.sidebar.button(key=f"preset_{anderer}").proto.type == "secondary"


@pytest.mark.parametrize("lage", C.LAGEN)
def test_jede_datenlage_und_grenzwerte_von_n_und_c(lage):
    at = _app()
    at.selectbox(key="lage_select").set_value(lage).run()
    for n in (C.N_WERTE[0], C.N_WERTE[-1]):
        at.select_slider(key="n_select").set_value(n).run()
        for c in (C.C_WERTE[0], C.C_WERTE[-1]):
            at.select_slider(key="c_select").set_value(c).run()
            assert not at.exception, [str(e) for e in at.exception]


def test_neuer_datensatz_aendert_den_seed_und_die_zahlen_bleiben_endlich():
    at = _app()
    vorher = at.session_state["daten_seed"]
    next(b for b in at.button if b.label == "🎲 Neuer Datensatz").click().run()
    assert not at.exception
    nachher = at.session_state["daten_seed"]
    assert nachher != vorher and C.SEED_MIN <= nachher <= C.SEED_MAX
    assert any(f"Daten-Zufalls-Seed {nachher}" in c.value for c in at.caption)


def test_zu_viel_misstrauen_wird_gemeldet():
    at = _app()
    at.select_slider(key="c_select").set_value(100).run()
    assert _metriken(at)["gap mit c = 100"] == "1,049"
    assert any("Zu viel Misstrauen" in w.value for w in at.warning)


@pytest.mark.parametrize("params, teil, verboten", [
    (dict(lage="experte", n="10000", c="300"), "schadet", "nichts Sichtbares"),
    (dict(lage="zufall", n="10000", seed="32", c="1"), "dennoch 0,001", "nicht viel zu machen"),
])
def test_urteil_passt_zur_angezeigten_zahl(params, teil, verboten):
    at = _app(**params)
    texte = " ".join(x.value for art in (at.success, at.info, at.warning) for x in art)
    assert teil in texte and verboten not in texte


def test_gleiche_zahlen_zeigen_keinen_pfeil():
    at = _app(c="0")
    assert next(m for m in at.metric if m.label == "gap mit c = 0").proto.delta == ""


def test_nie_belegtes_wird_in_reiter_2_gezaehlt():
    at = _app(c="100")
    assert any("Nie belegte Richtungen, die die Politik mit c = 100 wählt" in c.value for c in at.caption)


def test_permalink_wird_gelesen_und_begrenzt():
    at = _app(lage="schlecht", n="2100", c="4", seed="77")
    assert at.selectbox(key="lage_select").value == "schlecht"
    assert at.select_slider(key="n_select").value == 2000
    assert at.select_slider(key="c_select").value == 3
    assert at.session_state["daten_seed"] == 77


def test_unsinn_in_der_adresszeile_wird_ignoriert():
    at = _app(lage="quatsch", n="abc", c="nan", seed="-5")
    assert at.selectbox(key="lage_select").value == C.DEFAULT_LAGE
    assert at.select_slider(key="n_select").value == C.DEFAULT_N
    assert at.select_slider(key="c_select").value == C.DEFAULT_C
    assert at.session_state["daten_seed"] == C.SEED_MIN
