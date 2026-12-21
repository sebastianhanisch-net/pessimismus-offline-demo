"""Layout: fester Kopf, Schnellstart oben in der Seitenleiste, höchstens zwei Regler je Reiter, jeder Regler steht in SETTING_SPECS."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import pof_constants as C
import pof_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
ANDERER_WERT = {"lage_select": "mix", "n_select": 2000, "c_select": 30, "daten_seed": 4}
REGLER = ("slider", "number_input", "select_slider", "selectbox", "multiselect", "radio", "toggle", "checkbox", "text_input")


def _app():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_schnellstart_steht_oben_in_der_seitenleiste():
    at = _app()
    assert at.sidebar.header[0].value == "🎯 Schnellstart"
    assert [b.label for b in at.sidebar.button] == list(C.PRESETS)


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))


def test_beim_start_ist_das_erste_beispiel_hervorgehoben():
    at = _app()
    assert at.sidebar.button(key=f"preset_{next(iter(C.PRESETS))}").proto.type == "primary"


def test_zwei_regler_je_reiter():
    at = _app()
    eins, zwei = at.tabs
    assert [w.key for w in eins.selectbox] == ["lage_select"]
    assert [w.key for w in eins.select_slider] == ["n_select"]
    assert [w.key for w in zwei.select_slider] == ["c_select"]
    assert [b.label for b in zwei.button] == ["🎲 Neuer Datensatz"]


def test_jeder_regler_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER for w in getattr(at, art) if w.key}
    assert schluessel == set(P.SETTING_SPECS) - {"daten_seed"}           # der Daten-Zufalls-Seed hat keinen Regler, nur den Knopf
    assert set(ANDERER_WERT) == set(P.SETTING_SPECS)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    start = next(iter(C.PRESETS))
    if state_key == "daten_seed":
        next(b for b in at.button if b.label == "🎲 Neuer Datensatz").click().run()
    elif state_key == "lage_select":
        at.selectbox(key=state_key).set_value(ANDERER_WERT[state_key]).run()
    else:
        at.select_slider(key=state_key).set_value(ANDERER_WERT[state_key]).run()
    assert not at.exception
    assert all(at.sidebar.button(key=f"preset_{n}").proto.type == "secondary" for n in C.PRESETS)
    at.sidebar.button(key=f"preset_{start}").click().run()
    assert at.sidebar.button(key=f"preset_{start}").proto.type == "primary"
