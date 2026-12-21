"""Permalink-Werte einrasten und begrenzen, Beispiele sind gültige Einstellungen."""

import pytest

import pof_constants as C
import pof_presets as P


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_beispiel_setzt_nur_erlaubte_werte(name):
    p = C.PRESETS[name]
    assert set(p) == set(P.PRESET_KEYS)
    assert p["lage"] in C.LAGEN and p["n"] in C.N_WERTE and p["c"] in C.C_WERTE
    assert C.SEED_MIN <= p["seed"] <= C.SEED_MAX
    assert name in C.PRESET_HELP


def test_einrasten_auf_den_naechsten_wert_und_bei_gleichstand_nach_unten():
    assert P.SETTING_SPECS["n_select"].caster("1250") == 500
    assert P.SETTING_SPECS["n_select"].caster("1300") == 2000
    assert P.SETTING_SPECS["c_select"].caster("2") == 1
    assert P.SETTING_SPECS["c_select"].caster("1000") == 300


@pytest.mark.parametrize("wert", ["nan", "inf", "-inf", "abc", ""])
def test_nicht_lesbare_zahlen_werfen(wert):
    with pytest.raises(ValueError):
        P.SETTING_SPECS["c_select"].caster(wert)


def test_datenlage_nur_aus_der_liste():
    assert P.SETTING_SPECS["lage_select"].caster(" Mix ") == "mix"
    with pytest.raises(ValueError):
        P.SETTING_SPECS["lage_select"].caster("fehl")
