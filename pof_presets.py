"""Permalink (Begrenzen, Einrasten), Schnellstart-Beispiele und neuer Datensatz (Standardmuster aus dem Demo-Portfolio)."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import pof_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (kleinerer Wert bei Gleichstand)."""
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _lage(value):
    text = str(value).strip().lower()
    if text not in C.LAGEN:
        raise ValueError(value)
    return text


SETTING_SPECS = {
    "lage_select": SettingSpec("lage", _lage, C.DEFAULT_LAGE),
    "n_select": SettingSpec("n", _naechster(C.N_WERTE), C.DEFAULT_N, C.N_WERTE[0], C.N_WERTE[-1]),
    "c_select": SettingSpec("c", _naechster(C.C_WERTE), C.DEFAULT_C, C.C_WERTE[0], C.C_WERTE[-1]),
    "daten_seed": SettingSpec("seed", int, C.DEFAULT_SEED, C.SEED_MIN, C.SEED_MAX),
}
PRESET_KEYS = {"lage": "lage_select", "n": "n_select", "c": "c_select", "seed": "daten_seed"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, eingerastet und auf die Grenzen begrenzt; Unlesbares wird ignoriert."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError, OverflowError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params():
    """Die Adresszeile spiegelt die Konfiguration wider."""
    try:
        for state_key, spec in SETTING_SPECS.items():
            st.query_params[spec.url_param] = str(st.session_state[state_key])
    except Exception:
        pass


def aktives_preset():
    """Name des Beispiels, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, SETTING_SPECS[state_key].default) == preset[key] for key, state_key in PRESET_KEYS.items()):
            return name
    return None


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name][key]


def sidebar_presets():
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), type="primary" if name == aktiv else "secondary",
                  key=f"preset_{name}")


def neuer_datensatz():
    st.session_state["daten_seed"] = random.randint(C.SEED_MIN, C.SEED_MAX)
