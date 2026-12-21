"""Feste Annahmen, Regler-Werte, Beispiele und Farben der Demo."""

# Welt der Demo: 8 x 8, jede Zelle mit Wahrscheinlichkeit 22 % ein Regal, Rutschen 0,1, Start unten links, Ziel oben rechts. Welt-Zufalls-Seed 908 ist ein ausgesuchtes Beispiel, keine Messung.
RASTER = 8
LABYRINTH = 908
P_RUTSCHEN = 0.1

LAGEN = ("zufall", "experte", "mix", "schlecht")
LAGE_NAME = {"zufall": "Zufall", "experte": "Experte mit Rauschen", "mix": "Mischung", "schlecht": "Experte mit Fehlern"}
LAGE_HILFE = {
    "zufall": "Jede Richtung gleich wahrscheinlich.",
    "experte": "Die optimale Richtung, mit Wahrscheinlichkeit 0,2 eine zufällige.",
    "mix": "Je Fahrt eine Münze: mit Wahrscheinlichkeit 1/2 Zufall, sonst Experte mit Rauschen.",
    "schlecht": "Wie der Experte, aber in jeder Zelle mit Wahrscheinlichkeit 1/4 eine fest gezogene Zufallsrichtung statt der optimalen.",
}

N_WERTE = (500, 2000, 10000)
N_ALLE = (500, 1000, 2000, 5000, 10000, 20000, 50000)
# Werte des Reglers c (0 = kein Abzug); in der Messung zusätzlich 0,1, 1000 und 3000.
C_WERTE = (0, 0.3, 1, 3, 10, 30, 100, 300)
C_MESSUNG = (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000)

# Messreihe
N_NIE = 500                      # Zählung "nie Belegtes wird doch gewählt": Datenmenge ...
C_NIE = (0, 1, 30, 100)          # ... und Werte von c
LAB_ERSTES = 200
LAB_ANZAHL = 60
P_WERTE_MESSUNG = (0.0, 0.1, 0.2)

# Schwelle: ein Abzug gilt als "kippt", wenn der gap um mehr als diesen Betrag schlechter ist als ohne Abzug.
SCHWELLE_KIPPT = 0.05
WERT_DER_FALLE = 100.0          # Betrag des Werts eines nie belegten Paars bei Belohnung A (V_min = -100)

DEFAULT_LAGE = "experte"
DEFAULT_N = 500
DEFAULT_C = 1
DEFAULT_SEED = 3001
SEED_MIN, SEED_MAX = 1, 999999

PRESETS = {
    "Experte, wenig Daten": {"lage": "experte", "n": 500, "c": 1, "seed": 3001},
    "Zu viel Misstrauen": {"lage": "experte", "n": 500, "c": 100, "seed": 3001},
    "Experte mit Fehlern": {"lage": "schlecht", "n": 2000, "c": 1, "seed": 3001},
    "Zufallsdaten, viele": {"lage": "zufall", "n": 10000, "c": 1, "seed": 3001},
}
PRESET_HELP = {
    "Experte, wenig Daten": "500 Übergänge von einem guten, leicht verrauschten Fahrer.",
    "Zu viel Misstrauen": "Dieselben Daten, aber ein Abzug von c = 100.",
    "Experte mit Fehlern": "2000 Übergänge von einem Fahrer, der in etwa einem Viertel der Zellen einer fest gezogenen Zufallsrichtung folgt.",
    "Zufallsdaten, viele": "10 000 Übergänge von zufälligem Fahren.",
}

FARBE_ABZUG = "#d62728"
FARBE_AUSSCHLUSS = "#1f77b4"
FARBE_BATCHQ = "#ff7f0e"
FARBE_REFERENZ = "#2ca02c"
FARBE_ZUFALL = "#7f7f7f"
FARBE_WEG = "#111111"
FARBE_HART = "#9467bd"           # Vergleich harter Ausschluss
