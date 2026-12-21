"""Auswertung der vorgerechneten Messreihen (daten/*.csv) und die Urteilstexte der App. Alle Zahlen der App und der README kommen von hier."""

import csv
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

import pof_constants as C

DATEN = Path(__file__).resolve().parent / "daten"
TEXTSPALTEN = {"lage"}


@lru_cache(maxsize=None)
def lade(name):
    """CSV -> dict Spalte -> numpy-Array (Zahlen) bzw. Liste (lage)."""
    with open(DATEN / name, encoding="utf-8", newline="") as f:
        zeilen = list(csv.reader(f))
    kopf, daten = zeilen[0], zeilen[1:]
    out = {}
    for j, sp in enumerate(kopf):
        werte = [z[j] for z in daten]
        out[sp] = np.array(werte) if sp in TEXTSPALTEN else np.array([float(x) for x in werte])
    return out


def kennzahlen():
    return json.loads((DATEN / "pof_kennzahlen.json").read_text(encoding="utf-8"))


def auswahl(tab, **filter_):
    """Zeilenmaske für gegebene Spaltenwerte."""
    n = len(next(iter(tab.values())))
    maske = np.ones(n, dtype=bool)
    for k, v in filter_.items():
        maske &= tab[k] == v
    return maske


def mittel_se(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def spalte(c):
    """Spaltenname des Abzugs c (c = 0: ohne Abzug; die Spalte heißt in den CSV-Dateien "ausschluss" und meint die Regel "nie Belegtes zählt -100")."""
    return "ausschluss" if c == 0 else f"c{c:g}"


def zelle(lage, N, p=C.P_RUTSCHEN):
    """Kennzahlen (Mittel, Standardfehler) einer Zelle der Hauptmessung (p = 0,1)."""
    assert p == C.P_RUTSCHEN
    tab = lade("pof_haupt.csv")
    m = auswahl(tab, lage=lage, N=float(N))
    return {k: mittel_se(tab[k][m]) for k in tab if k not in ("welt", "lage", "N") and not np.isnan(tab[k][m]).any()}


def erstes_c_kippt(z, praefix="c", schwelle=C.SCHWELLE_KIPPT):
    """Erstes c des Gitters, dessen mittlerer gap um mehr als `schwelle` über dem ohne Abzug liegt; None = keines bis zum letzten c."""
    for c in C.C_MESSUNG:
        if z[f"{praefix}{c:g}"][0] > z["ausschluss"][0] + schwelle:
            return c
    return None


def zelle_hart(lage, N):
    """Vergleich harter Ausschluss (nie Belegtes darf nicht gewählt werden): dict c -> (Mittel, Standardfehler), c = 0 und alle gemessenen c."""
    tab = lade("pof_hart.csv")
    m = auswahl(tab, lage=lage, N=float(N))
    return {c: mittel_se(tab[f"hart{c:g}"][m]) for c in (0,) + C.C_MESSUNG}


def erstes_c_kippt_hart(z, schwelle=C.SCHWELLE_KIPPT):
    """Wie erstes_c_kippt, für den harten Ausschluss: gemessen gegen denselben harten Ausschluss ohne Abzug."""
    for c in C.C_MESSUNG:
        if z[c][0] > z[0][0] + schwelle:
            return c
    return None


def hart_kippt_zellen():
    """[(lage, N, c)] der Zellen, in denen auch beim harten Ausschluss ein c um mehr als 0,05 schlechter ist als ohne Abzug."""
    out = []
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            c = erstes_c_kippt_hart(zelle_hart(lage, N))
            if c is not None:
                out.append((lage, N, c))
    return out


def erstes_c_schlechter_als_zufall(z):
    for c in C.C_MESSUNG:
        if z[f"c{c:g}"][0] > 1.0:
            return c
    return None


def gewinnanteile(c=1, schwelle=C.SCHWELLE_KIPPT):
    """Zellen, in denen der Abzug c gegenüber Batch-Q(0) mehr als `schwelle` gewinnt, mit dem Anteil, den schon c = 0 bringt:
    (Mittel Batch-Q(0) - Mittel ohne Abzug) / (Mittel Batch-Q(0) - Mittel Abzug). Liste (lage, N, Anteil)."""
    out = []
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            z = zelle(lage, N)
            q0, au, pc = z["batchq"][0], z["ausschluss"][0], z[f"c{c:g}"][0]
            if q0 - pc > schwelle:
                out.append((lage, N, (q0 - au) / (q0 - pc)))
    return out


def raenge(x):
    """Ränge mit Mittelung bei Gleichstand (für Spearman)."""
    x = np.asarray(x, dtype=float)
    ordnung = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[ordnung[j + 1]] == x[ordnung[i]]:
            j += 1
        r[ordnung[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return r


def spearman(x, y, stellen=9):
    """Rangkorrelation; Werte vorher auf `stellen` Nachkommastellen gerundet, sonst ordnet Rundungsrauschen die vielen Nullen."""
    a = raenge(np.round(x, stellen))
    b = raenge(np.round(y, stellen))
    return float(np.corrcoef(a, b)[0, 1])


def kipp_budget():
    """Faustregel-Kennzahlen über die Fälle mit ganz belegtem bestem Weg: Verhältnis (gemessenes Kipp-c) / (100 / B)."""
    tab = lade("pof_budget.csv")
    hat = ~np.isnan(tab["kipp_c"])
    r = tab["kipp_c"][hat] * tab["B"][hat] / C.WERT_DER_FALLE
    return dict(faelle=int(len(tab["B"])), kippt=int(hat.sum()), median=float(np.median(r)), minimum=float(r.min()), unter_eins=int((r < 1).sum()),
                spearman=spearman(tab["kipp_c"][hat], C.WERT_DER_FALLE / tab["B"][hat]))


def nie_belegt(c):
    """Messreihe N = 500: Datensätze mit mindestens einer Zelle mit Belegen, in der die Politik mit diesem c eine nie belegte Richtung wählt."""
    tab = lade("pof_niebelegt.csv")
    m = tab["c"] == c
    return dict(datensaetze=int((tab["zellen"][m] > 0).sum()), von=int(m.sum()), start=int(tab["start"][m].sum()), besuchsanteil=float(tab["besuchsanteil"][m].mean()))


def spearman_je_zelle(spalte_mass, ziel="ausschluss"):
    """Rangkorrelation innerhalb jeder der 12 Zellen (Datenlage × N)."""
    h = lade("pof_haupt.csv")
    out = []
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            m = auswahl(h, lage=lage, N=float(N))
            out.append(spearman(h[spalte_mass][m], h[ziel][m]))
    return out


# ---------------------------------------------------------------- Texte

def zahl(x, stellen=3):
    """Dezimalkomma; ein Wert, der auf null rundet, heißt „0,000“ (nie „-0,000“)."""
    s = f"{x:.{stellen}f}"
    if float(s) == 0.0:
        s = s.lstrip("-")
    return s.replace(".", ",")


def c_text(c):
    return f"{c:g}".replace(".", ",")


def anteil_text(x, stellen=1):
    """Anteil als Prozent; ein Wert knapp unter 1 oder über 0 heißt nie „100,0 %“ bzw. „0,0 %“."""
    s = zahl(100 * x, stellen)
    kleinstes = 10.0 ** -stellen
    if x < 1 - 1e-12 and s == zahl(100, stellen):
        return f"über {zahl(100 - kleinstes, stellen)} %"
    if x > 1e-12 and s == zahl(0, stellen):
        return f"unter {zahl(kleinstes, stellen)} %"
    return f"{s} %"


def _wert_c(c):
    """c mit dem Hinweis, wenn der Wert weder im Bild noch im Regler vorkommt."""
    return f"c = {c_text(c)}" + (" (im Bild nicht mehr gezeigt)" if c > C.C_WERTE[-1] else "")


def verdict_misstrauen(lage, N):
    """Urteil unter dem Bild von Reiter 1: aus den Mittelwerten der 60 Welten dieser Zelle."""
    z = zelle(lage, N)
    q0, au, c1, ref = z["batchq"][0], z["ausschluss"][0], z["c1"][0], z["referenz"][0]
    teile = []
    if q0 - c1 > C.SCHWELLE_KIPPT:
        art = "success"
        teile.append(f"Hier ist viel zu holen: Batch-Q(0) hat gap **{zahl(q0)}**. Schon nie belegte Richtungen mit −100 zählen zu lassen (ohne Abzug) senkt ihn auf **{zahl(au)}**, ein Abzug c = 1 auf **{zahl(c1)}**.")
    else:
        art = "info"
        teile.append(f"Hier ist mit Misstrauen wenig zu holen: Batch-Q(0) hat gap {zahl(q0)}, ohne Abzug {zahl(au)}, c = 1 {zahl(c1)}.")
    if ref > 0.3:
        art = "warning"
        teile.append(f"Selbst die Referenz (jedes nie Belegte zählt −100) hat gap {zahl(ref)}: die Daten tragen den Weg in vielen Welten nicht.")
    kipp = erstes_c_kippt(z)
    zufall = erstes_c_schlechter_als_zufall(z)
    if kipp is None:
        teile.append(f"Bis c = {c_text(C.C_MESSUNG[-1])} ist der Abzug im Mittel nie um mehr als 0,05 schlechter als ohne Abzug.")
    else:
        teile.append(f"Ab {_wert_c(kipp)}, dem ersten solchen gemessenen Wert, ist der Abzug um mehr als 0,05 **schlechter** als ohne Abzug.")
        hart = erstes_c_kippt_hart(zelle_hart(lage, N))
        if hart is None:
            teile.append(f"Das liegt an der Regel „nie Belegtes zählt −100“: darf die Politik nie Belegtes gar nicht wählen, ist der Abzug hier bis c = {c_text(C.C_MESSUNG[-1])} nie um mehr als 0,05 schlechter.")
        else:
            teile.append(f"Auch wenn die Politik nie Belegtes gar nicht wählen darf, kippt es hier, aber erst ab {_wert_c(hart)}.")
    if zufall is not None:
        teile.append(f"Ab {_wert_c(zufall)} liegt der gap im Mittel über 1, also **schlechter als zufälliges Fahren**.")
    return art, " ".join(teile)


def verdict_datensatz(c, gap_c, gap_ausschluss, gap_referenz, nie_belegt=0):
    """Urteil für den einen Datensatz von Reiter 2.

    Verglichen werden die angezeigten (auf drei Nachkommastellen gerundeten) Zahlen, damit Urteil und Anzeige nie widersprechen.
    nie_belegt: Zahl der Zellen, in denen die Politik mit diesem c eine nie belegte Richtung wählt."""
    g, au, ref = (round(float(x), 3) for x in (gap_c, gap_ausschluss, gap_referenz))
    d = round(g - au, 3)
    womit = "c = 0 (ohne Abzug)" if c == 0 else f"c = {c_text(c)}"
    if ref > 0.5 and g > 0.5:
        text = (f"Mit diesem Datensatz ist nicht viel zu machen: die Referenz (jedes nie Belegte zählt −100) hat gap {zahl(ref)}, und auch mit {womit} ist der gap {zahl(g)}. "
                "Mit jedem nie Belegten als Falle führen die Fahrten nicht zuverlässig ans Ziel.")
        if c > 0 and d != 0:
            text += f" Ohne Abzug ist der gap {zahl(au)}."
        return "warning", text
    if ref > 0.5:
        text = f"Die Referenz (jedes nie Belegte zählt −100) hat gap {zahl(ref)}, mit {womit} ist der gap dennoch {zahl(g)}. "
        if nie_belegt > 0:
            text += (f"Die Politik wählt dabei in {nie_belegt} {'Zelle' if nie_belegt == 1 else 'Zellen'} eine nie belegte Richtung; dass sie ans Ziel kommt, ist in diesem Datensatz Glück. ")
        return "warning", text + "Aus den Daten folgt das nicht."
    if c == 0:
        return "info", f"c = 0 heißt: kein Abzug, nie Belegtes zählt −100. gap {zahl(au)}."
    if d > C.SCHWELLE_KIPPT:
        return "warning", f"**Zu viel Misstrauen** (nach der Regel „nie Belegtes zählt −100“): mit c = {c_text(c)} gap {zahl(g)}, ohne Abzug {zahl(au)}."
    if d > 0:
        return "warning", f"Der Abzug c = {c_text(c)} **schadet** in diesem Datensatz (nach der Regel „nie Belegtes zählt −100“): gap {zahl(g)} gegen {zahl(au)} ohne Abzug."
    if d < 0:
        text = f"Der Abzug hilft in diesem Datensatz: gap {zahl(g)} mit c = {c_text(c)} gegen {zahl(au)} ohne Abzug."
        if g > 0.5:
            return "info", text + f" Der gap bleibt aber weit vom Optimum (Referenz {zahl(ref)})."
        return "success", text
    text = f"Der Abzug c = {c_text(c)} ändert hier gegenüber ohne Abzug nichts Sichtbares (gap {zahl(g)} gegen {zahl(au)})."
    if g > 0.5:
        text += f" Beide bleiben weit vom Optimum (Referenz {zahl(ref)})."
    return "info", text
