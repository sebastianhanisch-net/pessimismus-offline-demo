"""Die beiden Bilder der Demo (Plotly; alle Achsen fest)."""

import math

import numpy as np
import plotly.graph_objects as go

import pof_auswertung as A
import pof_constants as C

# Balkenlänge: voller Zellenbreite entsprechen 10 Belohnungseinheiten Abzug (ein Schritt kostet 1); längere werden gekappt.
BALKEN_VOLL = 10.0


def _c_achse(c):
    return "0 (ohne Abzug)" if c == 0 else A.c_text(c)


def build_misstrauen(lage, N):
    """gap gegen Abzug c: Kurve mit Abzug (nie Belegtes zählt -100), Vergleichskurve mit hartem Ausschluss, Linien für Batch-Q(0), ohne Abzug, Referenz und wie Zufall."""
    z = A.zelle(lage, N)
    x = [_c_achse(c) for c in C.C_WERTE]
    y = [z[A.spalte(c)][0] for c in C.C_WERTE]
    se = [z[A.spalte(c)][1] for c in C.C_WERTE]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, name="mit Abzug c (nie Belegtes zählt −100)", mode="lines+markers", line=dict(color=C.FARBE_ABZUG, width=3), marker=dict(size=9),
                             error_y=dict(type="data", array=se, thickness=1.2, width=3), hovertemplate="c = %{x}<br>gap %{y:.3f}<extra></extra>"))
    h = A.zelle_hart(lage, N)
    fig.add_trace(go.Scatter(x=x, y=[h[c][0] for c in C.C_WERTE], name="mit Abzug c, nie Belegtes nie wählen (harter Ausschluss)", mode="lines+markers",
                             line=dict(color=C.FARBE_HART, width=2, dash="dash"), marker=dict(size=7, symbol="diamond"),
                             hovertemplate="c = %{x}<br>gap %{y:.3f} (harter Ausschluss)<extra></extra>"))
    for name, wert, farbe, strich in (
        ("Batch-Q(0)", z["batchq"][0], C.FARBE_BATCHQ, "dash"),
        ("ohne Abzug (c = 0)", z["ausschluss"][0], C.FARBE_AUSSCHLUSS, "dot"),
        ("Referenz (wahrer Lagerplan, nie Belegtes zählt −100)", z["referenz"][0], C.FARBE_REFERENZ, "dashdot"),
        ("wie zufälliges Fahren (gap 1)", 1.0, C.FARBE_ZUFALL, "solid"),
    ):
        fig.add_trace(go.Scatter(x=x, y=[wert] * len(x), name=name, mode="lines", line=dict(color=farbe, dash=strich, width=1.8),
                                 hovertemplate=f"{name}: %{{y:.3f}}<extra></extra>"))
    fig.update_xaxes(title_text="Abzug c je Paar mit n Belegen: c / √n", fixedrange=True, type="category")
    fig.update_yaxes(title_text="gap (0 = optimal, 1 = wie Zufall)", range=[-0.04, 1.25], fixedrange=True)
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25, x=0))
    return fig


def build_raster(inst, weg, n_beste, fehlt, abzug):
    """Das Raster: je Zelle die Zahl der Belege der besten Richtung (Farbe), auf dem besten Weg ein Balken für den Abzug.

    weg: Zellen des besten Wegs (ohne Rutschen), n_beste (S,), fehlt (S,) bool, abzug (S,) c / sqrt(n)."""
    w = inst.welt
    Z = np.full((w.zeilen, w.spalten), np.nan)
    zustand = {tuple(z): i for i, z in enumerate(w.zellen)}
    for (r, k), i in zustand.items():
        Z[r, k] = math.log10(n_beste[i] + 1)
    text = [["" for _ in range(w.spalten)] for _ in range(w.zeilen)]
    for r in range(w.zeilen):
        for k in range(w.spalten):
            if (r, k) not in zustand:
                text[r][k] = "Regal" if w.wand[r, k] else "nicht erreichbar"
            else:
                i = zustand[(r, k)]
                text[r][k] = f"{int(n_beste[i])} Belege der besten Richtung" + ("" if i != w.ziel else " (Ziel)")
    # Formen und Beschriftungen in einem Schritt setzen: einzeln hinzugefügt prüft Plotly jedes Mal alles neu (Sekunden statt Millisekunden).
    formen, texte = [], []

    def beschrifte(x, y, inhalt, groesse, farbe="#000000"):
        texte.append(dict(x=x, y=y, text=inhalt, showarrow=False, font=dict(size=groesse, color=farbe), bgcolor="rgba(255,255,255,0.82)"))

    for r in range(w.zeilen):
        for k in range(w.spalten):
            if w.wand[r, k]:
                formen.append(dict(type="rect", x0=k - 0.48, x1=k + 0.48, y0=r - 0.48, y1=r + 0.48, fillcolor="#444444", line=dict(width=0), layer="below"))
    for (r, k), i in zustand.items():
        auf_weg = i in weg
        beschrifte(k, r - 0.14, "Ziel" if i == w.ziel else ("Start " if i == w.start else "") + f"{int(n_beste[i])}", 13)
        if i == w.ziel:
            continue
        if fehlt[i]:
            beschrifte(k, r + 0.22, "✕", 16, C.FARBE_ABZUG)
        elif auf_weg and not math.isnan(abzug[i]):
            laenge = 0.88 * min(abzug[i] / BALKEN_VOLL, 1.0)
            formen.append(dict(type="rect", x0=k - 0.44, x1=k - 0.44 + max(laenge, 0.02), y0=r + 0.26, y1=r + 0.42, fillcolor=C.FARBE_ABZUG, line=dict(width=0)))
            beschrifte(k, r + 0.14, "−" + A.zahl(abzug[i], 2), 11, C.FARBE_ABZUG)

    ys, xs = zip(*(w.zellen[s] for s in weg))
    fig = go.Figure(
        data=[
            go.Heatmap(z=Z, colorscale="Blues", zmin=0, zmax=3, showscale=False, xgap=2, ygap=2, text=text, hovertemplate="%{text}<extra></extra>"),
            go.Scatter(x=list(xs), y=list(ys), mode="lines", line=dict(color=C.FARBE_WEG, width=3, dash="dot"), name="bester Weg", hoverinfo="skip"),
        ],
        layout=dict(shapes=formen, annotations=texte),
    )
    fig.update_xaxes(range=[-0.5, w.spalten - 0.5], showticklabels=False, fixedrange=True)
    fig.update_yaxes(range=[w.zeilen - 0.5, -0.5], showticklabels=False, fixedrange=True)
    fig.update_layout(height=560, margin=dict(l=4, r=4, t=4, b=4), showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
    return fig
