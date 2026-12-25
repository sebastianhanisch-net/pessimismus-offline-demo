"""Wie viel Misstrauen gegen Lücken? Pessimismus beim Lernen aus Logdaten - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Teil der Reihe „Offline-Reinforcement-Learning“. Ein Lagerroboter lernt nur aus Logdaten, also aus Fahrten, die jemand anderes gemacht hat. Was darin nie vorkommt, wird fest mit -100 bewertet;
was dünn belegt ist, bekommt einen Abzug c / √n. Wie groß soll c sein?

Lauffähig mit: streamlit run app.py
"""

import os

# BLAS auf einen Thread: muss vor dem ersten numpy-Import stehen.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

import pof_auswertung as A  # noqa: E402
import pof_constants as C  # noqa: E402
import pof_hand as H  # noqa: E402
import pof_rechnung as R  # noqa: E402
import pof_visualization as V  # noqa: E402
from pof_layout import dunkles_design, kopf_css  # noqa: E402
from pof_presets import (  # noqa: E402
    init_session_state_defaults,
    load_permalink_settings,
    neuer_datensatz,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Misstrauen gegen Lücken – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False)
def _instanz():
    return R.instanz()


@st.cache_data(show_spinner=False, max_entries=32)
def _live(lage, n, seed, c):
    return R.live(_instanz(), lage, n, seed, c)


def _z(x, stellen=3):
    return A.zahl(x, stellen)


def _tausend(n):
    return f"{int(n):,}".replace(",", " ")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in pof_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Misstrauen gegen Lücken")
nie30 = A.nie_belegt(30)
hart_kippt = A.hart_kippt_zellen()
st.markdown(
    f"""
Ein Lagerroboter soll den Weg durch ein Regallager lernen, **ohne selbst zu fahren**: Er bekommt nur **Logdaten**, also aufgezeichnete Fahrten anderer. Er weiß dann nicht, was passiert, wenn er etwas tut, das in den Daten **nie oder nur selten** vorkommt.
Wer das Unbekannte für gut hält, fährt gern dorthin und scheitert. Die Gegenidee heißt **Pessimismus**: Nie Gesehenes wird **sehr schlecht bewertet** (fest mit −100, so schlecht wie nie ankommen), dünn Belegtes bekommt einen **Abzug** von **c / √n** (n = Zahl der Belege).
Die Kernfrage: **Wie groß soll c sein?**

Die Antwort der Messung (Rutschen 0,1): **Schon wenn nie Belegtes mit −100 zählt, ist dort, wo es etwas zu gewinnen gibt, rund neun Zehntel des Gewinns geholt; ein kleiner Abzug (c = 1) holt den Rest.**
**Zu viel Misstrauen schadet nach dieser Regel:** ein großes c drückt belegte Richtungen unter −100, und dann wählt der Roboter nie Gesehenes (bei N = 500 und c = 30 in {nie30['datensaetze']} von {nie30['von']} Messdatensätzen in mindestens einer Zelle mit Belegen).
Darf er nie Belegtes **gar nicht** wählen (**harter Ausschluss**), ist der Abzug in {12 - len(hart_kippt)} von 12 gemessenen Zellen bis c = 3000 nie um mehr als 0,05 schlechter als ohne Abzug.
Ohne Rutschen bleibt für den Abzug praktisch nichts zu holen.

Weiter unten: die zwei Reiter **Wie viel Misstrauen?** und **Modell mit Abzug**, **🔬 Fachteil**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)
st.info(
    "**gap** ist der Abstand zum bestmöglichen Ergebnis, geteilt durch den Abstand des zufälligen Fahrens zum bestmöglichen: **0 = optimal, 1 = so schlecht wie zufällig**, über 1 = noch schlechter. "
    "Er wird aus dem bekannten Lagerplan **exakt** berechnet, nicht aus Probefahrten."
)

with st.expander("So funktioniert der Abzug", expanded=True):
    st.markdown(
        f"""
1. **Die Welt:** ein Raster {C.RASTER} × {C.RASTER} mit Regalen, Start unten links, Ziel oben rechts. Jeder Schritt kostet 1, das Ziel gibt 10. Mit Wahrscheinlichkeit 0,1 rutscht der Roboter quer ab.
2. **Die Logdaten:** aufgezeichnete Fahrten (höchstens 64 Schritte) eines Fahrers. Jeder Schritt ist ein **Übergang**: Zelle, Richtung, Belohnung, nächste Zelle. **N** zählt die Übergänge.
3. **Zählmodell:** Je Zelle und Richtung zählt man die Belege und merkt sich, wohin es wie oft ging. Darin wird dann geplant.
4. **Drei Arten zu planen:** **Batch-Q(0)** setzt Unbelegtes auf den Startwert 0 (für die Falle zu optimistisch). **Ohne Abzug** (c = 0) zählt nie Belegtes mit −100, der schlechtesten Bewertung ohne Abzug.
   **Mit Abzug** wird zusätzlich jedes belegte Paar um **c / √n** abgewertet: 1 Beleg kostet c, 100 Belege kosten c / 10. So kann ein belegtes Paar unter −100 fallen; dann ist das nie Belegte das scheinbar Beste.
   Als Vergleich zeigt das Bild den **harten Ausschluss**: nie Belegtes darf gar nicht gewählt werden.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Beispiel zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden: Datenlage, Datenmenge, Abzug c und Datensatz.")
    sidebar_presets()
    st.markdown("---")
    st.caption(
        f"Reiter 1 zeigt vorgerechnete Mittelwerte über {C.LAB_ANZAHL} Welten. Reiter 2 rechnet live in **einer** Beispielwelt (Welt-Zufalls-Seed {C.LABYRINTH}, ein ausgesuchtes Beispiel, keine Messung)."
    )

tab1, tab2 = st.tabs(["Wie viel Misstrauen?", "Modell mit Abzug"])

# --- Reiter 1 ------------------------------------------------------------------------------------------------------------------------------------

with tab1:
    st.markdown("**Der Roboter hat nur Logdaten. Wie sehr soll er dem misstrauen, was darin nur dünn belegt ist?**")
    s1, s2 = st.columns(2)
    with s1:
        lage = st.selectbox("Datenlage", list(C.LAGEN), format_func=C.LAGE_NAME.get, key="lage_select",
                            help=" ".join(f"{C.LAGE_NAME[k]}: {C.LAGE_HILFE[k]}" for k in C.LAGEN))
    with s2:
        N = st.select_slider("Datenmenge N (Übergänge)", options=list(C.N_WERTE), format_func=_tausend, key="n_select",
                             help="So viele Übergänge enthält der Datensatz (ganze Fahrten, bis N erreicht sind).")
    st.plotly_chart(V.build_misstrauen(lage, N), width="stretch", key="misstrauen")
    st.caption(
        f"{C.LAGE_NAME[lage]}, N = {_tausend(N)}: Mittelwerte über {C.LAB_ANZAHL} Welten (Raster {C.RASTER} × {C.RASTER}, Rutschen 0,1), je ein Datensatz je Welt; die senkrechten Striche sind der Standardfehler über die Welten. "
        "Die x-Achse ist nicht gleichmäßig: ab 0,3 ist jeder Wert etwa dreimal so groß wie der vorige. Die waagerechte Linie „ohne Abzug“ gehört zur Regel −100."
    )
    art, text = A.verdict_misstrauen(lage, N)
    getattr(st, art)(text)

# --- Reiter 2 ------------------------------------------------------------------------------------------------------------------------------------

with tab2:
    st.markdown("**Wo am Weg sitzt das Misstrauen?**")
    t1, t2 = st.columns([3, 1])
    with t1:
        c = st.select_slider("Abzug c", options=list(C.C_WERTE), format_func=A.c_text, key="c_select",
                             help="Je Paar mit n Belegen wird c / √n von der erwarteten Belohnung abgezogen. 0 = kein Abzug. Nie Belegtes zählt immer −100.")
    with t2:
        st.button("🎲 Neuer Datensatz", width="stretch", on_click=neuer_datensatz)
    seed = int(st.session_state["daten_seed"])
    sync_query_params()
    st.caption(
        f"Datensatz: {C.LAGE_NAME[lage]}, N = {_tausend(N)} (beides aus Reiter 1), **Daten-Zufalls-Seed {seed}**, Welt-Zufalls-Seed {C.LABYRINTH}. "
        "Ein Datensatz in einer Welt ist **ein Beispiel**, kein Befund."
    )
    live = _live(lage, int(N), seed, c)
    inst = _instanz()
    kz = live["kennzahlen"]
    weg = R.bester_weg(inst)
    abzug = R.abzug_je_zelle(kz["n_beste"], c)
    bild, rechts = st.columns([3, 2])
    with bild:
        st.plotly_chart(V.build_raster(inst, weg, kz["n_beste"], kz["fehlt"], abzug), width="stretch", key="raster")
        st.caption(
            "Farbe und Zahl: Belege der **besten** Richtung dieser Zelle (dunkler = öfter gesehen). Roter Balken und Zahl auf dem besten Weg (gepunktet, ohne Rutschen gezeichnet): Abzug c / √n, "
            "voll bei 10. ✕: eine vom besten Weg besuchte Zelle, deren beste Richtung nie belegt ist (diese Richtung zählt dort −100)."
        )
    with rechts:
        g = live["gaps"]
        st.markdown(f"Wie viel vom besten Weg ist belegt? **{A.anteil_text(live['weg_abdeckung'])}** seiner (abgezinsten) Besuche.")
        unterschied = round(round(g[c], 3) - round(g[0], 3), 3)
        m1, m2 = st.columns(2)
        m1.metric(f"gap mit c = {A.c_text(c)}", _z(g[c]), delta=None if unterschied == 0 else _z(unterschied) + " gegen ohne Abzug", delta_color="inverse")
        m2.metric("gap ohne Abzug", _z(g[0]))
        m3, m4 = st.columns(2)
        m3.metric("Referenz", _z(live["gap_referenz"]), help="Beste Politik, wenn jedes nie Belegte −100 zählt, geplant mit dem wahren Lagerplan. Keine obere Schranke.")
        m4.metric("Batch-Q(0)", _z(live["gap_batchq"]))
        summe = c * kz["B_teil"]
        vergleich = f"Zum Vergleich (Regel der Demo): ein nie belegtes Paar wird mit −{C.WERT_DER_FALLE:.0f} bewertet (Betrag {C.WERT_DER_FALLE:.0f})."
        if not np.isnan(kz["B"]):
            st.metric("Abzug des besten Wegs: c · B", _z(summe, 2),
                      help="B = Summe der (abgezinsten) Besuche des besten Wegs, je geteilt durch √Belege. Der Weg ist hier ganz belegt.")
            st.caption(f"{vergleich} Faustregel aus der Messung: c · B kippt nicht an einer festen Zahl, sondern meist erst deutlich über {C.WERT_DER_FALLE:.0f} "
                       f"(Median beim {_z(A.kipp_budget()['median'], 1)}-Fachen), in einzelnen Fällen schon darunter. „Kippt“ heißt hier: gap um mehr als 0,05 über dem bei c = 1.")
        else:
            st.metric("Abzug auf den belegten Zellen des besten Wegs", _z(summe, 2))
            fehlt = int(kz["fehlt"].sum())
            wer = "1 vom besten Weg besuchte Zelle hat" if fehlt == 1 else f"{fehlt} vom besten Weg besuchte Zellen haben"
            st.caption(f"{vergleich} Die Summe B ist hier **nicht definiert**: {wer} die beste Richtung nie belegt "
                       f"({A.anteil_text(kz['anteil_fehlt'])} der Besuche). Die Zahl zählt nur die belegten Zellen.")
        nie_alle, nie_mit = live["nie_belegt"][c]
        st.caption(f"Nie belegte Richtungen, die die Politik mit c = {A.c_text(c)} wählt: in Zellen mit Belegen **{nie_mit}**, in allen Zellen {nie_alle}.")
        st.dataframe([{"c": A.c_text(x), "gap": _z(g[x])} for x in sorted(g)], hide_index=True, width="stretch")
    art2, text2 = A.verdict_datensatz(c, g[c], g[0], live["gap_referenz"], live["nie_belegt"][c][0])
    getattr(st, art2)(text2)
    gl = A.kennzahlen()["gleichheit"]
    st.markdown(
        f"Dieselbe Politik entsteht, wenn man zuerst ein **Modell aus Zählungen** baut und darin plant (so wie hier) oder **Fitted Q Iteration** mit dem Mittel über die Belege und dem Abzug rechnet: "
        f"größte Abweichung der Q-Werte {gl['groesste_abweichung']:.0e} in {gl['faelle']} Vergleichen."
    )
    with st.expander("✏️ Rechnen von Hand"):
        st.markdown(
            """
Drei Zustände, Abzinsung ½, ein nie belegtes Paar zählt −10. In Zustand 0: **sicher** (100 Belege, Belohnung −1) und **riskant** (**ein** Beleg, Belohnung −½), beide führen zu Zustand 1. Dort ist **eine** Aktion belegt (100 Belege, −1, ins Ende), die drei anderen wurden nie gesehen.

- **Batch-Q(0)** (Unbelegtes = 0): V(1) = 0, Q(0) = (−1; −½; 0; 0) für (sicher, riskant, nie belegt, nie belegt): es wählt etwas **nie Gesehenes**.
- **Ohne Abzug** (nie Belegtes zählt −10): V(1) = −1, Q(0) = (−3/2; −1; −10; −10): es wählt **riskant**, obwohl dahinter nur ein Beleg steht.
- **Abzug c:** V(1) = −1 − c/10, Q(0, sicher) = −3/2 − 3c/20, Q(0, riskant) = −1 − 21c/20. **Umschlag bei c = 5/9:** darunter „riskant“, darüber „sicher“ (bis c ≈ 56,7; darüber fällt auch „sicher“ unter −10, und etwas nie Gesehenes gewinnt wieder).
            """
        )
        st.dataframe([{"c": A.c_text(x), "Q(0, sicher)": _z(float(H.q_sicher(x))), "Q(0, riskant)": _z(float(H.q_riskant(x))), "Wahl": "riskant" if H.q_riskant(x) > H.q_sicher(x) else "sicher"}
                      for x in (0, 0.55, 0.56, 1)], hide_index=True, width="stretch")

st.markdown("---")

# --- Fachteil ------------------------------------------------------------------------------------------------------------------------------------

with st.expander("🔬 Fachteil: Messung, Voraussetzungen, Literatur"):
    anteile = A.gewinnanteile(1)
    werte = [a for _, _, a in anteile]
    nie = {c_: A.nie_belegt(c_) for c_ in C.C_NIE}
    st.markdown(
        f"""
**Nie Belegtes wird trotzdem gewählt.** Es zählt fest −100. Liegen belegte Richtungen gleichauf (bei c = 0, etwa in Schleifen) oder darunter (durch den Abzug), wählt die Politik nie Gesehenes (beim harten Ausschluss nur in Zellen ganz ohne Beleg). N = 500, p = 0,1, je {nie[0]['von']} Messdatensätze, „in mindestens einer Zelle mit Belegen“:
        """
    )
    st.dataframe([{"c": A.c_text(x), "Datensätze": f"{v['datensaetze']} von {v['von']}", "davon schon am Start": v["start"], "mittlerer Besuchsanteil solcher Wahlen": A.anteil_text(v["besuchsanteil"])}
                  for x, v in nie.items()], hide_index=True, width="stretch")
    st.markdown(
        f"""
**Neun Zehntel.** In {len(anteile)} von {len(C.LAGEN) * len(C.N_WERTE)} Zellen (Datenlage × N) gewinnt c = 1 gegenüber Batch-Q(0) mehr als 0,05 gap. Dort bringt schon c = 0 (nie Belegtes zählt −100) im Mittel **{_z(float(np.mean(werte)), 2)}** dieses Gewinns (Zellen: {_z(min(werte), 2)} bis {_z(max(werte), 2)}).
Die Zellen sind nach dem Ergebnis ausgewählt und nicht unabhängig: die unabhängige Einheit sind die {C.LAB_ANZAHL} Welten.

**Welches c?** In diesen Daten, bei dieser Belohnung, kommt c = 1 oder c = 3 in 11 von 12 Zellen auf drei Nachkommastellen an das beste gemessene c heran (Ausnahme Mischung, N = 500). Das beste c ist dabei mit dem richtigen Ergebnis gewählt; eine Regel ist das nicht.

**Kippschwelle** ist der erste gemessene Wert c, ab dem der Abzug im Mittel um mehr als 0,05 schlechter ist als ohne Abzug (c = 0 derselben Regel). Gemessen auf c ∈ {{0,1; 0,3; 1; 3; 10; 30; 100; 300; 1000; 3000}}.
Die Deckelung aus der Theorie (kein Q unter −100) hilft nicht: in den meisten Zellen kippt sie beim selben c, in zweien sogar früher.
Der **harte Ausschluss** (nie Belegtes darf nicht gewählt werden) kippt nur in {len(A.hart_kippt_zellen())} von 12 Zellen: die Kippschwelle hängt an der Regel −100.
        """
    )
    zeilen = []
    for k in C.LAGEN:
        for nn in C.N_WERTE:
            z = A.zelle(k, nn)
            ohne, mit = A.erstes_c_kippt(z), A.erstes_c_kippt(z, "deckel")
            hart = A.erstes_c_kippt_hart(A.zelle_hart(k, nn))
            zeilen.append({"Datenlage": C.LAGE_NAME[k], "N": _tausend(nn), "Regel −100": "nie" if ohne is None else A.c_text(ohne),
                           "Regel −100 mit Deckelung": "nie" if mit is None else A.c_text(mit), "harter Ausschluss": "nie" if hart is None else A.c_text(hart)})
    st.dataframe(zeilen, hide_index=True, width="stretch")

    zc = A.zelle("experte", 500)
    weg_zellen = A.spearman_je_zelle("weg_abdeckung")
    st.markdown(
        f"""
**Der Abzug allein rettet nicht.** Behandelt man nie belegte Paare optimistisch (Wert 0) und zieht nur c = 1 ab, ist der gap bei Experte mit Rauschen, N = 500 bei **{_z(zc['optimistisch_c1'][0])}** (gegen {_z(zc['c1'][0])}, wenn nie Belegtes −100 zählt).

**Die Referenz ist keine obere Schranke.** Sie ist die beste Politik, wenn jedes nie Belegte −100 zählt, mit dem wahren Lagerplan geplant. In einigen Fällen ist die gelernte Politik ohne Abzug sogar besser.

**Die Abdeckung des besten Wegs ordnet die Fälle besser als der Anteil belegter Paare.** Rangkorrelation mit dem gap (über alle Datenlagen und Datenmengen zusammen; innerhalb einer Zelle schwächer, ohne Abzug zwischen {_z(min(weg_zellen), 2)} und {_z(max(weg_zellen), 2)}).
Abdeckung entlang des besten Wegs heißt: Anteil seiner Besuche, deren Paar belegt ist. Bei der Referenz ist der Zusammenhang zum Teil gebaut: ein ganz belegter Weg gibt dort immer gap 0.
        """
    )
    haupt = A.lade("pof_haupt.csv")
    st.dataframe(
        [{"Datenmaß": name, "gap Referenz": _z(A.spearman(haupt[sp], haupt["referenz"]), 2), "gap ohne Abzug": _z(A.spearman(haupt[sp], haupt["ausschluss"]), 2)}
         for name, sp in (("Abdeckung entlang des besten Wegs", "weg_abdeckung"), ("Anteil belegter Paare", "abdeckung"))],
        hide_index=True, width="stretch",
    )
    kb = A.kipp_budget()
    st.markdown(
        f"""
**Faustregel Weg-Budget** (nur für die Regel „nie Belegtes zählt −100“; beim harten Ausschluss gibt es diese Grenze nicht). B = Σ d(s) / √n(s, π\\*(s)) über den besten Weg (d = abgezinste Besuche). Von {len(haupt['welt'])} Fällen haben {kb['faelle']} einen ganz belegten Weg, {kb['kippt']} davon kippen bis c ≈ 3000.
Kipp-c heißt hier: erstes c, dessen gap um mehr als 0,05 über dem bei **c = 1** liegt (nicht über c = 0 wie bei der Kippschwelle oben).
Auf einem feinen Gitter (Faktor 1,04) liegt das gemessene Kipp-c im Median beim **{_z(kb['median'], 1)}-Fachen** von 100 / B, das kleinste Verhältnis ist {_z(kb['minimum'], 2)} ({kb['unter_eins']} Fälle unter 1). Das ist eine Faustregel, **keine Schranke** und kein Satz.

**c ist in Einheiten der Belohnung.** Die Zahlen gelten für Schritt −1 und Ziel +10. Bei Schritt 0 und Ziel +10 entsteht dieselbe Politik erst mit c / 10,9; ein unverändert übernommenes c wäre dort rund elfmal so groß.
Dort ist Batch-Q(0) außerdem dasselbe wie ohne Abzug (nie Belegtes zählt den schlechtesten Wert, dort 0).

**Andere Rutschwahrscheinlichkeiten (N = 500, gleiche Welten und Seeds):**
        """
    )
    ru = A.lade("pof_rutschen.csv")
    zeilen = []
    for p in (0.0, 0.2):
        for k in C.LAGEN:
            m = A.auswahl(ru, p=p, lage=k, N=500.0)
            zeilen.append({"p": _z(p, 1), "Datenlage": C.LAGE_NAME[k], "Batch-Q(0)": _z(ru["batchq"][m].mean()), "ohne Abzug": _z(ru["ausschluss"][m].mean()),
                           "c = 1": _z(ru["c1"][m].mean()), "c = 30": _z(ru["c30"][m].mean())})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.markdown(
        """
Ohne Rutschen (p = 0) bringt der Abzug c = 1 über c = 0 hinaus praktisch nichts (Regel −100).

**Abgrenzung.** „Pessimismus“ ist hier der Abzug c / √n auf der Belohnung beim Planen im Zählmodell (Politik-Iteration). Er ist **nicht** CQL (Conservative Q-Learning), das einen Strafterm auf Aktionen der aktuellen Policy legt.
Das Wort **Off-policy** in [Off-Policy-Bewertung](https://sebastianhanisch-off-policy-demo.streamlit.app/) meint das Bewerten einer festen Policy, hier wird gelernt.

**Literatur** (mit der Stelle, auf die sich der Satz stützt; die Demo übernimmt keine Zahl daraus, und die Sätze dort haben eigene Voraussetzungen, hier nicht nachgemessen):
- Jin, Yang, Wang (2021), *Is Pessimism Provably Efficient for Offline RL?* (arXiv 2012.15085): Abzug als Erkundungsbonus mit umgekehrtem Vorzeichen; Satz 4.4 (lineare MDPs): in der oberen Schranke für den Abstand zur optimalen Politik zählt von den Daten nur, wie gut sie deren Weg abdecken.
- Rashidinejad u. a. (2021), *Bridging Offline RL and Imitation Learning* (arXiv 2103.12021): pessimistische Wert-Iteration (VI-LCB, Algorithmus 3) mit Abzug proportional zu V_max · √(Logarithmusfaktor / n); Satz 6 braucht eine Konzentrierbarkeit nur der optimalen Politik (Definition 1). Mit der Regel der Demo nur in der Grundform verwandt.
- Li u. a. (2022), arXiv 2204.05275: derselbe Ansatz im Zählmodell mit Bernstein-Abzug (Algorithmus 1); Satz 1 und die untere Schranke in Satz 2: bis auf Logarithmusfaktoren minimax-optimale Datenmenge für tabellarische MDPs.
- Fujimoto, Meger, Precup (2019), BCQ (arXiv 1812.02900): Planen nur auf Aktionen aus dem Batch; die Zusage „mindestens so gut wie das Verhalten“ (Abschnitt 4.1, Satz 4) gilt dort für deterministische MDPs und einen kohärenten Batch.
- Kumar u. a. (2020), CQL (arXiv 2006.04779): zur Abgrenzung; ein Strafterm auf die Q-Werte, mit dem der erwartete Q-Wert der Politik in den gesehenen Zuständen mit hoher Wahrscheinlichkeit nicht über ihrem wahren Wert liegt (Satz 3.2, unter Bedingungen an das Strafgewicht).
        """
    )

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Ein Vehikel:** Raster 8 × 8, jede Zelle mit Wahrscheinlichkeit 22 % ein Regal, Belohnung −1 je Schritt und +10 im Ziel, Abzinsung 0,99, Fahrten bis 64 Schritte | Alle Zahlen gelten nur dafür. Andere Größen, Gefahrzellen oder ein zweites Vehikel sind nicht gemessen. |
| **Rutschen 0, 0,1 oder 0,2** (die Bilder zeigen 0,1) | Ohne Rutschen bringt der Abzug c = 1 über c = 0 hinaus praktisch nichts; andere Werte sind nicht gemessen. |
| **Nie Belegtes zählt −100** | Darf die Politik nie Belegtes gar nicht wählen (harter Ausschluss), sieht „zu viel Misstrauen“ anders aus: Kippschwelle, Kipp-c und Weg-Budget gelten nur für die Regel −100. |
| **Tabelle statt Netz** | Mit einer Näherung (Funktion statt Tabelle) ist der Abzug hier nicht gemessen. |
| **c fest gewählt** | Wie man c ohne Probefahrten wählt, misst diese Demo nicht. Das beste c je Zelle ist hier mit dem richtigen Ergebnis gewählt; eine Regel ist das nicht. |
| **c für Schritt −1, Ziel +10** | Bei anderer Belohnung dieselbe Zahl **nicht** übernehmen. |
| **Die Daten belegen einen brauchbaren Weg** | Sonst hilft in der Regel kein c: in den Messfällen mit Referenz-gap über 0,9 kam weder c = 0 noch ein gemessenes c unter 0,5 (Regel −100). Einzelne Treffer in anderen Datensätzen entstehen nur, weil die Politik nie Gesehenes ausprobiert. |
    """
)

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind Logdaten: Übergänge $(s, a, r, s')$ eines Fahrers in einem Markov-Entscheidungsproblem mit Zuständen $s$ (Zellen), Aktionen $a$ und Abzinsung $\gamma = 0{,}99$. Gesucht ist eine Politik, die allein daraus einen möglichst hohen Wert am Start hat.

| Symbol | Bedeutung |
|---|---|
| $n(s,a)$ | Zahl der Belege des Paars |
| $\hat P(s'\mid s,a)$, $\hat r(s,a)$ | Anteile der Folgezustände und mittlere Belohnung aus den Belegen |
| $c$ | Stärke des Misstrauens (in Einheiten der Belohnung) |
| $V_{\min}$ | Bewertung nie belegter Paare: die schlechteste ohne Abzug (nie ankommen), hier $-1/(1-\gamma) = -100$ |
| $d(s)$ | abgezinste Besuche der besten Politik |

**Planen mit Abzug.** Für belegte Paare ($n \ge 1$) und unbelegte:

$$Q(s,a) = \begin{cases} \hat r(s,a) - \dfrac{c}{\sqrt{n(s,a)}} + \gamma \sum_{s'} \hat P(s'\mid s,a)\, V(s') & n(s,a) \ge 1 \\ V_{\min} & n(s,a) = 0 \end{cases} \qquad V(s) = \max_a Q(s,a),\ V(\text{Ziel}) = 0$$

Mit $c > 0$ kann $Q$ eines belegten Paars unter $V_{\min}$ fallen; dann gewinnt im Maximum ein nie belegtes Paar.

**Kennzahl.** $\text{gap}(\pi) = \dfrac{V^*(s_0) - V^\pi(s_0)}{V^*(s_0) - V^{\text{zufall}}(s_0)}$, alle drei Werte exakt mit dem wahren Lagerplan.

**Weg-Budget** (eigene Herleitung, nur Faustregel): Entlang des besten Wegs summiert sich der Abzug zu $c \cdot B$ mit $B = \sum_s d(s)/\sqrt{n(s, \pi^*(s))}$; wird $c \cdot B$ so groß wie $|V_{\min}|$, wirkt der beste Weg schlechter als ein nie belegtes Paar (nur bei dieser Regel).

**Gleichstände.** Aktionen mit $Q \ge \max Q - 10^{-9}$ gelten als gleich; dann entscheidet ein fester Zufallsschlüssel je Datensatz, nie die Reihenfolge der Aktionen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
