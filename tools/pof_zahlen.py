"""Gibt alle Zahlen der README aus den vorgerechneten Daten aus (kurze Laufzeit, keine Neuberechnung).

Aufruf (im Repo-Ordner):  python tools/pof_zahlen.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pof_auswertung as A  # noqa: E402
import pof_constants as C  # noqa: E402
import pof_rechnung as W  # noqa: E402

H, R = A.lade("pof_haupt.csv"), A.lade("pof_rutschen.csv")


def main():
    print("Haupttabelle (p = 0,1, Mittel über 60 Welten)")
    print("lage N | abd weg | batchq ohne_Abzug c1 c10 c30 c100 ref | kipp ohne/Deckel | opt_c1 opt_c10 | verh")
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            z = A.zelle(lage, N)
            print(lage, N, "|", round(z["abdeckung"][0], 3), round(z["weg_abdeckung"][0], 3), "|", " ".join(A.zahl(z[k][0]) for k in ("batchq", "ausschluss", "c1", "c10", "c30", "c100", "referenz")),
                  "|", A.erstes_c_kippt(z), A.erstes_c_kippt(z, "deckel"), "|", A.zahl(z["optimistisch_c1"][0]), A.zahl(z["optimistisch_c10"][0]),
                  "|", A.zahl(z["gap_verhalten"][0]) if "gap_verhalten" in z else "-")
    for c in (1, 3, 10):
        a = A.gewinnanteile(c)
        v = [x for _, _, x in a]
        print(f"Gewinnanteil c={c}: {len(a)} Zellen, Mittel {np.mean(v):.3f}, {min(v):.3f} bis {max(v):.3f}", [(l, n) for l, n, _ in a])
    for lage in ("schlecht",):
        m = A.auswahl(H, lage=lage, N=500.0)
        print("gap Verhalten schlecht", A.mittel_se(H["gap_verhalten"][m]))
    m = A.auswahl(H, lage="experte", N=500.0)
    print("gap Verhalten experte", A.mittel_se(H["gap_verhalten"][m]))
    n = len(H["welt"])
    print("Fälle", n)
    for a_, b_ in (("c1", "ausschluss"), ("c3", "ausschluss"), ("c10", "ausschluss"), ("c30", "ausschluss"), ("c1", "batchq")):
        d = H[a_] - H[b_]
        print(f"{a_} schlechter als {b_}: >1e-9 {int((d > 1e-9).sum())}, >0,05 {int((d > 0.05).sum())}")
    d = H["ausschluss"] - H["referenz"]
    print("Ohne Abzug unter Referenz (< -1e-9):", int((d < -1e-9).sum()), "kleinster", d.min())
    voll = H["weg_abdeckung"] >= 1 - 1e-12
    print("Weg-Abdeckung 1:", int(voll.sum()), voll.mean(), "dort Referenz", H["referenz"][voll].mean(), H["referenz"][voll].max(), "ohne Abzug", H["ausschluss"][voll].mean(),
          "sonst", H["referenz"][~voll].mean(), H["ausschluss"][~voll].mean())
    for name, sp in (("weg", "weg_abdeckung"), ("abd", "abdeckung")):
        print("Spearman", name, "Ref", A.spearman(H[sp], H["referenz"]), "ohne Abzug", A.spearman(H[sp], H["ausschluss"]))
    print("Budget", A.kipp_budget())
    for c in C.C_NIE:
        nie = A.nie_belegt(c)
        print("Nie belegt gewählt, c", c, nie)
    tn = A.lade("pof_niebelegt.csv")
    for c in (0, 1):
        m = A.auswahl(tn, lage="zufall", c=float(c))
        print("  zufall c", c, int((tn["zellen"][m] > 0).sum()), "von", int(m.sum()), "Besuchsanteil", tn["besuchsanteil"][m].mean())
    wz, az = A.spearman_je_zelle("weg_abdeckung"), A.spearman_je_zelle("abdeckung")
    print("Spearman je Zelle (ohne Abzug): Weg", min(wz), max(wz), "Betrag größer als Anteil in", sum(abs(a) > abs(b) for a, b in zip(wz, az)))
    ref_schlecht = H["referenz"] > 0.9
    beste = np.min([H["ausschluss"]] + [H[f"c{c:g}"] for c in C.C_MESSUNG], axis=0)
    print("Referenz > 0,9:", int(ref_schlecht.sum()), "davon ohne Abzug oder mit einem c unter 0,5:", int((beste[ref_schlecht] < 0.5).sum()))
    waende = [W.instanz(w).welt.wand.mean() for w in range(C.LAB_ERSTES, C.LAB_ERSTES + C.LAB_ANZAHL)]
    print("Regalanteil der Messwelten: Mittel", np.mean(waende), "von", min(waende), "bis", max(waende))
    print("Harter Ausschluss: kippt in", A.hart_kippt_zellen())
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            h = A.zelle_hart(lage, N)
            print("  hart", lage, N, " ".join(f"c{c:g}={h[c][0]:.3f}" for c in (0, 1, 30, 300, 3000)))
    print("Gleichheit", A.kennzahlen()["gleichheit"])
    print("bestes c je Zelle (mit exaktem Wert gewählt)")
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            z = A.zelle(lage, N)
            mm = {c: z[f"c{c:g}"][0] for c in C.C_MESSUNG}
            best = min(mm, key=mm.get)
            print(f"  {lage} {N}: bestes {best} {mm[best]:.4f}, c1 {mm[1]:.4f}, c3 {mm[3]:.4f}")

    print("\nRutschen (p = 0, 0.1, 0.2; 28 Zellen je p)")
    for p in (0.0, 0.1, 0.2):
        for a_, b_ in (("c1", "ausschluss"), ("c1", "batchq"), ("ausschluss", "batchq")):
            besser = schlechter = 0
            for lage in C.LAGEN:
                for N in C.N_ALLE:
                    m = A.auswahl(R, p=p, lage=lage, N=float(N))
                    d = R[a_][m] - R[b_][m]
                    mi, se = A.mittel_se(d)
                    besser += mi < -2 * se and mi < -1e-9
                    schlechter += mi > 2 * se and mi > 1e-9
                    if mi > 2 * se and mi > 1e-9:
                        print(f"    schlechter: {lage} {N} {mi:+.4f} +- {se:.4f}")
            print(f"  p={p}: {a_} gegen {b_}: besser {besser}, schlechter {schlechter}")
        for a_ in ("c1", "c3", "c10"):
            worst = max((R[a_][A.auswahl(R, p=p, lage=l, N=float(N))].mean() - R["ausschluss"][A.auswahl(R, p=p, lage=l, N=float(N))].mean()) for l in C.LAGEN for N in C.N_ALLE)
            print(f"    größtes Zellmittel {a_} minus ohne Abzug bei p={p}: {worst:+.5f}")
        for lage in C.LAGEN:
            m = A.auswahl(R, p=p, lage=lage, N=500.0)
            print(f"    N=500 {lage}: batchq {R['batchq'][m].mean():.3f} ohne_Abzug {R['ausschluss'][m].mean():.3f} c1 {R['c1'][m].mean():.3f} c30 {R['c30'][m].mean():.3f}")


if __name__ == "__main__":
    main()
