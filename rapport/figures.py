"""Génère les figures du rapport à partir des graphiques Plotly du dossier results/.

Usage (depuis la racine du projet) : python rapport/figures.py
"""
import base64
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "rapport", "figures")

GREY = "#b9b9b0"
BLUE = "#2f6fd6"
LIGHT_BLUE = "#9dbcec"
TEXT = "#222222"
MUTED = "#6b6b6b"

# Essai -> (variante, famille). Le dossier 2026-12-24_16h53min12sec (interrompu) n'a pas de courbes.
RUNS = [
    ("2026-12-23_21h01min31sec", "A1", "A. CNN simple"),
    ("2026-12-23_21h52min51sec", "A1", "A. CNN simple"),
    ("2026-12-24_16h56min54sec", "A1", "A. CNN simple"),
    ("2026-12-24_18h25min07sec", "A2", "A. CNN simple"),
    ("2026-12-24_19h36min08sec", "A3", "A. CNN simple"),
    ("2026-12-24_23h36min56sec", "B1", "B. Petit VGG"),
    ("2026-12-25_09h44min12sec", "B2", "B. Petit VGG"),
    ("2026-12-25_09h56min41sec", "B3", "B. Petit VGG"),
    ("2026-12-25_20h55min55sec", "C", "C. VGG 4 blocs"),
    ("2026-12-25_21h12min50sec", "C", "C. VGG 4 blocs"),
    ("2026-12-25_22h57min42sec", "C", "C. VGG 4 blocs"),
    ("2026-12-26_09h29min28sec", "C", "C. VGG 4 blocs"),
    ("2026-12-26_12h31min30sec", "C", "C. VGG 4 blocs"),
    ("2026-12-26_18h11min58sec", "D1", "D. ResNet-50"),
    ("2026-12-26_18h56min53sec", "D2", "D. ResNet-50"),
]

DTYPES = {"f8": np.float64, "f4": np.float32, "i1": np.int8, "i2": np.int16,
          "i4": np.int32, "u1": np.uint8, "u2": np.uint16, "u4": np.uint32}


def _array(values):
    """Plotly >= 6 encode les tableaux en base64 ({'bdata', 'dtype'})."""
    if isinstance(values, dict) and "bdata" in values:
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=DTYPES[values["dtype"]])
    return np.asarray(values, dtype=float)


def load_curves(run, metric):
    """Renvoie {'Train': array, 'Validation': array} pour une métrique d'un essai."""
    with open(os.path.join(RESULTS, run, metric + ".html"), encoding="utf-8") as f:
        html = f.read()
    start = html.index("[", html.index("Plotly.newPlot("))
    traces, _ = json.JSONDecoder().raw_decode(html[start:])
    return {t["name"]: _array(t["y"]) * (100 if metric == "Accuracy" else 1) for t in traces}


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)


def fmt(v):
    return f"{v:.1f}".replace(".", ",") + " %"


def best_validation_figure(curves):
    best = [curves[run]["Validation"].max() for run, _, _ in RUNS]
    variants = [v for _, v, _ in RUNS]
    dates = [f"{run[8:10]}/{run[5:7]}" for run, _, _ in RUNS]
    colors = [LIGHT_BLUE if v == "D1" else BLUE if v == "D2" else GREY for v in variants]
    scratch = max(b for b, v in zip(best, variants) if not v.startswith("D"))

    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(RUNS))
    ax.bar(x, best, width=0.6, color=colors)
    for xi, b in zip(x, best):
        ax.text(xi, b + 1.2, fmt(b), ha="center", va="bottom", fontsize=8.5, color=TEXT)
    i_ref = best.index(scratch)
    ax.plot([i_ref + 0.35, len(RUNS) - 0.4], [scratch, scratch], ls="--", lw=1.2, color=MUTED)
    ax.plot([-0.3, 0.5], [88, 88], ls="--", lw=1.2, color=MUTED)
    ax.text(0.7, 88, f"Meilleur CNN entraîné depuis zéro : {fmt(scratch)}",
            fontsize=8.5, color=MUTED, ha="left", va="center")

    ax.set_xticks(x, [f"{v}\n{d}" for v, d in zip(variants, dates)], fontsize=8.5)
    ax.set_yticks([])
    ax.set_ylim(0, 92)
    style(ax)

    # Accolades de famille sous l'axe
    families = []
    for i, (_, _, fam) in enumerate(RUNS):
        if families and families[-1][0] == fam:
            families[-1][2] = i
        else:
            families.append([fam, i, i])
    for fam, i0, i1 in families:
        ax.annotate("", xy=(i0 - 0.35, -0.17), xytext=(i1 + 0.35, -0.17), xycoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        ax.text((i0 + i1) / 2, -0.24, fam, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=MUTED)

    fig.subplots_adjust(bottom=0.25, top=0.97, left=0.02, right=0.99)
    fig.savefig(os.path.join(OUT, "validation_par_essai.svg"))
    plt.close(fig)


def curves_figure(curves):
    selected = [
        ("2026-12-23_21h52min51sec", "A1, SGD 0,1", GREY),
        ("2026-12-24_18h25min07sec", "A2, AdamW", "#8a8a80"),
        ("2026-12-26_12h31min30sec", "C, OneCycle 0,025", "#4d4d47"),
        ("2026-12-26_18h56min53sec", "D2, ResNet-50 affiné", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    # Étiquettes en bout de courbe, écartées d'au moins 3,5 points pour ne pas se chevaucher
    ends = sorted(((curves[run]["Validation"][-1], run) for run, _, _ in selected))
    label_y, previous = {}, -np.inf
    for value, run in ends:
        previous = max(value, previous + 3.5)
        label_y[run] = previous
    for run, label, color in selected:
        val = curves[run]["Validation"]
        epochs = np.arange(1, len(val) + 1)
        ax.plot(epochs, val, color=color, lw=1.8 if color == BLUE else 1.3)
        ax.text(epochs[-1] + 1.5, label_y[run], f"{label} ({fmt(val[-1])})", va="center", fontsize=8.5, color=color)
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("Accuracy de validation (%)", color=MUTED)
    ax.set_xlim(0, 135)
    ax.set_ylim(0, 90)
    ax.grid(axis="y", color="#e6e6e6")
    style(ax)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(bottom=0.14, top=0.97, left=0.07, right=0.99)
    fig.savefig(os.path.join(OUT, "courbes_validation.svg"))
    plt.close(fig)


def overfitting_figure(curves):
    run = "2026-12-23_21h52min51sec"
    acc = curves[run]
    epochs = np.arange(1, len(acc["Train"]) + 1)
    best = int(np.argmax(acc["Validation"]))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(epochs, acc["Train"], color=GREY, lw=1.3)
    ax.plot(epochs, acc["Validation"], color=BLUE, lw=1.6)
    ax.text(epochs[-1] + 1.5, acc["Train"][-1], f"Entraînement ({fmt(acc['Train'][-1])})", va="center",
            fontsize=8.5, color=MUTED)
    ax.text(epochs[-1] + 1.5, acc["Validation"][-1], f"Validation ({fmt(acc['Validation'][-1])})", va="center",
            fontsize=8.5, color=BLUE)
    ax.axvline(best + 1, color=MUTED, ls="--", lw=1)
    ax.text(best + 0, 20, f"Meilleure validation :\n{fmt(acc['Validation'][best])}, epoch {best + 1}",
            fontsize=8.5, color=MUTED, ha="right")
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("Accuracy (%)", color=MUTED)
    ax.set_xlim(0, 125)
    ax.set_ylim(0, 70)
    ax.grid(axis="y", color="#e6e6e6")
    style(ax)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(bottom=0.16, top=0.97, left=0.07, right=0.99)
    fig.savefig(os.path.join(OUT, "surapprentissage_A1.svg"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["svg.fonttype"] = "path"
    curves = {run: load_curves(run, "Accuracy") for run, _, _ in RUNS}
    best_validation_figure(curves)
    curves_figure(curves)
    overfitting_figure(curves)
    print("Figures écrites dans", OUT)
