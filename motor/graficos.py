"""Gráficos del reporte: curva de ganancia y lift por decil."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import metricas  # noqa: E402

AZUL, GRIS, NARANJA = "#2a6fdb", "#9aa1ab", "#e8833a"


def curva_ganancia(y, score, regla, titulo, ruta):
    fig, ax = plt.subplots(figsize=(7, 5))
    for s, nombre, color in ((score, "Modelo (p_pago)", AZUL), (regla, "Regla: tipo de inicio", NARANJA)):
        x, g = metricas.curva_ganancia(y, s)
        ax.plot(x * 100, g * 100, color=color, lw=2.2,
                label=f"{nombre} · AUC {metricas.auc(y, s):.3f} · Lift@10 {metricas.lift_at(y, s, .1):.1f}x")
    ax.plot([0, 100], [0, 100], "--", color=GRIS, lw=1.2, label="Azar")
    ax.axvline(20, color=GRIS, lw=0.8, ls=":")
    ax.set_xlabel("% de cuentas gestionadas (ordenadas por score)")
    ax.set_ylabel("% de pagadores capturados")
    ax.set_title(titulo, fontsize=11)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.grid(alpha=.25); ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def lift_deciles(y, score, titulo, ruta):
    d = metricas.deciles(y, score)
    fig, ax = plt.subplots(figsize=(7, 4))
    barras = ax.bar(d["decil"], d["lift"], color=AZUL)
    ax.axhline(1, color=GRIS, lw=1, ls="--")
    for b, v in zip(barras, d["lift"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.1f}x", ha="center", fontsize=8.5)
    ax.set_xticks(d["decil"])
    ax.set_xlabel("Decil de score (1 = 10 % más alto)"); ax.set_ylabel("Lift (tasa del decil / tasa global)")
    ax.set_title(titulo, fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)
