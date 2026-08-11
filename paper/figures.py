import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.linewidth": 0.7, "savefig.dpi": 300})
OUT = "/sessions/bold-dreamy-johnson/mnt/outputs/"
R = json.load(open(OUT + "results.json"))

INK, ACC, WARN, MUT = "#1b2430", "#1f6feb", "#c0392b", "#7a8794"


def box(ax, x, y, w, h, text, fc="#ffffff", ec=INK, fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, text="", style="-|>", ls="-", col=INK, dy=0.018):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9,
                                 lw=0.9, color=col, linestyle=ls,
                                 shrinkA=1, shrinkB=1))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center",
                va="bottom", fontsize=6.5, color=MUT)


# ---------------------------------------------------------------- Fig 1: arch
fig, ax = plt.subplots(figsize=(6.9, 3.2))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

box(ax, 0.005, 0.62, 0.19, 0.28,
    "ESP32 Sensor Node\n(firmware)\nNORMAL / STEALTH /\nAGGRESSIVE phases", fc="#eef4ff")
box(ax, 0.005, 0.16, 0.19, 0.22,
    "Rogue Host\n(rogue_device.py)\nno shared secret", fc="#fdeeee")
box(ax, 0.305, 0.36, 0.205, 0.50,
    "Security Gateway :8080\n\n(a) IP trust-on-first-use\n     ids_gateway.py\n(b) HMAC-SHA256 +\n     nonce\n     ids_auth_gateway.py", fc="#fff8e6")
box(ax, 0.605, 0.36, 0.215, 0.50,
    "SENTINEL Detector :8090\n\nsliding window (W = 10)\ntrend features (20-D)\ntemporal autoencoder\nCUSUM evidence\n+ IsolationForest baseline", fc="#eaf7ef")
box(ax, 0.875, 0.66, 0.12, 0.20, "Live\nDashboard\nGET /", fc="#ffffff")
box(ax, 0.875, 0.36, 0.12, 0.20, "Adaptive\nAdversary\nai_controller", fc="#fdeeee")

arrow(ax, (0.195, 0.76), (0.305, 0.72))
ax.text(0.250, 0.795, "signed JSON\nPOST /", ha="center", va="bottom",
        fontsize=6.3, color=MUT, linespacing=1.2)
arrow(ax, (0.195, 0.27), (0.305, 0.45), col=WARN, ls="--")
ax.text(0.250, 0.185, "spoofed POST\nBLOCKED", ha="center", va="bottom",
        fontsize=6.3, color=WARN, linespacing=1.2)
arrow(ax, (0.510, 0.61), (0.605, 0.61))
ax.text(0.5575, 0.635, "forwarded", ha="center", va="bottom", fontsize=6.3, color=MUT)
arrow(ax, (0.820, 0.72), (0.875, 0.75))
ax.text(0.848, 0.885, "/state", ha="center", va="bottom", fontsize=6.3, color=MUT)
arrow(ax, (0.875, 0.47), (0.820, 0.50), style="<|-")
ax.text(0.848, 0.285, "/feedback", ha="center", va="bottom", fontsize=6.3, color=MUT)
arrow(ax, (0.935, 0.355), (0.100, 0.155), col=MUT, ls=":")
ax.text(0.52, 0.055, "GET /command   (adversary retunes fuzz and interval on the live device)",
        ha="center", va="bottom", fontsize=6.3, color=MUT)
fig.tight_layout(pad=0.2)
fig.savefig(OUT + "fig1_architecture.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------ Fig 2: pipeline
fig, ax = plt.subplots(figsize=(3.35, 4.0))
ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.03); ax.axis("off")
labels = ["raw reading  $x_t$   (7 JSON fields)",
          "sliding window buffer\n$W_t = (x_{t-9}, \\dots , x_t)$",
          "trend features  $\\phi(W_t)$\n4 channels $\\times$ 5 statistics = 20-D",
          "temporal autoencoder\n20-16-6-16-20, tanh\nMSE reconstruction error $e_t$",
          "sigmoid anomaly score $a_t$\nCUSUM evidence $E_t$\ngain 7.0, bias 0.40, leak 0.90",
          "ALARM  if  $E_t \\geq 50$"]
fcs = ["#ffffff", "#f4f7fb", "#eef4ff", "#eaf7ef", "#fff8e6", "#fdeeee"]
hs = [0.10, 0.13, 0.14, 0.16, 0.16, 0.10]
y = 0.998
ys = []
for h in hs:
    y -= h
    ys.append(y)
    y -= 0.036
for yy, t, fc, h in zip(ys, labels, fcs, hs):
    box(ax, 0.03, yy, 0.94, h, t, fc=fc, fs=7)
for i in range(5):
    arrow(ax, (0.5, ys[i] - 0.003), (0.5, ys[i] - 0.033))
fig.tight_layout(pad=0.2)
fig.savefig(OUT + "fig2_pipeline.png", bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------- Fig 3: trace
tr = R["trace"]
n = len(tr["ev"]); x = np.arange(n)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 3.4), sharex=True,
                             gridspec_kw={"hspace": 0.12})
ph = tr["phase"]
for i in range(n):
    if ph[i] == "stealth":
        a1.axvspan(i - .5, i + .5, color="#ffd9a0", lw=0)
        a2.axvspan(i - .5, i + .5, color="#ffd9a0", lw=0)
    elif ph[i] == "aggressive":
        a1.axvspan(i - .5, i + .5, color="#ffb3b3", lw=0)
        a2.axvspan(i - .5, i + .5, color="#ffb3b3", lw=0)

a1.plot(x, tr["temp"], color=INK, lw=1.2, label="reported temperature")
a1.axhline(32, color=MUT, ls="--", lw=0.8)
a1.text(2, 34.5, "stealth in-range ceiling (32 $^{\\circ}$C)",
        fontsize=6.0, color=MUT)
a1.set_ylabel("temperature ($^{\\circ}$C)", fontsize=7)
a1.set_ylim(top=112)
a1.legend(loc="upper right", fontsize=6.0, frameon=False)

a2.plot(x, tr["ev"], color=ACC, lw=1.4, label="SENTINEL evidence")
a2.axhline(50, color=WARN, ls="--", lw=1.0, label="alarm level = 50")
old = np.array(tr["old"]) * 100
a2.step(x, old, color=WARN, lw=0.9, alpha=0.65, where="mid",
        label="IsolationForest per-message flag")
a2.set_ylabel("evidence (0-100)", fontsize=7); a2.set_xlabel("message index", fontsize=7)
a2.set_ylim(-3, 150)
a2.legend(loc="upper center", fontsize=5.8, frameon=False, ncol=1,
          handlelength=1.6, borderpad=0.1, labelspacing=0.25)
for a in (a1, a2):
    a.grid(alpha=0.22, lw=0.5); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.savefig(OUT + "fig3_trace.png", bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------- Fig 4: fuzz sweep bars
fig, ax = plt.subplots(figsize=(3.35, 2.35))
fz = ["1", "2", "3"]
s_m = [R["sweep"][f]["stealth_s"][0] for f in fz]
s_e = [R["sweep"][f]["stealth_s"][1] for f in fz]
i_m = [R["sweep"][f]["stealth_i"][0] for f in fz]
i_e = [R["sweep"][f]["stealth_i"][1] for f in fz]
w = 0.36; p = np.arange(3)
ax.bar(p - w / 2, s_m, w, yerr=s_e, capsize=2.5, color=ACC, label="SENTINEL", ec="none")
ax.bar(p + w / 2, i_m, w, yerr=i_e, capsize=2.5, color="#d9a441", label="IsolationForest", ec="none")
for xx, v in zip(p - w / 2, s_m): ax.text(xx, v + 3, f"{v:.1f}", ha="center", fontsize=6.2)
for xx, v in zip(p + w / 2, i_m): ax.text(xx, v + 3, f"{v:.1f}", ha="center", fontsize=6.2)
ax.set_xticks(p); ax.set_xticklabels([f"fuzz = {f}" for f in fz])
ax.set_ylabel("stealth-phase detection (%)"); ax.set_ylim(0, 100)
ax.legend(fontsize=6.5, frameon=False, loc="upper left")
ax.grid(axis="y", alpha=0.22, lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT + "fig4_fuzzsweep.png", bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------- Fig 5: ablation trade-off
fig, ax = plt.subplots(figsize=(3.35, 2.35))
ab = R["ablation"]
cats = ["stealth\ndetection", "benign\nfalse alarms"]
cus = [ab["cusum_stealth"], ab["cusum_benign_fp"]]
sin = [ab["single_stealth"], ab["single_benign_fp"]]
p = np.arange(2); w = 0.36
ax.bar(p - w / 2, cus, w, color=ACC, label="with CUSUM evidence", ec="none")
ax.bar(p + w / 2, sin, w, color="#8e6bbf", label="single-window threshold", ec="none")
for xx, v in zip(p - w / 2, cus): ax.text(xx, v + 2, f"{v:.2f}", ha="center", fontsize=6.2)
for xx, v in zip(p + w / 2, sin): ax.text(xx, v + 2, f"{v:.2f}", ha="center", fontsize=6.2)
ax.set_xticks(p); ax.set_xticklabels(cats)
ax.set_ylabel("rate (%)"); ax.set_ylim(0, 100)
ax.legend(fontsize=6.5, frameon=False, loc="upper right")
ax.grid(axis="y", alpha=0.22, lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT + "fig5_ablation.png", bbox_inches="tight")
plt.close(fig)
print("figures written")
