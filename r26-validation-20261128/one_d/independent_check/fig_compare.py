# -*- coding: utf-8 -*-
"""
Figure: published R26 curve of q_x/|q_y(wall)| (Gu & Emerson 2009, fig. 3) against the nonlinear
solutions of version A (equations as printed) and version B (opposite sign of 2 RT d_k m_ijk in (20)).
Vector PDF, drawn at 5.3 in width, at most three panels per row.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figdata as F
import nl_compare as C

here = os.path.dirname(os.path.abspath(__file__))
f3, _ = F.fig3()
KNS = [0.1, 0.25, 0.5, 0.75, 1.0]
plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "legend.fontsize": 6.5,
                     "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42})
fig = plt.figure(figsize=(5.3, 3.9))
gs = fig.add_gridspec(2, 6, hspace=0.42, wspace=1.6, left=0.09, right=0.985, top=0.985, bottom=0.11)
axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
        fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4])]
axleg = fig.add_subplot(gs[1, 4:6])
axleg.axis("off")
eta = np.linspace(-0.5, 0.5, 401)
for ax, Kn in zip(axes, KNS):
    cx = f3[Kn][("qx", "R26")]; cy = f3[Kn][("qy", "R26")]
    qyw = 0.5 * (abs(cy["val"][0]) + abs(cy["val"][-1]))
    ax.plot(cx["eta"], cx["val"] / qyw, color=(0.0, 0.0, 0.0), lw=1.3, label="published R26")
    for model, col, ls, lab in (("R26_B", (0.84, 0.15, 0.16), (0, (4, 2)), "B (sign reversed)"),
                                ("R26_A", (0.12, 0.47, 0.71), (0, (4, 1.5, 1, 1.5)), "A (as printed)")):
        s = C.load(model, Kn)
        if s is None:
            continue
        qx = C.profile(s, "qx", eta); qy = C.profile(s, "qy", eta)
        ax.plot(eta, qx / abs(qy[0]), color=col, ls=ls, lw=1.0, label=lab)
    ax.set_xlim(-0.5, 0.5)
    ax.set_xticks([-0.5, -0.25, 0, 0.25, 0.5])
    ax.set_xticklabels([r"$-0.5$", "", r"$0$", "", r"$0.5$"])
    ax.set_xlabel(r"$y/H$   ($Kn=%g$)" % Kn, labelpad=1.5)
    ax.tick_params(length=2.5, pad=2)
axes[0].set_ylabel(r"$q_x/|q_y(\mathrm{wall})|$")
axes[3].set_ylabel(r"$q_x/|q_y(\mathrm{wall})|$")
handles, labels = axes[0].get_legend_handles_labels()
axleg.legend(handles, labels, loc="center left", frameon=False, handlelength=2.4, borderaxespad=0.0, labelspacing=0.9, handletextpad=0.5)
fig.savefig(os.path.join(here, "fig_qx_ratio_published_vs_A_B.pdf"))
fig.savefig(os.path.join(here, "fig_qx_ratio_published_vs_A_B.png"), dpi=300)
print("written fig_qx_ratio_published_vs_A_B.pdf / .png")
