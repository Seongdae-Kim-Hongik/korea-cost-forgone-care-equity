#!/usr/bin/env python3
"""Generate 4 publication-grade 300 DPI PNG + Vector PDF Figures."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RES = json.load(open(os.path.join(BASE, "results.json")))
FIG_DIR = os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.0, "axes.titlesize": 10.3,
    "axes.titleweight": "bold", "axes.labelsize": 9.0, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
    "legend.fontsize": 7.9, "savefig.dpi": 300
})

C_NAVY = "#1B365D"; C_TEAL = "#0F766E"; C_RED = "#B91C1C"; C_AMBER = "#D97706"
C_SLATE = "#64748B"; C_GREEN = "#15803D"; C_PURP = "#6D28D9"

def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png/.pdf")

# FIGURE 1: 6-Year Trajectories Across COVID-19 & 2024 Workforce Disruption
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    ann = RES["arm1_annual"]
    yrs = [int(y) for y in sorted(ann.keys())]
    fg = [ann[str(y)]["fg_any_pct"] for y in yrs]
    fg_m = [ann[str(y)]["fg_multi_pct"] for y in yrs]
    eci = [abs(ann[str(y)]["eci_fg_any"]) for y in yrs]

    ax1.axvspan(2020.6, 2021.4, color="#FEE2E2", alpha=0.55, label="2021 (COVID-19 pandemic)")
    ax1.axvspan(2023.6, 2024.4, color="#FEF3C7", alpha=0.65, label="2024 physician walkout")
    l1, = ax1.plot(yrs, fg, marker="o", lw=2.3, color=C_NAVY, label="Any Cost-Forgone Care (%, Left)")
    l2, = ax1.plot(yrs, fg_m, marker="s", lw=1.9, ls="--", color=C_AMBER, label="Multiple (≥2) Forgone (%, Left)")
    ax1.set_ylim(0, 11.2); ax1.set_xticks(yrs)
    ax1.set_ylabel("Weighted Prevalence (%)", color=C_NAVY)
    ax1.set_xlabel("Survey Year (N = 86,658 respondents)")
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.annotate("8.2%", (2021, fg[1]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color=C_NAVY)
    ax1.annotate("4.5%", (2024, fg[4]), xytext=(-12, 8), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color=C_NAVY)
    ax1.annotate("3.7%", (2025, fg[5]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color=C_NAVY)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    l3, = ax1r.plot(yrs, eci, marker="D", lw=2.1, ls="-.", color=C_RED, label="|Erreygers CI| (Right)")
    ax1r.set_ylim(0, 0.11)
    ax1r.set_ylabel("Pro-Poor Concentration |ECI|", color=C_RED)
    ax1r.tick_params(axis="y", colors=C_RED)
    ax1r.annotate("Largest\n|ECI|=0.078", (2024, eci[4]), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color=C_RED)
    ax1.legend([l1, l2, l3], [l.get_label() for l in [l1, l2, l3]],
               loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5)
    ax1.set_title("A. Cost-Forgone Care and Income Concentration (2020–2025)", loc="left", pad=10)

    # Panel B: Sub-domains of Cost-Forgone Care & Care Quality/Trust
    dom = RES["arm2_eci_domains"]
    keys = ["fg_test", "fg_treat", "fg_visit", "fg_rx", "fg_med", "burden_cost"]
    lbls = ["Diagnostic\nTest", "Medical\nTreatment", "Doctor\nVisit", "Prescription\nIssuance", "Medication\nPurchase", "Burdensome\nCost (23–25)"]
    prevs = [dom[k]["prev_pct"] for k in keys]
    ecis = [dom[k]["eci"] for k in keys]
    y2 = np.arange(len(keys))
    bars = ax2.barh(y2, prevs, height=0.58, color=[C_AMBER if k == "burden_cost" else C_NAVY for k in keys], alpha=0.86)
    for i, (pv, ev) in enumerate(zip(prevs, ecis)):
        ax2.text(pv + 0.25, i, f"{pv:.2f}%  (ECI = {ev:+.3f})", va="center", fontsize=7.8, fontweight="bold", color="#1E293B")
    ax2.set_yticks(y2); ax2.set_yticklabels(lbls, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 12.8)
    ax2.set_xlabel("Pooled Prevalence (%) & Pro-Poor Erreygers CI (all p < .001)")
    ax2.grid(axis="x", ls=":", alpha=0.4)
    ax2.set_title("B. Cost-Barrier Sub-Domains & Pro-Poor Concentration", loc="left", pad=10)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "Figure1_6yr_ForgoneCare_and_ECI_Domains")

# FIGURE 2: Wagstaff Need vs Non-Need Horizontal Inequity Decomposition
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1.0, 1.12]})
    bq = RES["arm3_by_quintile"]
    qs = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    x = np.arange(len(qs))
    fg_q = [bq[q]["fg_any_pct"] for q in qs]
    mm_q = [bq[q]["multimorbid_pct"] for q in qs]
    srh_q = [bq[q]["poor_srh_pct"] for q in qs]

    w = 0.26
    ax1.bar(x - w, fg_q, width=w, color=C_RED, alpha=0.90, label="Cost-Forgone Care (%)")
    ax1.bar(x, srh_q, width=w, color=C_NAVY, alpha=0.85, label="Poor Self-Rated Health (%)")
    ax1.bar(x + w, mm_q, width=w, color=C_TEAL, alpha=0.85, label="Multimorbidity 2+ (%)")
    for i, (f, s, m) in enumerate(zip(fg_q, srh_q, mm_q)):
        ax1.text(i - w, f + 0.5, f"{f:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_RED)
        ax1.text(i, s + 0.5, f"{s:.1f}", ha="center", va="bottom", fontsize=7.3, color=C_NAVY)
        ax1.text(i + w, m + 0.5, f"{m:.1f}", ha="center", va="bottom", fontsize=7.3, color=C_TEAL)
    ax1.set_xticks(x); ax1.set_xticklabels(["Q1\n(Poorest)", "Q2", "Q3", "Q4", "Q5\n(Richest)"])
    ax1.set_ylim(0, 29)
    ax1.set_ylabel("Weighted Prevalence (%)")
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax1.set_title("A. Income Gradient: Cost-Forgone Care vs. Clinical Need", loc="left", pad=10)

    # Panel B: Exact Wagstaff Decomposition (2022-2025, Total ECI = -0.0444)
    wag = RES["arm2_wagstaff_fg_4yr"]
    pretty = {
        "inc5": "Household Income Quintile [Non-Need]",
        "any_chronic": "Chronic Disease Presence [Need]",
        "poor_srh": "Poor Self-Rated Health [Need]",
        "no_priv_ins": "No Private Supp. Insurance [Non-Need]",
        "low_edu": "Low Education (≤Middle) [Non-Need]",
        "age_grp": "Older Age Group [Need]",
        "unemployed_inact": "Unemployed / Inactive [Non-Need]",
        "medaid": "Medical Aid Status [Non-Need]",
    }
    cmap = {c["var"]: c for c in wag["components"]}
    order = ["inc5", "any_chronic", "poor_srh", "no_priv_ins", "low_edu", "age_grp", "unemployed_inact", "medaid"]
    shares = [cmap[k]["share_pct"] for k in order]
    cols = [C_NAVY if cmap[k]["group"] == "Need" else C_RED for k in order]
    y2 = np.arange(len(order))
    ax2.barh(y2, shares, height=0.58, color=cols, alpha=0.88)
    for i, s in enumerate(shares):
        ax2.text(s + 0.7, i, f"+{s:.1f}%", va="center", fontsize=7.9, fontweight="bold", color=cols[i])
    ax2.set_yticks(y2); ax2.set_yticklabels([pretty[k] for k in order], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 48)
    ax2.set_xlabel("Share of Pro-Poor Concentration Index ECI = −0.0444 (%)")
    ax2.grid(axis="x", ls=":", alpha=0.4)
    ax2.text(46.8, 7.25, f"Total ECI = {wag['total_eci']:+.4f}\nClinical Need = {wag['need_share_pct']:.1f}% (Navy)\nHorizontal Inequity HI = {wag['hi_share_pct']:.1f}% (Red)",
             ha="right", va="bottom", fontsize=7.6, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"))
    ax2.set_title("B. Wagstaff Decomposition of ECI (2022–2025)", loc="left", pad=10)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "Figure2_Income_Gradient_and_Wagstaff_HorizontalInequity")

# FIGURE 3: Dual Coverage & Medical Aid Paradox x Multimorbidity (2022-2025)
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    ic = RES["arm3_by_ins_chronic_2225"]
    stages = ["No Chronic", "1 Chronic", "2+ Multimorbid"]
    x = np.arange(len(stages)); w = 0.25
    g1 = [ic[f"NHI + Private Insurance | {s}"]["fg_any_pct"] for s in stages]
    g2 = [ic[f"NHI Only (No Private) | {s}"]["fg_any_pct"] for s in stages]
    g3 = [ic[f"Medical Aid | {s}"]["fg_any_pct"] for s in stages]

    ax1.bar(x - w, g1, width=w, color=C_GREEN, alpha=0.88, label="NHI + Private Supp. Insurance")
    ax1.bar(x, g2, width=w, color=C_AMBER, alpha=0.90, label="NHI Only (No Private Ins.)")
    ax1.bar(x + w, g3, width=w, color=C_RED, alpha=0.90, label="Medical Aid (Safety Net)")
    for i, (v1, v2, v3) in enumerate(zip(g1, g2, g3)):
        ax1.text(i - w, v1 + 0.45, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_GREEN)
        ax1.text(i, v2 + 0.45, f"{v2:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_AMBER)
        ax1.text(i + w, v3 + 0.45, f"{v3:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_RED)
    ax1.set_xticks(x); ax1.set_xticklabels(["No Chronic\nCondition", "1 Chronic\nCondition", "2+ Multimorbid\nConditions"])
    ax1.set_ylim(0, 29.5)
    ax1.set_ylabel("Cost-Driven Forgone Care Prevalence (%)")
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)
    ax1.set_title("A. Forgone Care by Insurance Tier and Multimorbidity", loc="left", pad=10)

    # Panel B: Oaxaca-Blinder Decompositions (Q1 vs Q5 & NHI-Only vs NHI+Private)
    oq = RES["arm3_oaxaca_q1_vs_q5"]; op = RES["arm3_oaxaca_nopriv"]
    cats = ["Poorest Q1 vs.\nRichest Q5\n(Total +6.38 pp)", "NHI Only vs.\nNHI + Private\n(Total +3.62 pp)"]
    end_pp = [oq["endow_pp"], op["endow_pp"]]
    str_pp = [oq["struct_pp"], op["struct_pp"]]
    x2 = np.arange(len(cats))
    ax2.bar(x2, end_pp, width=0.42, color=C_NAVY, alpha=0.88, label="Endowment / Compositional Share")
    ax2.bar(x2, str_pp, width=0.42, bottom=end_pp, color=C_RED, alpha=0.88, label="Unexplained Component")
    for i, (e, s, ep, sp) in enumerate(zip(end_pp, str_pp, [oq["endow_pct"], op["endow_pct"]], [oq["struct_pct"], op["struct_pct"]])):
        ax2.text(i, e / 2, f"+{e:.2f} pp\n({ep:.1f}%)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        ax2.text(i, e + s / 2, f"+{s:.2f} pp\n({sp:.1f}%)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
    ax2.set_xticks(x2); ax2.set_xticklabels(cats, fontsize=8.4)
    ax2.set_ylim(0, 8.2)
    ax2.set_ylabel("Forgone Care Gap (Percentage Points)")
    ax2.grid(axis="y", ls=":", alpha=0.4)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)
    ax2.set_title("B. Symmetric Oaxaca–Blinder Gap Decompositions (2022–2025)", loc="left", pad=10)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "Figure3_Insurance_Multimorbidity_Paradox_and_Oaxaca")

# FIGURE 4: 5-Fold Cross-Fitted DML Causal Estimates & Sensitivity Bounds
def make_fig4():
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    dml = RES["arm4_dml_2225"]
    order_lbls = [
        ("Poor Self-Rated Health → Cost-Forgone Care", "Poor SRH vs Good/Fair -> Cost-Forgone Care", C_RED),
        ("Medical Aid vs. Low-Inc NHI → Cost-Forgone Care", "Medical Aid vs Low-Inc NHI (Q1-Q2) -> Cost-Forgone", C_RED),
        ("Poorest Income Q1 vs. Q2–Q5 → Cost-Forgone Care", "Poorest Q1 vs Q2-Q5 -> Any Cost-Forgone Care", C_AMBER),
        ("No Private Supp. Ins. (NHI) → Cost-Forgone Care", "No Private Ins. vs Insured (NHI) -> Cost-Forgone", C_AMBER),
        ("Multimorbidity (2+) vs. <2 → Cost-Forgone Care", "Multimorbidity (2+) vs <2 -> Cost-Forgone Care", C_SLATE),
        ("Rural vs. Urban → Suboptimal Doctor Comm.", "Rural vs Urban -> Suboptimal Doctor Comm.", C_GREEN),
    ]
    dmap = {r["label"]: r for r in dml}
    y = np.arange(len(order_lbls))
    ax.axvline(0, color="#1E293B", lw=1.0, ls="--")
    for i, (disp, k, col) in enumerate(order_lbls):
        r = dmap[k]
        a, lo, hi = r["dml_pp"], r["ci_lo_pp"], r["ci_hi_pp"]
        ax.errorbar(a, i, xerr=[[a - lo], [hi - a]], fmt="o", color=col, ecolor=col,
                    elinewidth=2.3, capsize=3.8, markersize=7.2, zorder=4)
        txt = f"{a:+.2f} pp [{lo:+.2f}, {hi:+.2f}] | Oster δ*{'≥5' if r['oster_delta']>=5 else '='+format(r['oster_delta'],'.2f')}, RV {r['cinelli_rv_pct']:.1f}%, E={r['e_value']:.2f}"
        if a >= 0:
            ax.text(hi + 0.30, i, txt, va="center", ha="left", fontsize=7.8, fontweight="bold", color=col)
        else:
            ax.text(0.35, i, txt, va="center", ha="left", fontsize=7.8, fontweight="bold", color=col)

    ax.set_yticks(y); ax.set_yticklabels([o[0] for o in order_lbls], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(-5.5, 16.8)
    ax.set_xlabel("5-Fold Cross-Fitted DML Adjusted Difference (Percentage Points, 95% CI)")
    ax.grid(axis="x", ls=":", alpha=0.4)
    ax.axhline(4.5, color="#94A3B8", ls=":", lw=1.0)
    ax.set_title("Cross-Fitted DML Adjusted Differences and Sensitivity Statistics (2022–2025; N = 60,979)", loc="left", pad=10)
    plt.tight_layout()
    save_fig(fig, "Figure4_DML_Causal_ForgoneCare_and_Bounds")

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
