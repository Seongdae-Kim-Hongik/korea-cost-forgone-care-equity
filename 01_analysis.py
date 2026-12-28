#!/usr/bin/env python3
"""
Financial Barriers and Horizontal Inequity Inside Universal Health Coverage:
Six-Year Erreygers Concentration, Wagstaff Decomposition, Oaxaca-Blinder, and 5-Fold DML
Across 86,658 South Korean respondents aged 15+ (Korea Healthcare Experience Survey, 2020-2025).
"""
import os, json, warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

DATA_PATH = os.environ.get("KHES_DATA", "khes_merged.parquet")  # MDIS microdata, not redistributed
BASE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(BASE, "results.json")

def wmean(x, w):
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float(np.sum(x[m] * w[m]) / np.sum(w[m])) if np.any(m) else np.nan

def erreygers_ci(y, rank_var, w):
    """Exact Erreygers (2009) corrected concentration index with mid-rank handling for tied quintiles."""
    m = np.isfinite(y) & np.isfinite(rank_var) & np.isfinite(w) & (w > 0)
    y, r, w = y[m].astype(float), rank_var[m].astype(float), w[m].astype(float)
    W = np.sum(w)
    # Exact tie-averaged fractional rank for discrete income quintiles (O'Donnell et al. 2008)
    uniq = np.sort(np.unique(r))
    R = np.zeros_like(r)
    cum = 0.0
    for u in uniq:
        mask = (r == u)
        wu = np.sum(w[mask])
        R[mask] = (cum + 0.5 * wu) / W
        cum += wu
    wn = w / W
    mu = np.sum(wn * y)
    eci = 8.0 * np.sum(wn * (y - mu) * (R - 0.5))
    z = 8.0 * (y - mu) * (R - 0.5) - eci
    se = float(np.sqrt(max(np.sum((wn ** 2) * (z ** 2)), 1e-12)))
    return {"eci": round(float(eci), 4), "se": round(se, 4), "prev_pct": round(float(mu * 100.0), 2), "n": int(len(y))}

def wagstaff_hi_decomp(df_in, y_col, rank_col, need_cols, nonneed_cols):
    """Exact Wagstaff linearized decomposition of ECI into Need vs. Non-Need (Horizontal Inequity HI)."""
    x_cols = need_cols + nonneed_cols
    use_cols = list(dict.fromkeys([y_col, rank_col, "w"] + x_cols))
    d = df_in[use_cols].dropna().copy()
    w = d["w"].values.astype(float)
    y = d[y_col].values.astype(float)
    r = d[rank_col].values.astype(float)
    W = np.sum(w)
    wn = w / W
    # Exact tie-averaged rank
    R = np.zeros_like(r)
    cum = 0.0
    for u in np.sort(np.unique(r)):
        m = (r == u); wu = np.sum(w[m]); R[m] = (cum + 0.5 * wu) / W; cum += wu

    eci_y = 8.0 * float(np.sum(wn * (y - np.sum(wn * y)) * (R - 0.5)))
    ols = sm.WLS(y, sm.add_constant(d[x_cols].astype(float)), weights=w).fit()

    need_sum, nonneed_sum = 0.0, 0.0
    comps = []
    for c in x_cols:
        xk = d[c].values.astype(float)
        muk = float(np.sum(wn * xk))
        gen_ci = 8.0 * float(np.sum(wn * (xk - muk) * (R - 0.5)))
        bk = float(ols.params[c])
        contrib = bk * gen_ci
        grp = "Need" if c in need_cols else "Non-Need"
        if grp == "Need": need_sum += contrib
        else: nonneed_sum += contrib
        comps.append({
            "var": c, "group": grp, "beta": round(bk, 4), "mean": round(muk, 4),
            "gen_ci": round(gen_ci, 4), "contrib": round(contrib, 4),
            "share_pct": round(contrib / eci_y * 100.0, 2) if abs(eci_y) > 1e-6 else 0.0
        })
    resid = eci_y - (need_sum + nonneed_sum)
    hi = eci_y - need_sum
    return {
        "total_eci": round(eci_y, 4), "need_contrib": round(need_sum, 4),
        "nonneed_contrib": round(nonneed_sum, 4), "residual": round(resid, 4),
        "horizontal_inequity_HI": round(hi, 4),
        "need_share_pct": round(need_sum / eci_y * 100.0, 1) if abs(eci_y) > 1e-6 else 0.0,
        "nonneed_share_pct": round(nonneed_sum / eci_y * 100.0, 1) if abs(eci_y) > 1e-6 else 0.0,
        "hi_share_pct": round(hi / eci_y * 100.0, 1) if abs(eci_y) > 1e-6 else 0.0,
        "r2": round(float(ols.rsquared), 4), "n": int(len(d)), "components": comps
    }

def oaxaca_twofold(d0, d1, y_col, x_cols):
    a0 = d0[[y_col, "w"] + x_cols].dropna()
    a1 = d1[[y_col, "w"] + x_cols].dropna()
    X0, y0, w0 = sm.add_constant(a0[x_cols].astype(float)), a0[y_col].values.astype(float), a0["w"].values
    X1, y1, w1 = sm.add_constant(a1[x_cols].astype(float)), a1[y_col].values.astype(float), a1["w"].values
    b0 = sm.WLS(y0, X0, weights=w0).fit().params.values
    b1 = sm.WLS(y1, X1, weights=w1).fit().params.values
    mu0 = np.average(X0.values, axis=0, weights=w0)
    mu1 = np.average(X1.values, axis=0, weights=w1)
    ybar0, ybar1 = float(np.average(y0, weights=w0)), float(np.average(y1, weights=w1))
    gap = ybar1 - ybar0
    endow = float(np.dot(mu1 - mu0, 0.5 * (b0 + b1)))
    struct = float(np.dot(0.5 * (mu0 + mu1), b1 - b0))
    return {
        "n0": int(len(a0)), "n1": int(len(a1)), "mean0_pct": round(ybar0 * 100, 2), "mean1_pct": round(ybar1 * 100, 2),
        "gap_pp": round(gap * 100, 2), "endow_pp": round(endow * 100, 2), "struct_pp": round(struct * 100, 2),
        "endow_pct": round(endow / gap * 100, 1) if abs(gap) > 1e-6 else 0.0,
        "struct_pct": round(struct / gap * 100, 1) if abs(gap) > 1e-6 else 0.0
    }

def run_dml(df_in, treat_col, y_col, cov_cols, binary_y=True, label=""):
    d = df_in[[treat_col, y_col, "w"] + cov_cols].dropna().copy()
    Y, T, W = d[y_col].values.astype(float), d[treat_col].values.astype(float), d["w"].values.astype(float)
    X = d[cov_cols].values.astype(float)

    m_u = sm.WLS(Y, sm.add_constant(T), weights=W).fit()
    b_u, r2_u = float(m_u.params[1]), float(m_u.rsquared)
    Xc = sm.add_constant(np.column_stack([T, X]))
    m_c = sm.WLS(Y, Xc, weights=W).fit()
    b_c, se_c, r2_c = float(m_c.params[1]), float(m_c.bse[1]), float(m_c.rsquared)
    t_st = abs(b_c / se_c) if se_c > 0 else 0.0
    dof = len(Y) - Xc.shape[1]
    r2_yd = (t_st ** 2) / (t_st ** 2 + dof)
    f_q = np.sqrt(r2_yd / max(1.0 - r2_yd, 1e-12))
    rv = 0.5 * (np.sqrt(f_q ** 4 + 4 * f_q ** 2) - f_q ** 2)
    r_max = min(1.0, 1.3 * r2_c)
    oster = 5.0 if (abs(b_u - b_c) < 1e-7 or r_max <= r2_c) else float(np.clip((b_c * (r2_c - r2_u)) / ((b_u - b_c) * (r_max - r2_c)), -5.0, 5.0))

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    yr, tr_r = np.zeros(len(Y)), np.zeros(len(T))
    for tr, te in kf.split(X):
        my = HistGradientBoostingRegressor(max_iter=80, max_depth=5, learning_rate=0.08, random_state=42)
        mt = HistGradientBoostingRegressor(max_iter=80, max_depth=5, learning_rate=0.08, random_state=42)
        my.fit(X[tr], Y[tr], sample_weight=W[tr])
        mt.fit(X[tr], T[tr], sample_weight=W[tr])
        yr[te] = Y[te] - my.predict(X[te])
        tr_r[te] = T[te] - mt.predict(X[te])

    num = np.sum(W * tr_r * yr); den = np.sum(W * tr_r * tr_r)
    ate = float(num / den)
    psi = W * tr_r * (yr - ate * tr_r)
    se = float(np.sqrt(np.sum(psi ** 2)) / abs(den))
    lo, hi = ate - 1.96 * se, ate + 1.96 * se

    bp = max(0.01, min(0.95, float(np.average(Y[T == 0], weights=W[T == 0]))))
    pt = max(0.005, min(0.995, bp + ate))
    rr = pt / bp; rr_inv = rr if rr >= 1 else 1.0 / rr
    pci = max(0.005, min(0.995, bp + (lo if ate > 0 else hi)))
    rrc = pci / bp; rrc_inv = rrc if rrc >= 1 else 1.0 / rrc
    if (ate > 0 and lo <= 0) or (ate < 0 and hi >= 0): rrc_inv = 1.0
    ev = rr_inv + np.sqrt(max(0.0, rr_inv * (rr_inv - 1.0)))
    evc = rrc_inv + np.sqrt(max(0.0, rrc_inv * (rrc_inv - 1.0))) if rrc_inv > 1.0 else 1.0

    return {
        "label": label, "n": int(len(Y)), "ols_pp": round(b_c * 100, 2),
        "dml_pp": round(ate * 100, 2), "se_pp": round(se * 100, 2),
        "ci_lo_pp": round(lo * 100, 2), "ci_hi_pp": round(hi * 100, 2),
        "oster_delta": round(oster, 2), "cinelli_rv_pct": round(rv * 100, 1),
        "e_value": round(float(ev), 2), "e_value_ci": round(float(evc), 2)
    }

def main():
    df_raw = pq.read_table(DATA_PATH).to_pandas()
    df = df_raw[df_raw["연도"] >= 2020].copy()
    df["year"] = df["연도"].astype(int)
    df["w"] = df["가구원가중치"].fillna(df["가구원가중치_모수"]).astype(float)
    df = df[df["w"].notna() & (df["w"] > 0)].copy()

    # Harmonize core covariates
    df["inc5"] = df["소득5분위"].fillna(df["가구소득_(5분위)"]).astype(float)
    df["q1_poor"] = (df["inc5"] == 1).astype(int)
    df["q2_low"] = (df["inc5"] == 2).astype(int)
    df["q5_rich"] = (df["inc5"] == 5).astype(int)
    df["female"] = (df["성별"] == 2).astype(int)
    df["age_grp"] = df["연령"].astype(float)  # 1:15-19, 2:20s, 3:30s, 4:40s, 5:50s, 6:60+
    df["elderly60"] = (df["연령"] == 6).astype(int)
    df["low_edu"] = (df["교육수준"] == 1).astype(int)
    df["college"] = (df["교육수준"] == 3).astype(int)
    df["rural"] = df["동부읍면부"].astype(str).isin(["2", "읍면"]).astype(int)
    df["medaid"] = (df["의료보장유형"] == 2).astype(int)
    df["unemployed_inact"] = df["활동상태"].isin([3, 4, 5]).astype(int)
    df["priv_ins"] = np.where(df["민간의료보험_가입"].notna(), (df["민간의료보험_가입"] == 1).astype(float), np.nan)
    df["no_priv_ins"] = np.where(df["민간의료보험_가입"].notna(), (df["민간의료보험_가입"] == 2).astype(float), np.nan)

    # Need variables: Poor SRH & Chronic Disease Count (12 conditions)
    df["poor_srh"] = (df["주관적_건강"] >= 4).astype(int)
    ch_cols = [f"만성질환{i}(" for i in range(1, 13)]
    exact_ch = [c for c in df.columns if any(c.startswith(p) for p in ch_cols)]
    ch_cnt = np.zeros(len(df), dtype=int)
    for c in exact_ch:
        ch_cnt += df[c].notna().astype(int).values
    df["chronic_cnt"] = ch_cnt
    df["any_chronic"] = (df["chronic_cnt"] >= 1).astype(int)
    df["multimorbid"] = (df["chronic_cnt"] >= 2).astype(int)

    # 5 Cost-Driven Forgone Care Outcomes (1 = experienced)
    df["fg_visit"] = (df["비용_부담_방문(진료)_포기"] == 1).astype(int)
    df["fg_treat"] = (df["비용_부담_치료_포기"] == 1).astype(int)
    df["fg_test"] = (df["비용_부담_검사_포기"] == 1).astype(int)
    df["fg_rx"] = (df["비용_부담_의약품_처방_포기"] == 1).astype(int)
    df["fg_med"] = (df["비용_부담_의약품_구매_포기"] == 1).astype(int)
    fg_sum = df["fg_visit"] + df["fg_treat"] + df["fg_test"] + df["fg_rx"] + df["fg_med"]
    df["fg_any"] = (fg_sum >= 1).astype(int)
    df["fg_multi"] = (fg_sum >= 2).astype(int)
    df["burden_cost"] = np.where(df["비용_부담_부담되는_의료비용_감수_경험"].notna(),
                                 (df["비용_부담_부담되는_의료비용_감수_경험"] == 1).astype(float), np.nan)

    # System Trust / Dissatisfaction & Outpatient Patient-Centered Care
    df["sys_distrust"] = (df["보건의료제도_신뢰"].isin([3, 4, 5])).astype(int)
    df["sys_dissat"] = (df["보건의료제도_만족"].isin([3, 4, 5])).astype(int)
    df["has_outp"] = df["외래_전반적_만족도"].notna().astype(int)
    pcc_cols = ["외래_의사_예의", "외래_의사_알기_쉬운_설명", "외래_의사_충분한_질문_기회",
                "외래_의사_환자_의견_반영", "외래_의사_불안_공감", "외래_의사_충분한_대화"]
    pcc_sub = np.zeros(len(df), dtype=float)
    for c in pcc_cols:
        pcc_sub += df[c].isin([3, 4, 5]).astype(float).values
    df["subopt_pcc"] = np.where(df["has_outp"] == 1, (pcc_sub >= 2).astype(float), np.nan)
    df["outp_dissat"] = np.where(df["has_outp"] == 1, df["외래_전반적_만족도"].isin([3, 4, 5]).astype(float), np.nan)

    print(f"Loaded Korea Healthcare Experience Survey 2020-2025: N = {len(df):,}")

    # ARM 1: Annual Trajectories (2020-2025)
    annual = {}
    for y, g in df.groupby("year"):
        w = g["w"].values
        eci_fg = erreygers_ci(g["fg_any"].values, g["inc5"].values, w)
        eci_pcc = erreygers_ci(g["subopt_pcc"].values, g["inc5"].values, w)
        eci_tr = erreygers_ci(g["sys_distrust"].values, g["inc5"].values, w)
        annual[str(y)] = {
            "n": int(len(g)),
            "fg_any_pct": round(wmean(g["fg_any"].values, w) * 100, 2),
            "fg_multi_pct": round(wmean(g["fg_multi"].values, w) * 100, 2),
            "fg_visit_pct": round(wmean(g["fg_visit"].values, w) * 100, 2),
            "fg_treat_pct": round(wmean(g["fg_treat"].values, w) * 100, 2),
            "fg_test_pct": round(wmean(g["fg_test"].values, w) * 100, 2),
            "fg_rx_pct": round(wmean(g["fg_rx"].values, w) * 100, 2),
            "fg_med_pct": round(wmean(g["fg_med"].values, w) * 100, 2),
            "subopt_pcc_pct": round(wmean(g["subopt_pcc"].values, w) * 100, 2),
            "sys_distrust_pct": round(wmean(g["sys_distrust"].values, w) * 100, 2),
            "sys_dissat_pct": round(wmean(g["sys_dissat"].values, w) * 100, 2),
            "burden_cost_pct": round(wmean(g["burden_cost"].values, w) * 100, 2) if g["burden_cost"].notna().any() else None,
            "eci_fg_any": eci_fg["eci"], "eci_fg_se": eci_fg["se"],
            "eci_pcc": eci_pcc["eci"], "eci_distrust": eci_tr["eci"]
        }

    # ARM 2: Pooled 2020-2025 & 2022-2025 ECI + Wagstaff Need vs Non-Need Horizontal Inequity Decomposition
    d2225 = df[df["year"] >= 2022].copy()
    d2325 = df[df["year"] >= 2023].copy()
    need_cols = ["age_grp", "female", "poor_srh", "any_chronic", "multimorbid"]
    nonneed_6yr = ["inc5", "college", "low_edu", "rural", "medaid", "unemployed_inact"]
    nonneed_4yr = ["inc5", "college", "low_edu", "rural", "medaid", "no_priv_ins", "unemployed_inact"]

    wag_fg_6yr = wagstaff_hi_decomp(df, "fg_any", "inc5", need_cols, nonneed_6yr)
    wag_fg_4yr = wagstaff_hi_decomp(d2225, "fg_any", "inc5", need_cols, nonneed_4yr)
    wag_pcc_4yr = wagstaff_hi_decomp(d2225[d2225["has_outp"] == 1], "subopt_pcc", "inc5", need_cols, nonneed_4yr)
    wag_burden_3yr = wagstaff_hi_decomp(d2325, "burden_cost", "inc5", need_cols, nonneed_4yr)

    # ECI across all 5 forgone sub-domains (2020-2025)
    eci_domains = {}
    for col, lbl in [("fg_any", "Any Cost-Forgone Care"), ("fg_multi", "Multiple (>=2) Forgone"),
                     ("fg_test", "Forgone Diagnostic Test"), ("fg_treat", "Forgone Treatment"),
                     ("fg_visit", "Forgone Doctor Visit"), ("fg_rx", "Forgone Prescription"),
                     ("fg_med", "Forgone Medication Purchase"), ("subopt_pcc", "Suboptimal Doctor Comm."),
                     ("sys_distrust", "Healthcare System Distrust")]:
        eci_domains[col] = {"label": lbl, **erreygers_ci(df[col].values, df["inc5"].values, df["w"].values)}
    eci_domains["burden_cost"] = {"label": "Burdensome Medical Cost (23-25)",
                                  **erreygers_ci(d2325["burden_cost"].values, d2325["inc5"].values, d2325["w"].values)}

    # ARM 3: Insurance Architecture x Multimorbidity Stratification (2022-2025) + Oaxaca-Blinder
    ins_grp = np.where(d2225["medaid"] == 1, "Medical Aid",
              np.where(d2225["priv_ins"] == 1, "NHI + Private Insurance", "NHI Only (No Private)"))
    d2225["ins_arch"] = ins_grp
    by_ins_chr = {}
    for ia in ["NHI + Private Insurance", "NHI Only (No Private)", "Medical Aid"]:
        for ch_lbl, mask_ch in [("No Chronic", d2225["chronic_cnt"] == 0),
                                ("1 Chronic", d2225["chronic_cnt"] == 1),
                                ("2+ Multimorbid", d2225["chronic_cnt"] >= 2),
                                ("All", pd.Series(True, index=d2225.index))]:
            sub = d2225[(d2225["ins_arch"] == ia) & mask_ch]
            w = sub["w"].values
            by_ins_chr[f"{ia} | {ch_lbl}"] = {
                "n": int(len(sub)),
                "fg_any_pct": round(wmean(sub["fg_any"].values, w) * 100, 2),
                "fg_multi_pct": round(wmean(sub["fg_multi"].values, w) * 100, 2),
                "subopt_pcc_pct": round(wmean(sub["subopt_pcc"].values, w) * 100, 2),
                "burden_pct": round(wmean(sub["burden_cost"].values, w) * 100, 2) if sub["burden_cost"].notna().any() else None
            }

    # Quintile profile (2020-2025)
    by_quintile = {}
    for q in [1, 2, 3, 4, 5]:
        sub = df[df["inc5"] == q]; w = sub["w"].values
        by_quintile[f"Q{q}"] = {
            "n": int(len(sub)), "fg_any_pct": round(wmean(sub["fg_any"].values, w) * 100, 2),
            "fg_multi_pct": round(wmean(sub["fg_multi"].values, w) * 100, 2),
            "poor_srh_pct": round(wmean(sub["poor_srh"].values, w) * 100, 2),
            "multimorbid_pct": round(wmean(sub["multimorbid"].values, w) * 100, 2),
            "subopt_pcc_pct": round(wmean(sub["subopt_pcc"].values, w) * 100, 2),
            "sys_distrust_pct": round(wmean(sub["sys_distrust"].values, w) * 100, 2)
        }

    # Oaxaca-Blinder: (a) Poorest Q1 vs Richest Q5 on fg_any (2022-2025); (b) NHI-Only vs NHI+Private on fg_any
    oax_cov_q = ["age_grp", "female", "poor_srh", "any_chronic", "multimorbid", "college", "low_edu", "rural", "medaid", "no_priv_ins", "unemployed_inact", "year"]
    oax_q1_q5 = oaxaca_twofold(d2225[d2225["inc5"] == 5], d2225[d2225["inc5"] == 1], "fg_any", oax_cov_q)
    nhi_only_sub = d2225[d2225["medaid"] == 0].copy()
    oax_cov_pi = ["age_grp", "female", "poor_srh", "any_chronic", "multimorbid", "inc5", "college", "low_edu", "rural", "unemployed_inact", "year"]
    oax_nopriv = oaxaca_twofold(nhi_only_sub[nhi_only_sub["no_priv_ins"] == 0], nhi_only_sub[nhi_only_sub["no_priv_ins"] == 1], "fg_any", oax_cov_pi)

    # ARM 4: 5-Fold Cross-Fitted DML + Sensitivity Bounds (2022-2025, N = 60,979)
    dml_list = []
    cov_base = ["age_grp", "female", "poor_srh", "any_chronic", "multimorbid", "college", "low_edu", "rural", "medaid", "no_priv_ins", "unemployed_inact", "year"]
    dml_list.append(run_dml(d2225, "q1_poor", "fg_any", cov_base, label="Poorest Q1 vs Q2-Q5 -> Any Cost-Forgone Care"))
    dml_list.append(run_dml(nhi_only_sub, "no_priv_ins", "fg_any", oax_cov_pi, label="No Private Ins. vs Insured (NHI) -> Cost-Forgone"))
    low_inc_2225 = d2225[d2225["inc5"] <= 2].copy()
    cov_ma = ["age_grp", "female", "poor_srh", "any_chronic", "multimorbid", "inc5", "college", "low_edu", "rural", "no_priv_ins", "unemployed_inact", "year"]
    dml_list.append(run_dml(low_inc_2225, "medaid", "fg_any", cov_ma, label="Medical Aid vs Low-Inc NHI (Q1-Q2) -> Cost-Forgone"))
    cov_mm = ["age_grp", "female", "poor_srh", "inc5", "college", "low_edu", "rural", "medaid", "no_priv_ins", "unemployed_inact", "year"]
    dml_list.append(run_dml(d2225, "multimorbid", "fg_any", cov_mm, label="Multimorbidity (2+) vs <2 -> Cost-Forgone Care"))
    cov_srh = ["age_grp", "female", "any_chronic", "multimorbid", "inc5", "college", "low_edu", "rural", "medaid", "no_priv_ins", "unemployed_inact", "year"]
    dml_list.append(run_dml(d2225, "poor_srh", "fg_any", cov_srh, label="Poor SRH vs Good/Fair -> Cost-Forgone Care"))
    cov_rur = ["age_grp", "female", "poor_srh", "any_chronic", "multimorbid", "inc5", "college", "low_edu", "medaid", "no_priv_ins", "unemployed_inact", "year"]
    dml_list.append(run_dml(d2225[d2225["has_outp"] == 1], "rural", "subopt_pcc", cov_rur, label="Rural vs Urban -> Suboptimal Doctor Comm."))

    res = {
        "meta": {"n_2020_2025": int(len(df)), "n_2022_2025": int(len(d2225)), "n_2023_2025": int(len(d2325)), "waves": list(range(2020, 2026))},
        "arm1_annual": annual,
        "arm2_eci_domains": eci_domains,
        "arm2_wagstaff_fg_6yr": wag_fg_6yr,
        "arm2_wagstaff_fg_4yr": wag_fg_4yr,
        "arm2_wagstaff_pcc_4yr": wag_pcc_4yr,
        "arm2_wagstaff_burden_3yr": wag_burden_3yr,
        "arm3_by_quintile": by_quintile,
        "arm3_by_ins_chronic_2225": by_ins_chr,
        "arm3_oaxaca_q1_vs_q5": oax_q1_q5,
        "arm3_oaxaca_nopriv": oax_nopriv,
        "arm4_dml_2225": dml_list
    }
    json.dump(res, open(OUT_JSON, "w"), ensure_ascii=False, indent=2)

    print("\n=== KEY RESULTS SUMMARY ===")
    for y, v in annual.items():
        print(f"  {y}: N={v['n']:,} | Forgone={v['fg_any_pct']:4.2f}% | Multi={v['fg_multi_pct']:4.2f}% | SubPCC={v['subopt_pcc_pct']:5.2f}% | Distrust={v['sys_distrust_pct']:5.2f}% | ECI(fg)={v['eci_fg_any']:+.4f}")
    print(f"\nWagstaff HI (2022-2025 Cost-Forgone): Total ECI={wag_fg_4yr['total_eci']:+.4f} | Need={wag_fg_4yr['need_contrib']:+.4f} ({wag_fg_4yr['need_share_pct']}%) | Non-Need={wag_fg_4yr['nonneed_contrib']:+.4f} ({wag_fg_4yr['nonneed_share_pct']}%) | HI={wag_fg_4yr['horizontal_inequity_HI']:+.4f} ({wag_fg_4yr['hi_share_pct']}%)")
    for c in sorted(wag_fg_4yr["components"], key=lambda x: -abs(x["share_pct"]))[:8]:
        print(f"    {c['var']:18s} ({c['group']:8s}): contrib={c['contrib']:+.4f} ({c['share_pct']:+6.1f}%)")
    print("\nInsurance x Multimorbidity (2022-2025):")
    for k in ["NHI + Private Insurance | All", "NHI Only (No Private) | All", "Medical Aid | All",
              "NHI + Private Insurance | 2+ Multimorbid", "NHI Only (No Private) | 2+ Multimorbid", "Medical Aid | 2+ Multimorbid"]:
        print(f"  {k:44s}: Forgone={by_ins_chr[k]['fg_any_pct']:5.2f}% | Multi={by_ins_chr[k]['fg_multi_pct']:4.2f}% | Burden={by_ins_chr[k]['burden_pct']}%")
    print(f"\nOaxaca Q1 vs Q5: gap={oax_q1_q5['gap_pp']:+.2f} pp (Endow {oax_q1_q5['endow_pct']}%, Struct {oax_q1_q5['struct_pct']}%)")
    print(f"Oaxaca No-Priv vs Priv (NHI): gap={oax_nopriv['gap_pp']:+.2f} pp (Endow {oax_nopriv['endow_pct']}%, Struct {oax_nopriv['struct_pct']}%)")
    print("\nArm 4 DML:")
    for r in dml_list:
        print(f"  {r['label']:52s}: ATE={r['dml_pp']:+.2f} pp [{r['ci_lo_pp']:+.2f}, {r['ci_hi_pp']:+.2f}] | Oster={r['oster_delta']} | RV={r['cinelli_rv_pct']}% | E={r['e_value']}")

if __name__ == "__main__":
    main()
