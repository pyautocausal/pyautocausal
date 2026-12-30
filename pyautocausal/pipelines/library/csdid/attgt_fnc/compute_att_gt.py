import warnings

import numpy as np
import pandas as pd
import patsy

from pyautocausal.pipelines.library.csdid.drdid import (
    drdid_panel,
    drdid_rc,
    reg_did_panel,
    reg_did_rc,
    std_ipw_did_panel,
    std_ipw_did_rc,
)
from pyautocausal.pipelines.library.csdid.utils.bmisc import panel2cs2

fml = patsy.dmatrices


def compute_att_gt(dp, est_method="dr", base_period="varying"):
    yname = dp["yname"]
    tname = dp["tname"]
    idname = dp["idname"]
    xformla = dp["xformla"]
    data = dp["data"].copy()
    panel = dp["panel"]
    control_group = dp["control_group"]
    anticipation = dp["anticipation"]
    gname = dp["gname"]
    n = dp["n"]
    tlist = dp["tlist"]
    glist = dp["glist"]

    tlist_len = len(tlist) - 1 if base_period != "universal" else len(tlist)
    tfac = 1 if base_period != "universal" else 0

    inf_func = []
    att_est, group, year, post_array = [], [], [], []

    def add_att_data(att=0, pst=0, inf_f=None):
        inf_func.append([] if inf_f is None else inf_f)
        att_est.append(att)
        group.append(g)
        year.append(tn)
        post_array.append(pst)

    never_treated = control_group == "nevertreated"
    if never_treated:
        data["C"] = (data[gname] == 0).astype(int)
    data["y_main"] = data[yname]

    for g_index, g in enumerate(glist):
        G_main = data[gname] == glist[g_index]
        data = data.assign(G_m=G_main.astype(int))

        for t_i in range(tlist_len):
            pret = t_i
            tn = tlist[t_i + tfac]

            if base_period == "universal":
                try:
                    pret = np.where((tlist + anticipation) < g)[0][-1]
                except IndexError as exc:
                    raise ValueError(
                        f"There are no pre-treatment periods for the group first treated at {g}. "
                        "Units from this group are dropped."
                    ) from exc

            if base_period == "universal" and pret == tn:
                add_att_data(att=0, pst=0, inf_f=np.zeros(len(data)))
                continue

            if not never_treated:
                n1 = data[gname] == 0
                n2 = data[gname] > (tlist[max(t_i, pret) + tfac] + anticipation)
                n3 = data[gname] != glist[g_index]
                row_eval = n1 | (n2 & n3)
                data = data.assign(C=row_eval.astype(int))

            if glist[g_index] <= tlist[t_i + tfac]:
                pret_mask = (np.array(tlist) + anticipation) < glist[g_index]
                if not any(pret_mask):
                    warnings.warn(
                        f"There are no pre-treatment periods for the group first treated at "
                        f"{glist[g_index]}. Units from this group are dropped."
                    )
                    break
                pret = np.where(pret_mask)[0][-1]

            post_treat = int(g <= tn)

            if base_period == "universal" and pret == tn:
                add_att_data(att=0, pst=post_treat, inf_f=np.zeros(len(data)))
                continue

            disdat = data[(data[tname] == tn) | (data[tname] == tlist[pret])]

            if panel:
                disdat = panel2cs2(disdat, yname, idname, tname)
                disdat = disdat.dropna()
                n = len(disdat)
                dis_idx = np.array(disdat.G_m == 1) | np.array(disdat.C == 1)
                disdat = disdat.loc[dis_idx, :]
                n1 = len(disdat)
                G = disdat.G_m
                C = disdat.C
                w = disdat.w

                ypre = disdat.y0 if tn > pret else disdat.y1
                ypost = disdat.y0 if tn < pret else disdat.y1
                _, covariates = fml(xformla, data=disdat, return_type="dataframe")

                G, C, w, ypre = map(np.array, [G, C, w, ypre])
                ypost, covariates = map(np.array, [ypost, covariates])

                if callable(est_method):
                    est_att_f = est_method
                elif est_method == "reg":
                    est_att_f = reg_did_panel
                elif est_method == "ipw":
                    est_att_f = std_ipw_did_panel
                elif est_method == "dr":
                    est_att_f = drdid_panel
                else:
                    raise ValueError(f"Unsupported est_method: {est_method}")

                att_gt, att_inf_func = est_att_f(ypost, ypre, G, i_weights=w, covariates=covariates)

                inf_zeros = np.zeros(n)
                att_inf = n / n1 * att_inf_func
                inf_zeros[dis_idx] = att_inf

                add_att_data(att_gt, inf_f=inf_zeros)
            else:
                right_ids = disdat.loc[disdat.G_m.eq(1) | disdat.C.eq(1), "rowid"].to_numpy()
                dis_idx = (data["rowid"].isin(right_ids)) & (
                    data[tname].isin([tlist[t_i + tfac], tlist[pret]])
                )
                disdat = data.loc[dis_idx]

                G = disdat.G_m.to_numpy()
                C = disdat.C.to_numpy()
                Y = disdat[yname].to_numpy()
                post = (disdat[tname] == tlist[t_i + tfac]).astype(int).to_numpy()
                w = disdat.w.to_numpy()
                n1 = sum(G + C)

                skip_this_att_gt = False
                if np.sum(G * post) == 0:
                    warnings.warn(f"No units in group {g} in time period {t_i + tfac + 1}")
                    skip_this_att_gt = True
                if np.sum(G * (1 - post)) == 0:
                    warnings.warn(f"No units in group {g} in time period {t_i + 1}")
                    skip_this_att_gt = True
                if np.sum(C * post) == 0:
                    warnings.warn(f"No available control units for group {g} in time period {t_i + tfac + 1}")
                    skip_this_att_gt = True
                if np.sum(C * (1 - post)) == 0:
                    warnings.warn(f"No available control units for group {g} in time period {t_i + 1}")
                    skip_this_att_gt = True

                if skip_this_att_gt:
                    add_att_data(att=np.nan, pst=post_treat, inf_f=np.full(n, np.nan))
                    continue

                try:
                    _, covariates = fml(xformla, data=disdat, return_type="dataframe")
                    covariates = np.array(covariates)
                except Exception as exc:
                    warnings.warn(f"Formula processing failed: {exc}")
                    _, x_str = xformla.split("~", 1)
                    xs1_col_names = [x.strip() for x in x_str.split("+") if x.strip() != "1"]
                    ones = np.ones((len(disdat), 1))
                    try:
                        covariates = np.append(disdat[xs1_col_names].to_numpy(), ones, axis=1)
                    except Exception:
                        covariates = ones

                if callable(est_method):
                    est_att_f = est_method
                elif est_method == "reg":
                    est_att_f = reg_did_rc
                elif est_method == "ipw":
                    est_att_f = std_ipw_did_rc
                elif est_method == "dr":
                    est_att_f = drdid_rc
                else:
                    raise ValueError(f"Unsupported est_method: {est_method}")

                att_gt, att_inf_func = est_att_f(y=Y, post=post, D=G, i_weights=w, covariates=covariates)
                att_inf_func = (n / n1) * att_inf_func

                inf_func_df = pd.DataFrame({"inf_func": att_inf_func, "right_ids": right_ids}).fillna(0)

                inf_zeros = np.zeros(n)
                aggte_inffunc = inf_func_df.groupby("right_ids").inf_func.sum()
                unique_rowids = np.asarray(data["rowid"].unique())
                dis_idx1 = np.isin(unique_rowids, aggte_inffunc.index.to_numpy())
                inf_zeros[dis_idx1] = np.array(aggte_inffunc)

                add_att_data(att_gt, pst=post_treat, inf_f=inf_zeros)

    output = {
        "group": group,
        "year": year,
        "att": att_est,
        "post ": post_array,
    }
    return (output, np.vstack(inf_func))
