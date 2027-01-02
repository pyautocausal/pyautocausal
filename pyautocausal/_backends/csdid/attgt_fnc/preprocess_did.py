import warnings

import numpy as np
import pandas as pd
import patsy

from pyautocausal._backends.csdid.utils.bmisc import makeBalancedPanel

fml = patsy.dmatrices


def pre_process_did(
    yname,
    tname,
    idname,
    gname,
    data: pd.DataFrame,
    control_group=("nevertreated", "notyettreated"),
    anticipation=0,
    xformla: str = None,
    panel=True,
    allow_unbalanced_panel=True,
    cband=False,
    clustervar=None,
    weights_name=None,
) -> dict:
    n, _ = data.shape
    control_group = control_group[0] if not isinstance(control_group, str) else control_group
    columns = [idname, tname, yname, gname]
    if control_group not in {"nevertreated", "notyettreated"}:
        raise ValueError(f"Unknown control_group: {control_group}")

    if clustervar is not None:
        columns += [clustervar]
    if weights_name is not None:
        columns += [weights_name]
        w = data[weights_name]
    else:
        w = np.ones(n)

    if xformla is None:
        xformla = f"{yname} ~ 1"

    # A malformed covariate formula must not silently become an unadjusted fit.
    try:
        _, x_cov = fml(xformla, data=data, return_type="dataframe", NA_action="raise")
    except Exception as exc:
        raise ValueError(
            f"Invalid C&S covariate formula or missing model data: {xformla}"
        ) from exc

    _, n_cov = x_cov.shape
    data = pd.concat([data[columns], x_cov], axis=1).assign(w=w)

    data = data.dropna()
    ndiff = n - len(data)
    if ndiff != 0:
        warnings.warn(f"Dropped {ndiff} rows from original data due to missing data.")

    tlist = np.sort(np.asarray(data[tname].unique()))
    glist = np.sort(np.asarray(data[gname].unique()))

    asif_nev_treated = (data[gname] > np.max(tlist)).fillna(False)
    data.loc[asif_nev_treated, gname] = 0

    if len(glist[glist == 0]) == 0:
        if control_group == "nevertreated":
            raise ValueError("There is no available never-treated group")
        value = np.max(glist) - anticipation
        data = data.query(f"{tname} < @value")
        tlist = np.sort(np.asarray(data[tname].unique()))
        glist = np.sort(np.asarray(data[gname].unique()))
        glist = glist[glist < np.max(glist)]

    glist = glist[glist > 0]
    fp = tlist[0]
    glist = glist[glist > fp + anticipation]

    treated_fp = ((data[gname] <= fp) & ~(data[gname] == 0)).fillna(False)
    nfirst_period = int(treated_fp.sum()) if panel else len(data.loc[treated_fp, idname].unique())

    if nfirst_period > 0:
        warnings.warn(f"Dropped {nfirst_period} units that were already treated in the first period.")
        glist_in = np.append(glist, [0])
        data = data.query(f"{gname} in @glist_in")
        tlist = np.sort(np.asarray(data[tname].unique()))
        glist = np.sort(np.asarray(data[gname].unique()))
        glist = glist[glist > 0]
        fp = tlist[0]
        glist = glist[glist > fp + anticipation]

    true_rep_cross_section = not panel

    if panel:
        if allow_unbalanced_panel:
            is_balanced = (
                len(data) == data[idname].nunique() * len(tlist)
                and not data.duplicated(subset=[idname, tname]).any()
            )
            if is_balanced:
                n = len(data[idname].unique())
            else:
                panel = False
                true_rep_cross_section = False
        else:
            keepers = data.dropna().index
            n_before = len(data[idname].unique())
            n_keep = len(data.loc[keepers, idname].unique())
            if len(keepers) < len(data):
                warnings.warn(f"Dropped {n_before - n_keep} observations that had missing data.")
                data = data.loc[keepers]
            n_old = len(data[idname].unique())
            data = makeBalancedPanel(data, idname=idname, tname=tname)
            n = len(data[idname].unique())
            if len(data) == 0:
                raise ValueError(
                    "All observations dropped to convert data to balanced panel. "
                    "Consider setting `panel=False` and/or revisit 'idname'."
                )
            if n < n_old:
                warnings.warn(f"Dropped {n_old - n} observations while converting to balanced panel.")
            tn = tlist[0]
            n = len(data.query(f"{tname} == @tn"))

    if not panel:
        keepers = data.dropna().index.to_numpy()
        ndiff = len(data.loc[keepers]) - len(data)
        if len(keepers) == 0:
            raise ValueError("All observations dropped due to missing data problems.")
        if ndiff < 0:
            data = data.loc[keepers]
        if true_rep_cross_section:
            data = data.assign(rowid=range(len(data)))
            idname = "rowid"
        else:
            data = data.assign(rowid=data[idname])
        n = len(data[idname].unique())

    data = data.sort_values([idname, tname])
    data = data.assign(w1=lambda x: x["w"] * 1)
    if len(glist) == 0:
        raise ValueError(
            f"No valid groups. The variable in '{gname}' should be expressed as the time "
            "a unit is first treated (0 if never-treated)."
        )
    if len(tlist) == 2:
        cband = False
    gsize = data.groupby(data[gname]).size().reset_index(name="count")
    gsize["count"] /= len(tlist)

    reqsize = n_cov + 5
    gsize = gsize[gsize["count"] < reqsize]

    if len(gsize) > 0:
        gpaste = ",".join(map(str, gsize[gname]))
        warnings.warn(
            f"Be aware that there are some small groups in your dataset.\n  Check groups: {gpaste}."
        )
        if 0 in gsize[gname].to_numpy() and control_group == "nevertreated":
            raise ValueError(
                "Never-treated group is too small, try setting control_group='notyettreated'."
            )

    nT, nG = len(tlist), len(glist)
    return {
        "yname": yname,
        "tname": tname,
        "idname": idname,
        "gname": gname,
        "xformla": xformla,
        "data": data,
        "tlist": tlist,
        "glist": glist,
        "n": n,
        "nG": nG,
        "nT": nT,
        "control_group": control_group,
        "anticipation": anticipation,
        "weights_name": weights_name,
        "panel": panel,
        "true_rep_cross_section": true_rep_cross_section,
        "clustervars": clustervar,
    }
