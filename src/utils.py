"""Utilidades: estilo de gráficos, Kaplan-Meier, C de Harrell, bootstrap, curvas de decisión."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score

PALETA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRIS = "#666666"


def estilo():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2,
        "axes.prop_cycle": matplotlib.cycler(color=PALETA),
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "legend.frameon": False,
    })


def kaplan_meier(t, e):
    """Estimador de Kaplan-Meier. Devuelve tiempos y supervivencia escalonada."""
    t = np.asarray(t, float); e = np.asarray(e, int)
    orden = np.argsort(t); t, e = t[orden], e[orden]
    tiempos = np.unique(t[e == 1])
    s, S = 1.0, []
    for ti in tiempos:
        n = (t >= ti).sum(); d = ((t == ti) & (e == 1)).sum()
        s *= 1 - d / n; S.append(s)
    return np.r_[0, tiempos], np.r_[1, S]


def c_harrell(t, e, riesgo):
    """Índice C de Harrell (riesgo alto = peor pronóstico)."""
    t = np.asarray(t, float); e = np.asarray(e, int); r = np.asarray(riesgo, float)
    conc = disc = emp = 0.0
    for i in np.where(e == 1)[0]:
        m = t > t[i]
        conc += (r[i] > r[m]).sum(); disc += (r[i] < r[m]).sum(); emp += (r[i] == r[m]).sum()
    return (conc + 0.5 * emp) / (conc + disc + emp)


def metricas(y, p):
    return {"AUC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p)}


def calibracion(y, p):
    """Intercepto (calibración global) y pendiente de calibración (regresión logística sobre logit(p))."""
    import statsmodels.api as sm
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    pend = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    inter = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return inter, pend


def bootstrap_ic(y, preds: dict, n=2000, semilla=42, ref=None):
    """IC95 % por bootstrap para AUC/AUPRC/Brier de cada modelo y ΔAUC pareado frente a `ref`."""
    rng = np.random.default_rng(semilla); y = np.asarray(y)
    res = {k: {"AUC": [], "AUPRC": [], "Brier": [], "dAUC": []} for k in preds}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        auc_ref = roc_auc_score(y[idx], preds[ref][idx]) if ref else None
        for k, p in preds.items():
            m = metricas(y[idx], p[idx])
            for kk in ("AUC", "AUPRC", "Brier"):
                res[k][kk].append(m[kk])
            if ref:
                res[k]["dAUC"].append(m["AUC"] - auc_ref)
    return res


def beneficio_neto(y, p, umbrales):
    y = np.asarray(y); n = len(y); out = []
    for pt in umbrales:
        pos = p >= pt
        vp = (pos & (y == 1)).sum(); fp = (pos & (y == 0)).sum()
        out.append(vp / n - fp / n * pt / (1 - pt))
    return np.array(out)
