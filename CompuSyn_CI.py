import numpy as np
import pandas as pd
from dataclasses import dataclass
from scipy import stats

#
# This piece of code is written by adapting the method defined by TING-CHAO CHOU
# Chou T, Martin N. CompuSyn software. CompuSyn for drug combinations: PC software and user’s guide: 
# a computer program for quantitation of synergism and antagonism in drug combinations, and the determination of IC50 and ED50 and LD50 values. 
# ComboSyn Inc., Paramus, NJ. 2005
#

# ---------- Utilities ----------
def clamp(x, lo=1e-6, hi=0.99):
    return np.clip(x, lo, hi)

def to_fa(treated, control):
    fa = 1.0 - (treated / control)
    return clamp(fa)

@dataclass
class MedianEffectParams:
    m: float
    Dm: float
    r: float

def fit_median_effect(doses, fa, logbase=np.e):
    doses, fa = np.asarray(doses), np.asarray(fa)
    mask = (doses > 0) & (fa > 0) & (fa < 1)
    X = np.log(doses[mask]) if logbase==np.e else np.log10(doses[mask])
    Y = np.log(fa[mask]/(1-fa[mask])) if logbase==np.e else np.log10(fa[mask]/(1-fa[mask]))
    slope, intercept, r, p, se = stats.linregress(X, Y)
    # intercept = -m*log(Dm)  => Dm = exp(-intercept/m) or 10**(-intercept/m)
    if slope == 0:
        raise ValueError("Zero slope in median-effect fit.")
    if logbase==np.e:
        Dm = np.exp(-intercept / slope)
    else:
        Dm = 10 ** (-intercept / slope)
    return MedianEffectParams(m=slope, Dm=Dm, r=r)

def Dx(fa, params: MedianEffectParams):
    fa = np.asarray(fa)
    term = (fa/(1-fa)) ** (1.0/params.m)
    return params.Dm * term

def ci_exclusive(D1, D2, Dx1, Dx2):
    return (D1/Dx1) + (D2/Dx2)

def ci_nonexclusive(D1, D2, Dx1, Dx2):
    return (D1/Dx1) + (D2/Dx2) + (D1*D2)/(Dx1*Dx2)

# ---------- Example pipeline ----------
# Single-agent input format (CSV):
# drug, dose, resp_mean, resp_control
# A, 0.1, 0.85, 1.0
# ...
def fit_single_agent(df_single, drug_name):
    d = df_single[df_single['drug']==drug_name].copy()
    fa = to_fa(d['resp_mean'].values, d['resp_control'].values)
    return fit_median_effect(d['dose'].values, fa, logbase=np.e)

# Combination input format (CSV):
# D1, D2, resp_mean, resp_control
def compute_ci_table(df_combo, p1: MedianEffectParams, p2: MedianEffectParams, label="pair"):
    fa = to_fa(df_combo['resp_mean'].values, df_combo['resp_control'].values)
    fa = clamp(fa)
    Dx1 = Dx(fa, p1)
    Dx2 = Dx(fa, p2)
    D1 = df_combo['D1'].values
    D2 = df_combo['D2'].values

    ci_excl = ci_exclusive(D1, D2, Dx1, Dx2)
    ci_non = ci_nonexclusive(D1, D2, Dx1, Dx2)
    dri1 = Dx1 / D1
    dri2 = Dx2 / D2

    out = pd.DataFrame({
        "label": label,
        "Fa": fa,
        "D1": D1, "D2": D2,
        "Dx1": Dx1, "Dx2": Dx2,
        "CI_exclusive": ci_excl,
        "CI_nonexclusive": ci_non,
        "DRI1": dri1, "DRI2": dri2
    })
    return out

# Usage sketch:
# pA = fit_single_agent(df_single, "A")
# pB = fit_single_agent(df_single, "B")
# ci_table = compute_ci_table(df_combo, pA, pB)
# ci_table.to_csv("Fa_CI_table.csv", index=False)
