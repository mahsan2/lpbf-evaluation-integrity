"""Data preparation and feature engineering for the cross-geometry LPBF study."""
import numpy as np
import pandas as pd

RAW = "/home/claude/data_LPBF/dataset.xlsx"

# Tabulated room-temperature thermophysical properties used to build the
# melt-energy ratio. Nominal handbook values; see manuscript Table 3.
MATPROPS = {
    # rho kg/m3, cp J/kgK, Tm K, k W/mK
    "316L":     dict(rho=7990.0, cp=500.0,  Tm=1673.0, k=15.0),
    "AlSi10Mg": dict(rho=2670.0, cp=910.0,  Tm=868.0,  k=150.0),
    "18Ni300":  dict(rho=8100.0, cp=450.0,  Tm=1686.0, k=20.0),
    "IN718":    dict(rho=8190.0, cp=435.0,  Tm=1609.0, k=11.4),
    "Ti6Al4V":  dict(rho=4430.0, cp=546.0,  Tm=1933.0, k=6.7),
    "CuCrZr":   dict(rho=8900.0, cp=390.0,  Tm=1350.0, k=320.0),
}
T0 = 293.0

BASE_NUM = ["Laser Power (W)", "Scan Speed (mm/s)", "Hatch space (mm)",
            "Layer thickness (mm)", "Spot size (mm)", "Geometric Factor", "D50 um"]
CATS = ["Material", "Atmosphere", "Density Measurement Method"]
GEOMS = ["Prismatic", "Cylindrical", "Tensile Samples"]


def load():
    df = pd.read_excel(RAW)
    df = df.rename(columns={"D50 \u03bcm": "D50 um", "RD (%)": "RD",
                            "Printed Geom.": "Geometry", "DOI": "Study"})
    df["Study"] = df["Study"].astype(str).str.strip()
    df["Geometry"] = df["Geometry"].astype(str).str.strip()
    df["Material"] = df["Material"].astype(str).str.strip()
    # Printer strings carry stray whitespace and case variants; normalise for reporting only.
    df["PrinterNorm"] = (df["Printer Model"].astype(str).str.strip()
                         .str.upper().str.replace("-", " ", regex=False)
                         .str.replace("  ", " ", regex=False))
    return df


def add_physics(df):
    """Dimensionless and energy-density descriptors built from measured columns."""
    P = df["Laser Power (W)"]
    v = df["Scan Speed (mm/s)"]
    h = df["Hatch space (mm)"]
    t = df["Layer thickness (mm)"]
    d = df["Spot size (mm)"]
    D50 = df["D50 um"] / 1000.0  # mm

    out = pd.DataFrame(index=df.index)
    out["E_lin"] = P / v                      # J/mm
    out["E_area"] = P / (v * h)               # J/mm2
    out["E_vol"] = P / (v * h * t)            # J/mm3
    out["overlap"] = h / d                    # hatch/beam ratio
    out["layer_ratio"] = t / D50              # layer thickness / median particle
    out["aspect"] = d / t                     # beam/layer aspect
    out["depo_rate"] = v * h * t              # mm3/s
    out["norm_speed"] = v * d / 1.0           # mm2/s, beam-residence proxy
    out["log_Evol"] = np.log10(out["E_vol"])

    rho = df["Material"].map(lambda m: MATPROPS[m]["rho"])
    cp = df["Material"].map(lambda m: MATPROPS[m]["cp"])
    Tm = df["Material"].map(lambda m: MATPROPS[m]["Tm"])
    k = df["Material"].map(lambda m: MATPROPS[m]["k"])
    alpha = k / (rho * cp) * 1e6              # mm2/s

    # Energy required to raise unit volume from T0 to Tm, J/mm3
    Emelt = rho * cp * (Tm - T0) * 1e-9
    out["E_ratio"] = out["E_vol"] / Emelt     # dimensionless melt-energy ratio
    out["Pe"] = (v * d) / alpha               # Peclet number
    out["norm_enthalpy"] = P / (d * np.sqrt(np.pi * alpha * v * d**2)) / (rho * cp * (Tm - T0) * 1e-9)
    out["log_E_ratio"] = np.log10(out["E_ratio"].clip(lower=1e-6))
    return out


PHYS_GEOM = ["E_lin", "E_area", "E_vol", "overlap", "layer_ratio",
             "aspect", "depo_rate", "norm_speed", "log_Evol"]
PHYS_MAT = ["E_ratio", "Pe", "norm_enthalpy", "log_E_ratio"]


def build(feature_set="base"):
    """Return X (DataFrame), y, groups(study), geometry, material."""
    df = load()
    ph = add_physics(df)
    df = pd.concat([df, ph], axis=1)
    df = df[df["Geometry"].isin(GEOMS)].reset_index(drop=True)

    cols = list(BASE_NUM)
    if feature_set in ("phys_geom", "phys_all"):
        cols += PHYS_GEOM
    if feature_set == "phys_all":
        cols += PHYS_MAT

    X = df[cols].copy()
    for c in CATS:
        dummies = pd.get_dummies(df[c], prefix=c.split()[0], drop_first=False).astype(float)
        X = pd.concat([X, dummies], axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    return X, df["RD"].values, df["Study"].values, df["Geometry"].values, df["Material"].values, df
