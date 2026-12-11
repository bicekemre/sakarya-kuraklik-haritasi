"""Çok ufuklu tahmin verisi: t ayından h ay sonrasının SPI-k sınıfı.
Girdi haritaları veri.npz + tahmin.npz'den, hedefler CHIRPS'ten gelir. SPI parametreleri yalnız 1981-2010."""
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
from hazirla import RAW, EGITIM_SON, DOGRULAMA_SON

B = Path(__file__).resolve().parent
KANAL = [7 * l + k for l in range(6) for k in (0, 1)] + [42, 43, 44]     # yağış geçmişi + ay + klim_z


def yukle():
    d, g = np.load(B / "veri.npz"), np.load(B / "tahmin.npz")
    ch = xr.open_dataset(RAW / "chirps" / "chirps_v3_monthly_sakarya.nc").sortby("time")
    t = pd.DatetimeIndex(ch.time.values)
    p, T = ch.precip.values.astype(float), len(t)
    if int(g["on_ay"]):                               # ön veri ayları: yalnız en son girdiler
        p = np.concatenate([p, np.load(B / "on_veri.npz")["p"]]); t = pd.date_range(t[0], periods=len(p), freq="MS")
    p = np.pad(np.nan_to_num(p), ((0, 0), (3, 3), (2, 2)))
    X = np.concatenate([d["X"], g["x"]])           # satır j: son bilinen ay t[j+7]
    assert len(X) == len(t) - 7
    return X, p, t, d["maske"], T


def hazirla(k, h, X, p, t, maske, Tn):
    # Tn: nihai veri ayı sayısı; ön veri ayları hedef (gözlem) olarak kullanılmaz
    """-> x (N,45,32,32), y (N,32,32; 255=yok), bolum (N; 3=gelecek), hedef tarihleri"""
    T = len(t); tum = pd.date_range(t[0], periods=T + h, freq="MS"); ay = tum.month.values
    eg = np.asarray(t <= EGITIM_SON)
    ort = np.stack([p[eg & (ay[:T] == m)].mean(0) for m in range(1, 13)])
    c = np.cumsum(np.concatenate([np.zeros_like(p[:1]), p]), 0)
    top = np.full(p.shape, np.nan); top[k - 1:] = c[k:] - c[:-k]
    x = np.concatenate([X, np.zeros_like(X[:, :1])], 1); y = np.full((len(X), 32, 32), 255, "uint8")
    son = np.arange(7, T); hedef = son + h
    bek = np.zeros((len(X), 32, 32))
    for j, (s, b) in enumerate(zip(son, hedef)):
        for q in range(b - k + 1, b + 1): bek[j] += p[q] if q <= s else ort[ay[q] - 1]
    with np.errstate(all="ignore"):
        for m in range(1, 13):
            e = top[eg & (ay[:T] == m)]; e = e[np.isfinite(e[:, 16, 16])]
            o = e.mean(0); A = np.maximum(np.log(o) - np.log(np.maximum(e, .1)).mean(0), 1e-6); a = (1 + np.sqrt(1 + 4 * A / 3)) / (4 * A)
            z = lambda v: np.clip(np.nan_to_num(stats.norm.ppf(np.clip(stats.gamma.cdf(v, a, scale=o / a), .0005, .9995))), -3.5, 3.5)
            s = ay[hedef] == m; x[s, 44] = z(bek[s])
            s &= hedef < T; w = z(top[hedef[s]]); y[s] = np.where(w <= -1, 0, np.where(w >= 1, 2, 1))
    aci = 2 * np.pi * ay[hedef] / 12
    x[:, 42], x[:, 43] = np.sin(aci)[:, None, None], np.cos(aci)[:, None, None]
    x[:, 44] *= maske; y[:, ~maske] = 255
    ht = tum[hedef]
    bolum = np.where(hedef >= Tn, 3, np.where(ht <= EGITIM_SON, 0, np.where(ht <= DOGRULAMA_SON, 1, 2)))
    return x.astype("float32"), y, bolum, ht
