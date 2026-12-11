"""Nihai CHIRPS'i henüz çıkmamış ayların ön sürümünü (prelim) Sakarya penceresi için indirir -> on_veri.npz
Yalnız tahmin girdisinde kullanılır; eğitim ve test nihai veriyle yapılır.  --kiyas: 2026 ön sürüm/nihai farkı"""
import re, sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, rasterio, xarray as xr
from rasterio.windows import from_bounds
from hazirla import RAW

URL = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/prelim/monthly/global/tifs/"
B = Path(__file__).resolve().parent


def oku(ad, ch):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"), \
            rasterio.open("/vsicurl/" + URL + ad) as f:
        w = from_bounds(29.8, 40.1, 31.2, 41.4, f.transform).round_offsets().round_lengths()
        a, t = f.read(1, window=w).astype("float32"), f.window_transform(w)
    assert a.shape == (ch.sizes["latitude"], ch.sizes["longitude"]), a.shape
    assert abs(t.c + t.a / 2 - float(ch.longitude[0])) < .01 and abs(t.f + t.e / 2 - float(ch.latitude[0])) < .01, "ızgara uymuyor"
    a[a <= -9000] = np.nan
    return a


def main():
    ch = xr.open_dataset(RAW / "chirps" / "chirps_v3_monthly_sakarya.nc").sortby("time")
    son, kara = pd.Timestamp(ch.time.values[-1]), np.isfinite(ch.precip.values).all(0)
    sayfa = urllib.request.urlopen(URL, timeout=60).read().decode()
    ay = {pd.Timestamp(f"{y}-{m}-01"): a for a, y, m in re.findall(r'href="(chirps-v3\.0\.(\d{4})\.(\d{2})\.tif)"', sayfa)}
    if "--kiyas" in sys.argv:
        for t in sorted(k for k in ay if k <= son):
            o, n = oku(ay[t], ch)[kara], ch.precip.sel(time=t).values[kara]
            print(t.strftime("%Y-%m"), f"ön {o.mean():.1f}  nihai {n.mean():.1f}  fark %{100 * (o.mean() / n.mean() - 1):+.0f}  piksel MAE {abs(o - n).mean():.1f} mm")
    yeni = sorted(k for k in ay if k > son)
    assert yeni == list(pd.date_range(son, periods=len(yeni) + 1, freq="MS")[1:]), "aylar ardışık değil"
    p = np.stack([oku(ay[t], ch) for t in yeni]) if yeni else np.empty((0, *kara.shape), "float32")
    for t, a in zip(yeni, p):
        assert np.isfinite(a[kara]).all() and (a[kara] >= 0).all()
        g = ch.precip.sel(time=ch.time.dt.month == t.month).values[:, kara].mean(1)
        print("YENİ", t.strftime("%Y-%m"), f"ortalama {a[kara].mean():.1f} mm; geçmiş {t.month}. aylar ort {g.mean():.1f}, aralık {g.min():.1f}-{g.max():.1f}")
    np.savez_compressed(B / "on_veri.npz", p=p, tarih=np.array([t.strftime("%Y-%m") for t in yeni], "U7"))


if __name__ == "__main__":
    main()
