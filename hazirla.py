"""CHIRPS + ERA5-Land haritalarından bölütleme veri seti üretir -> veri.npz, tahmin.npz

Girdi  (t ayı): son L=6 ayın 7 kanallı haritası + hedef ayın sin/cos'u = 44 kanal
Hedef (t+1)   : CHIRPS SPI-3 sınıfı: 0 kurak (<=-1), 1 normal, 2 nemli (>=1)
SPI ve anomali parametreleri YALNIZCA eğitim döneminden (1981-2010) hesaplanır.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

BURASI = Path(__file__).resolve().parent
RAW = Path(os.environ.get("VERI_KLASORU", BURASI / "data" / "raw"))
L, EGITIM_SON, DOGRULAMA_SON = 6, "2010-12-01", "2017-12-01"
KANALLAR = ["spi1", "spi3", "era_yagis", "era_sicaklik", "toprak_nemi_1", "toprak_nemi_3", "pot_buharlasma"]


def spi(p, k, aylar, egitim):
    """p: (T,H,W) aylık yağış. Piksel ve takvim ayı bazında gama SPI (Thom yaklaşımı)."""
    r = np.full(p.shape, np.nan)
    c = np.cumsum(np.concatenate([np.zeros_like(p[:1]), p]), 0)
    r[k - 1:] = c[k:] - c[:-k]
    z = np.full_like(r, np.nan)
    for m in range(1, 13):
        sec = aylar == m
        x = r[sec & egitim]
        poz = np.where(x > 0, x, np.nan)
        q = np.nanmean(np.where(np.isnan(x), np.nan, x <= 0), 0)
        ort = np.nanmean(poz, 0)
        A = np.maximum(np.log(ort) - np.nanmean(np.log(poz), 0), 1e-6)
        a = (1 + np.sqrt(1 + 4 * A / 3)) / (4 * A)
        olas = q + (1 - q) * stats.gamma.cdf(r[sec], a, scale=ort / a)
        z[sec] = stats.norm.ppf(np.clip(olas, .0005, .9995))
    return np.where(np.isnan(r), np.nan, np.clip(z, -3.5, 3.5))


def sinif(z):
    return np.where(z <= -1, 0, np.where(z >= 1, 2, 1))


def main():
    ch = xr.open_dataset(RAW / "chirps" / "chirps_v3_monthly_sakarya.nc").sortby("time")
    t = pd.DatetimeIndex(ch.time.values)
    assert len(pd.date_range(t[0], t[-1], freq="MS")) == len(t)
    p = ch.precip.values.astype(float)
    kara = np.isfinite(p).all(0)
    T = len(t)
    # gözlemi olmayan gelecek ayı da ekle (yalnız tahmin girdisi için)
    # nihai verisi çıkmamış ayların ön sürümü (on_veri.py) yalnız tahmin girdisine girer
    on = np.load(BURASI / "on_veri.npz") if (BURASI / "on_veri.npz").exists() else None
    if on is not None and len(on["p"]):
        assert pd.Timestamp(str(on["tarih"][0])) == t[-1] + pd.offsets.MonthBegin(1), "on_veri.npz eski; on_veri.py'yi yeniden çalıştırın"
        p = np.concatenate([p, on["p"].astype(float)])
    Te = len(p)
    tg = pd.date_range(t[0], periods=Te + 1, freq="MS")
    p = np.concatenate([p, np.full_like(p[:1], np.nan)])
    aylar, egitim = tg.month.values, np.asarray(tg <= EGITIM_SON)
    with np.errstate(all="ignore"):
        s1, s3 = spi(p, 1, aylar, egitim), spi(p, 3, aylar, egitim)
        # karşılaştırma ölçütü: bilinen 2 ay + hedef ayın eğitim dönemi ortalaması
        ort = np.stack([np.nanmean(p[egitim & (aylar == m)], 0) for m in range(1, 13)])
        dolgu = np.full_like(p, np.nan)
        for i in range(2, len(p)):
            q = p.copy()[i - 2:i + 1]
            q[2] = ort[aylar[i] - 1]
            dolgu[i] = q.sum(0)
        # toplamı SPI'ye çevir: aynı gama parametreleri (eğitim dönemi gerçek toplamları)
        r3 = np.full_like(p, np.nan)
        r3[2:] = p[2:] + p[1:-1] + p[:-2]
        klim = np.full_like(p, np.nan)
        for m in range(1, 13):
            x = r3[egitim & (aylar == m)]
            o = np.nanmean(x, 0)
            A = np.maximum(np.log(o) - np.nanmean(np.log(x), 0), 1e-6)
            a = (1 + np.sqrt(1 + 4 * A / 3)) / (4 * A)
            klim[aylar == m] = stats.norm.ppf(np.clip(stats.gamma.cdf(dolgu[aylar == m], a, scale=o / a), .0005, .9995))

    parca = [xr.open_dataset(f) for f in sorted((RAW / "era5_land").glob("*.nc"))]
    era = xr.concat([d[["tp", "t2m", "swvl1", "swvl3", "pev"]].drop_vars(["expver", "number"], errors="ignore") for d in parca],
                    dim="valid_time").sortby("valid_time").sel(valid_time=t)
    era = era.sortby("latitude").interp(latitude=ch.latitude, longitude=ch.longitude, method="nearest",
                                        kwargs={"fill_value": None})
    kat = [s1[:Te], s3[:Te]]
    with np.errstate(all="ignore"):
        for v in ["tp", "t2m", "swvl1", "swvl3", "pev"]:
            x = era[v].transpose("valid_time", "latitude", "longitude").values.astype(float)
            z = np.full_like(x, np.nan)
            for m in range(1, 13):
                b = x[(egitim & (aylar == m))[:T]]
                sec = aylar[:T] == m
                z[sec] = (x[sec] - np.nanmean(b, 0)) / np.nanstd(b, 0)
            # ön veri aylarında ERA5 yok: 0 = olağan (tahmin modelleri bu kanalları kullanmaz)
            kat.append(np.concatenate([np.clip(z, -5, 5), np.zeros((Te - T, *z.shape[1:]))]))
    K = np.nan_to_num(np.stack(kat, 1)).astype("float32")      # (T,7,H,W)

    def girdi(i):
        aci = 2 * np.pi * aylar[i + 1] / 12
        sabit = np.stack([np.full(kara.shape, np.sin(aci)), np.full(kara.shape, np.cos(aci))])
        return np.concatenate([K[i - L + 1:i + 1].reshape(-1, *kara.shape), sabit])

    X, Y, ek, hedef_t, kal, kz = [], [], [], [], [], []
    for i in range(2 + L - 1, len(t) - 1):
        X.append(girdi(i))
        Y.append(sinif(s3[i + 1])); kal.append(sinif(s3[i])); ek.append(sinif(klim[i + 1]))
        hedef_t.append(t[i + 1]); kz.append(np.nan_to_num(klim[i + 1]))
    pay = ((0, 0), (0, 0), (3, 3), (2, 2))                      # 26x28 -> 32x32
    pad = lambda a, v=0: np.pad(np.asarray(a), pay[-np.asarray(a).ndim:], constant_values=v)
    X, Y, kal, ek, maske = pad(np.array(X, "float32")), pad(Y, 1), pad(kal, 1), pad(ek, 1), pad(kara)
    Y = np.where(maske, Y, 255).astype("uint8")                 # 255 = deniz, kayba girmez
    ht = pd.DatetimeIndex(hedef_t)
    bolum = np.where(ht <= EGITIM_SON, 0, np.where(ht <= DOGRULAMA_SON, 1, 2))
    np.savez_compressed(BURASI / "veri.npz", X=X, Y=Y, kalicilik=kal, klim=ek, klim_z=pad(np.array(kz, 'float32')), maske=maske, bolum=bolum,
                        tarih=ht.strftime("%Y-%m").values.astype("U7"), kanallar=np.array(KANALLAR),
                        lat=ch.latitude.values, lon=ch.longitude.values)
    np.savez_compressed(BURASI / "tahmin.npz", x=pad(np.array([girdi(i) for i in range(T - 1, Te)], "float32")),
                        klim_z=pad(np.nan_to_num(klim[Te]).astype("float32")), on_ay=Te - T,
                        tarih=tg[-1].strftime("%Y-%m"))
    print("X", X.shape, "kara piksel", maske.sum(), "bölüm", np.bincount(bolum))
    for b, ad in enumerate(["eğitim", "doğrulama", "test"]):
        y = Y[bolum == b]; print(ad, ht[bolum == b][[0, -1]].strftime("%Y-%m").tolist(),
                                 np.round(np.bincount(y[y < 255], minlength=3) / (y < 255).sum(), 3))


if __name__ == "__main__":
    main()
