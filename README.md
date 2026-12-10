# Sakarya Kuraklık Haritası

Görüntü İşleme dersi projesi: iklim haritalarını çok kanallı görüntü gibi ele alıp Sakarya ve çevresi için **bir sonraki ayın kuraklık sınıfını** (kurak / normal / nemli) piksel bazında bölütler.

> Çalışma sürüyor. Deneysel ders prototipidir; resmî uyarı amacıyla kullanılamaz.

## Yöntem
- **Girdi:** son 6 ayın CHIRPS yağış ve ERA5-Land haritaları
- **Hedef:** bir sonraki ayın CHIRPS SPI-3 sınıfı (≤ −1 kurak, ≥ 1 nemli)
- **Bölme:** eğitim 1981–2010, doğrulama 2011–2017, test 2018–Ekim 2026; SPI ve anomali parametreleri yalnızca eğitim döneminden
- **Modeller:** U-Net, dikkat kapılı U-Net ve fizik rehberli U-Net

## İlk tur sonuçları (test, 3 tohum ortalaması)
| Yöntem | Makro F1 | Kurak IoU |
|---|---|---|
| Hep "normal" | 0,252 | 0,000 |
| Kalıcılık | 0,614 | 0,367 |
| İklim ortalaması | **0,703** | 0,451 |
| U-Net, yalnız yağış | 0,679 | **0,488** |
| U-Net, tüm değişkenler (temel) | 0,653 | 0,460 |
| U-Net + dikkat + odak-Dice | 0,643 | 0,443 |

İlk turda dikkat kapısı ve odak-Dice kaybı temel modeli iyileştirmedi. Fizik rehberli modeller bu test sonuçları görüldükten sonra tasarlandı ve henüz sonuçlanmadı; test skorları bu nedenle iyimser olabilir.

## Kurulum ve çalıştırma
```bash
pip install -r requirements.txt
python hazirla.py        # veri.npz üretir
python egit.py           # modelleri eğitir, cikti/ klasörüne yazar
streamlit run app.py     # prototip
```

## Veri
Veri dosyaları bu depoda yoktur. `data/raw/` altında (veya `VERI_KLASORU` ile gösterilen klasörde) şunlar beklenir:
- `chirps/chirps_v3_monthly_sakarya.nc`: [CHIRPS v3.0](https://www.chc.ucsb.edu/data/chirps3) aylık yağış, 1981–2026
- `era5_land/*.nc`: [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means) aylık `tp, t2m, swvl1, swvl3, pev`

Her iki veri de 40,1–41,4 K / 29,8–31,2 D kutusuna kırpılmıştır.

## Yapay zekâ kullanım beyanı
Kod ve dokümantasyonun hazırlanmasında Claude Code kullanılmıştır.
