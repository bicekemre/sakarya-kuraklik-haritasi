# Sakarya Kuraklık Haritası

Görüntü İşleme dersi projesi: iklim haritalarını çok kanallı görüntü gibi ele alıp Sakarya ve çevresi için **bir sonraki ayın kuraklık sınıfını** (kurak / normal / nemli) piksel bazında bölütler.

> Deneysel ders prototipidir; resmî uyarı amacıyla kullanılamaz.

## Yöntem
- **Girdi:** son 6 ayın CHIRPS yağış ve ERA5-Land haritaları
- **Hedef:** bir sonraki ayın CHIRPS SPI-3 sınıfı (≤ −1 kurak, ≥ 1 nemli)
- **Bölme:** eğitim 1981–2010, doğrulama 2011–2017, test 2018–Ekim 2026; SPI ve anomali parametreleri yalnızca eğitim döneminden
- **Modeller:** U-Net, dikkat kapılı U-Net ve fizik rehberli U-Net

## Sonuçlar (test, 3 tohum ortalaması)
| Yöntem | Makro F1 | Kurak IoU |
|---|---|---|
| Kalıcılık | 0,614 | 0,367 |
| U-Net, tüm değişkenler (temel) | 0,653 | 0,460 |
| İklim ortalaması | 0,703 | 0,451 |
| **Önerilen: fizik + U-Net** | 0,735 | 0,544 |
| Fizik + dikkatli U-Net | 0,740 | 0,559 |
| Yalnız fizik formülü (4 parametre) | **0,752** | **0,567** |

Önerilen model temel U-Net'i geçiyor (fark 0,08; %95 güven aralığı 0,05–0,12), ancak yalnız fizik formülü ikisinden de başarılı. Fizik yaklaşımı ilk test sonuçları görüldükten sonra tasarlandığı için bu skorlar iyimser olabilir. Tüm deneyler: [cikti/sonuclar.json](cikti/sonuclar.json)

![Yöntem karşılaştırması](cikti/karsilastirma_makroF1.png)

## Arayüz
- **Uyarı paneli:** gelecek ayın tahmini, uyarı seviyesi ve etkileşimli harita
- **Analiz:** tahmin ile gerçekleşenin karşılaştırması, model seçimi, hata haritası, sonuçlar

Uyarı panelinde süre (1/3/6/12 ay) veya son veriden sonraki 12 aydan biri seçilebilir:

| Kaç ay sonrası | Ölçüt | Test becerisi | Güvenilirlik |
|---|---|---|---|
| 1 | SPI-3 | 0,49 | İyi |
| 2 | SPI-12 | 0,51 | İyi |
| 3 | SPI-12 | 0,40 | İyi |
| 4 | SPI-12 | 0,31 | Düşük |
| 5 | SPI-12 | 0,24 | Düşük |
| 6 | SPI-12 | 0,17 | Düşük |
| 7–12 | SPI-12 | 0,14 → 0,00 | Yok (uyarı verilmez) |

Beceri, kurak olasılığının Brier beceri puanıdır: 1 kusursuz, 0 geçmiş ortalamayı söylemekle aynı. Güvenilirlik doğrulama ve test dönemlerinin ikisine birden bakar; 7–12 ay doğrulamada beceri göstermez. 1 ay önerilen modeli, diğerleri fizik formülünü kullanır. Tüm değerler: [cikti/ufuk.json](cikti/ufuk.json)

**Ön veri:** En son ayın nihai CHIRPS verisi çıkmamışsa tahmin girdisinde ön sürümü kullanılır; eğitim ve test yalnız nihai veriyle yapılır. Karşılaştırılan 21 ayda ön veri nihai veriden sık sık %20–50 saptı (ortalama hata 19 mm; aylık ortalamayı kullanmanın hatası 29 mm). Bu nedenle güvenilirlik arayüzde bir kademe temkinli gösterilir.

Uyarı eşikleri (%10 / %30 / %60 kurak alan) öneridir.

## Kurulum ve çalıştırma
```bash
pip install -r requirements.txt
python on_veri.py        # isteğe bağlı: nihai CHIRPS'i çıkmamış son ayın ön verisi
python hazirla.py        # veri.npz ve tahmin.npz üretir
python egit.py           # modelleri eğitir, cikti/ klasörüne yazar
python ufuk_egit.py      # 2–12 aylık tahminler (egit.py'den sonra)
streamlit run app.py     # arayüz
```

## Veri
Veri dosyaları ve eğitilmiş modeller bu depoda yoktur; arayüzden önce `hazirla.py`, `egit.py` ve `ufuk_egit.py` çalıştırılmalıdır. `data/raw/` altında (veya `VERI_KLASORU` ile gösterilen klasörde) şunlar beklenir:
- `chirps/chirps_v3_monthly_sakarya.nc`: [CHIRPS v3.0](https://www.chc.ucsb.edu/data/chirps3) aylık yağış, 1981–2026
- `era5_land/*.nc`: [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means) aylık `tp, t2m, swvl1, swvl3, pev`

Her iki veri de 40,1–41,4 K / 29,8–31,2 D kutusuna kırpılmıştır.

İl sınırı (`sinir/`): [geoBoundaries](https://www.geoboundaries.org), CC BY-SA 2.0.

## Yapay zekâ kullanım beyanı
Kod ve dokümantasyonun hazırlanmasında Claude Code kullanılmıştır.
