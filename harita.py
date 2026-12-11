"""Tahminleri GeoJSON hücrelerine çevirir ve etkileşimli harita üretir."""
import json
from pathlib import Path
import numpy as np, pydeck as pdk
from shapely.geometry import Point, shape
from shapely.prepared import prep

RENK = ["#c0392b", "#f4e9c1", "#2e86c1"]
AD = ["Kurak", "Normal", "Nemli"]
SINIR = json.loads((Path(__file__).resolve().parent / "sinir" / "sakarya_sinir.geojson").read_text())
YARIM = 0.025                                   # 0,05° CHIRPS hücresinin yarısı
# İl içi kurak alan payı eşikleri (öneri): alt sınır, ad, renk, açıklama
SEVIYE = [(.60, "UYARI", "#c0392b", "İlin büyük bölümünde kuraklık bekleniyor."),
          (.30, "DİKKAT", "#d35400", "İlin önemli bir bölümünde kuraklık bekleniyor."),
          (.10, "İZLEME", "#b7950b", "İlin bazı kesimlerinde kuraklık bekleniyor."),
          (.00, "UYARI YOK", "#1e8449", "İl genelinde belirgin bir kuraklık beklenmiyor.")]


def rgb(h): return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def kirp(a):
    """32x32 dolgulu dizi -> 26x28 CHIRPS ızgarası."""
    return a[..., 3:-3, 2:-2]


def il_maskesi(lat, lon):
    s = prep(shape(SINIR["features"][0]["geometry"]))
    return np.array([[s.contains(Point(x, y)) for x in lon] for y in lat])


def seviye(kurak_pay): return next(s for s in SEVIYE if kurak_pay >= s[0])


def hucreler(lat, lon, maske, renk, ipucu):
    """renk(i,j) -> '#rrggbb', ipucu(i,j) -> metin; yalnız kara hücreleri."""
    f = []
    for i, j in np.argwhere(maske):
        y, x = float(lat[i]), float(lon[j])
        b, d, g, k = (round(v, 4) for v in (x - YARIM, x + YARIM, y - YARIM, y + YARIM))
        f.append({"type": "Feature", "properties": {"renk": rgb(renk(i, j)), "ipucu": ipucu(i, j) + f"<br/>{y:.2f}° K, {x:.2f}° D"},
                  "geometry": {"type": "Polygon", "coordinates": [[[b, g], [d, g], [d, k], [b, k], [b, g]]]}})
    return {"type": "FeatureCollection", "features": f}


def deck(gj, saydam=.4, zoom=8.0, yukseklik=520):
    return pdk.Deck(
        layers=[pdk.Layer("GeoJsonLayer", gj, id="hucre", get_fill_color="properties.renk", opacity=saydam,
                          stroked=True, get_line_color=[255, 255, 255, 90], line_width_min_pixels=.5, pickable=True, auto_highlight=True),
                pdk.Layer("GeoJsonLayer", SINIR, id="sinir", filled=False, get_line_color=[30, 30, 30], line_width_min_pixels=2.5)],
        initial_view_state=pdk.ViewState(latitude=40.75, longitude=30.5, zoom=zoom, min_zoom=7.4, max_zoom=12),
        map_style=pdk.map_styles.CARTO_LIGHT, height=yukseklik,
        tooltip={"html": "{ipucu}", "style": {"fontSize": "13px"}})
