"""Kuraklık haritası arayüzü:  streamlit run app.py"""
import io, json
from pathlib import Path
import numpy as np, streamlit as st, torch
import harita as h
from model import FizikUNet, UNet

B = Path(__file__).resolve().parent
# egit.py ile aynı: 6 ayın spi1/spi3 haritaları + ayın sin/cos'u + klim_z
KANAL = [7 * l + k for l in range(6) for k in (0, 1)] + [42, 43, 44]
AYLAR = "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()
MODELLER = {"Önerilen (fizik + U-Net)": "onerilen", "Temel U-Net": "unet_temel", "İklim ortalaması": "klim"}
st.set_page_config("Sakarya kuraklık haritası", page_icon="🗺️", layout="wide")


@st.cache_resource
def yukle(ad):
    m = FizikUNet(len(KANAL)) if ad == "onerilen" else UNet(44)
    m.load_state_dict(torch.load(B / "cikti" / f"{ad}.pt", weights_only=True)); m.eval()
    return m


@st.cache_data
def veri():
    d = np.load(B / "veri.npz"); d = {k: d[k] for k in d.files} | {"X": np.concatenate([d["X"], d["klim_z"][:, None]], 1)}
    t = np.load(B / "tahmin.npz")
    d["son"] = {"x": np.concatenate([t["x"][-1], t["klim_z"][None]]), "tarih": str(t["tarih"]), "on": int(t["on_ay"])}
    d["kara"], d["il"] = h.kirp(d["maske"]), h.il_maskesi(d["lat"], d["lon"]) & h.kirp(d["maske"])
    u = np.load(B / "cikti" / "ufuk.npz"); d["ufuk"] = {k: u[k] for k in u.files}
    d["guven"] = json.loads((B / "cikti" / "ufuk.json").read_text())
    return d


def guven_bilgi(n, tahmin=True):
    """Ön veriye dayanan tahminde güvenilirlik, son nihai veriden sayılan süreye göre (temkinli) verilir."""
    g = d["guven"]; b = g[str(n)]
    if not (tahmin and d["son"]["on"]): return b
    return g["1_on"] if n == 1 else b | {"guven": g[str(min(n + d["son"]["on"], 12))]["guven"]}


def ay_adi(t): return f"{AYLAR[int(t[5:]) - 1]} {t[:4]}"


def olasilik(x, ad):
    with torch.no_grad():
        return h.kirp(yukle(ad)(torch.from_numpy(x[KANAL] if ad == "onerilen" else x[:44])[None]).softmax(1)[0].numpy())


def lejant(parcalar):
    st.markdown(" &nbsp; ".join(f"<span style='display:inline-block;width:14px;height:14px;background:{r};border:1px solid #888;"
                                f"vertical-align:-2px'></span> {a}" for r, a in parcalar) +
                " &nbsp; <span style='display:inline-block;width:18px;border-top:3px solid #888;vertical-align:4px'></span> Sakarya il sınırı", unsafe_allow_html=True)


def sinif_lejant(k=3): return list(zip(h.RENK, [f"Kurak (SPI-{k} ≤ −1)", "Normal", f"Nemli (SPI-{k} ≥ 1)"]))


UFUK = {"1 ay": 1, "3 ay": 3, "6 ay": 6, "1 yıl": 12}
GUVEN = {"iyi": ("🟢 İyi", "Geçmiş testlerde, yalnızca geçmiş ortalamayı söylemekten belirgin biçimde daha isabetli."),
         "düşük": ("🟡 Düşük", "Yön gösterir, ama yanılma payı yüksek; tek başına karar için kullanmayın."),
         "yok": ("🔴 Yok", "Bu kadar ilerisi eldeki verilerle öngörülemiyor; yalnızca geçmiş yılların kuraklık sıklığı gösterilir.")}


def sinif_haritasi(y, p, **kw):
    def ip(i, j):
        return f"<b>{h.AD[y[i, j]]}</b>" + ("" if p is None else "<br/>" + " · ".join(f"{a} %{100 * p[c, i, j]:.0f}" for c, a in enumerate(h.AD)))
    return h.deck(h.hucreler(d["lat"], d["lon"], d["kara"], lambda i, j: h.RENK[y[i, j]], ip), saydam, **kw)


def paylar(y, m): return [(y[m] == c).mean() for c in range(3)]


d = veri()
test = np.flatnonzero(d["bolum"] == 2)[::-1]
etiket = {ay_adi(d["tarih"][k]): int(k) for k in test}
SON = ay_adi(d["son"]["tarih"]) + " (tahmin)"

gorunum = st.sidebar.radio("Görünüm", ["Uyarı paneli", "Analiz"])
panel = gorunum == "Uyarı paneli"
if panel:
    st.title("Sakarya kuraklık uyarı paneli")
    AY_UFUK = {ay_adi(str(d["ufuk"][f"t{n}"][-1]) if n > 1 else d["son"]["tarih"]): n for n in range(1, 13)}
    sure = st.segmented_control("Ne kadar ilerisi?", [*UFUK, "Ay seç"], default="1 ay", key="ufuk") or "1 ay"
    if sure == "Ay seç":
        ufuk = AY_UFUK[st.selectbox("Hangi ay için tahmin?", AY_UFUK, key="ay_sec",
                                    format_func=lambda a: f"{a}  ·  güvenilirlik {GUVEN[guven_bilgi(AY_UFUK[a])['guven']][0]}")]
    else: ufuk = UFUK[sure]
else: ufuk = 1
# iki görünümün ay seçimi ayrı tutulur: gözlemi olmayan ay yalnız panelde var
if ufuk == 1:
    secim = st.sidebar.selectbox("Gösterilen ay" if panel else "Hedef ay", ([SON] if panel else []) + list(etiket), key="ay_panel" if panel else "ay_analiz")
else:
    U = {ay_adi(str(v)): n for n, v in enumerate(d["ufuk"][f"t{ufuk}"])}
    gelecek = list(U)[-1] + " (tahmin)"; U = {gelecek: len(U) - 1} | dict(list(U.items())[-2::-1])
    secim = st.sidebar.selectbox("Gösterilen ay", list(U), key=f"ay_{ufuk}")
saydam = st.sidebar.slider("Renk yoğunluğu", .1, 1., .4, .05)
if ufuk > 1:
    n = U[secim]; p, baslik, yuk = h.kirp(d["ufuk"][f"p{ufuk}"][n]), secim, None
    gercek = None if secim == gelecek else h.kirp(d["ufuk"][f"y{ufuk}"][n])
else:
    with st.sidebar.expander("Kendi haritanı yükle"):
        yuk = st.file_uploader("Harita dosyası (.npz, 'x': 45×32×32)", type="npz", key="dosya")
        ornek = d["son"]["x"] if secim == SON else d["X"][etiket[secim]]
        buf = io.BytesIO(); np.savez_compressed(buf, x=ornek)
        st.download_button("Seçili ayı örnek olarak indir", buf.getvalue(), "ornek_harita.npz")

    x, baslik = ornek, secim
    gercek = None if secim == SON else h.kirp(d["Y"][etiket[secim]])
    if yuk:
        try:
            x, gercek, baslik = np.load(yuk, allow_pickle=False)["x"].astype("float32"), None, "Yüklenen dosya"
            assert x.shape == (45, 32, 32) and np.isfinite(x).all()
        except Exception:
            st.error("Dosya okunamadı: 'x' adlı, 45×32×32 boyutlu sayısal dizi gerekli."); st.stop()
    if panel: p = olasilik(x, "onerilen")

if panel:
    bilgi = guven_bilgi(ufuk, secim.endswith("(tahmin)") and not yuk); spi, guven = bilgi["spi"], bilgi["guven"]
    y = p.argmax(0); pay = paylar(y, d["il"])
    _, ad, renk, aciklama = h.seviye(pay[0])
    if guven == "yok": ad, renk, aciklama = "TAHMİN YAPILAMIYOR", "#566573", "Bu süre için uyarı seviyesi verilmiyor."
    st.markdown(f"<div style='background:{renk};color:#fff;padding:14px 18px;border-radius:8px'><div style='font-size:1.5rem;font-weight:700'>"
                f"{baslik}: {ad}</div>{aciklama}</div>", unsafe_allow_html=True)
    st.markdown(f"**Tahmin güvenilirliği: {GUVEN[guven][0]}** — {GUVEN[guven][1]}")
    if secim.endswith("(tahmin)") and not yuk:
        st.caption(f"Süre, eldeki son veri ayı olan {AYLAR[(int(d['son']['tarih'][5:]) - 2) % 12]} sonrasından sayılır. "
                   f"Ölçüt: hedef ayla biten son {spi} ayın yağışı (SPI-{spi}).")
        if d["son"]["on"]:
            st.warning("En son ayın yağışı **ön veridir**; geçmişte nihai veriden sık sık %20–50 saptı. Nihai veri çıkınca tahmin değişebilir. Güvenilirlik bu yüzden temkinli verilmiştir.")
    k = st.columns(4)
    if guven == "yok": k[0].metric("Olağan kurak olasılığı", f"%{100 * bilgi['normal_kurak_payi']:.0f}", help="1981–2010 sıklığı")
    else: k[0].metric("Kurak olasılığı", f"%{100 * p[0][d['il']].mean():.0f}",
                help=f"İl ortalaması. Olağan değer (1981–2010): %{100 * bilgi['normal_kurak_payi']:.0f}")
    if guven != "yok": k[0].caption(f"olağan: %{100 * bilgi['normal_kurak_payi']:.0f}")
    if guven == "yok":                          # renkli sınıf haritası yanlış güven verir
        lejant([("#95a5a6", "Öngörülemiyor")])
        harita = h.deck(h.hucreler(d["lat"], d["lon"], d["kara"], lambda i, j: "#95a5a6", lambda i, j: f"<b>Öngörülemiyor</b>"), saydam)
    else:
        for s, a, v in zip(k[1:], ["Kurak alan", "Normal alan", "Nemli alan"], pay): s.metric(a, f"%{100 * v:.0f}", help="Sakarya il sınırı içinde, en olası sınıfa göre pay")
        lejant(sinif_lejant(spi)); harita = sinif_haritasi(y, p)
    st.pydeck_chart(harita, key=f"panel{ufuk}", height=560)
    if gercek is not None: st.info(f"Geçmiş ay: ilde gerçekleşen kurak alan payı %{100 * paylar(gercek, d['il'])[0]:.0f}.")
    st.subheader("Önümüzdeki 12 ay")
    satir = []
    for a, n in AY_UFUK.items():
        q = olasilik(d["son"]["x"], "onerilen") if n == 1 else h.kirp(d["ufuk"][f"p{n}"][-1]).astype(float)
        b = guven_bilgi(n); kurak = paylar(q.argmax(0), d["il"])[0]
        satir.append({"Ay": a, "Uyarı": "—" if b["guven"] == "yok" else {"UYARI YOK": "Yok", "İZLEME": "İzleme", "DİKKAT": "Dikkat", "UYARI": "Uyarı"}[h.seviye(kurak)[1]],
                      "Kurak olasılığı": "—" if b["guven"] == "yok" else f"%{100 * q[0][d['il']].mean():.0f}", "Olağan": f"%{100 * b['normal_kurak_payi']:.0f}",
                      "Güvenilirlik": GUVEN[b["guven"]][0], "Ölçüt": f"SPI-{b['spi']}"})
    st.dataframe(satir, hide_index=True, use_container_width=True, height=458)
    with st.expander("Seviyeler nasıl belirleniyor?"):
        st.markdown("İl sınırı içinde kurak tahmin edilen alana göre (öneri eşikleri): **%10** ve üzeri izleme, **%30** dikkat, **%60** uyarı.  \n"
                    "1 ay kısa dönem kuraklığı (SPI-3), daha uzun süreler yıllık kuraklığı (SPI-12) gösterir; ikisi doğrudan karşılaştırılamaz.")
else:
    st.title("Model analizi")
    s1, s2 = st.columns(2)
    model = MODELLER[s1.selectbox("Model", MODELLER)]
    if model == "klim":
        if yuk: st.warning("İklim ortalaması yüklenen dosyada kullanılamaz; başka model seçin."); st.stop()
        p, y = None, h.kirp(d["klim"][etiket[secim]])
    else:
        p = olasilik(x, model); y = p.argmax(0)
    tur = s2.selectbox("Harita", ["Sınıf"] + (["Kurak olasılığı"] if p is not None else []) + (["Hata"] if gercek is not None else []))
    if gercek is not None:
        k1, k2, k3 = st.columns(3)
        k1.metric("Doğru bilinen alan", f"%{100 * (y == gercek)[d['kara']].mean():.0f}", help="Tüm harita")
        k2.metric("Tahmin edilen kurak alan", f"%{100 * paylar(y, d['kara'])[0]:.0f}"); k3.metric("Gerçek kurak alan", f"%{100 * paylar(gercek, d['kara'])[0]:.0f}")
    sol, sag = st.columns(2)
    with sol:
        st.subheader(f"Tahmin – {baslik}")
        if tur == "Sınıf":
            lejant(sinif_lejant()); g = sinif_haritasi(y, p, zoom=7.6)
        elif tur == "Kurak olasılığı":
            kademe = ["#fdf2e9", "#f5cba7", "#e59866", "#ca6f1e", "#873600"]
            lejant([(r, f"%{20 * n}–{20 * n + 20}") for n, r in enumerate(kademe)])
            g = h.deck(h.hucreler(d["lat"], d["lon"], d["kara"], lambda i, j: kademe[min(int(p[0, i, j] * 5), 4)], lambda i, j: f"Kurak olasılığı %{100 * p[0, i, j]:.0f}"), saydam, 7.6)
        else:
            lejant([("#d5dbdb", "Doğru"), ("#7d3c98", "Yanlış")])
            g = h.deck(h.hucreler(d["lat"], d["lon"], d["kara"], lambda i, j: "#d5dbdb" if y[i, j] == gercek[i, j] else "#7d3c98",
                                  lambda i, j: f"Tahmin: {h.AD[y[i, j]]}<br/>Gerçek: {h.AD[gercek[i, j]]}"), saydam, 7.6)
        st.pydeck_chart(g, key="tahmin", height=420)
    if gercek is not None:
        with sag:
            st.subheader("Gerçekleşen (CHIRPS)"); lejant(sinif_lejant())
            st.pydeck_chart(sinif_haritasi(gercek, None, zoom=7.6), key="gercek", height=420)
    st.subheader("Test sonuçları (Ocak 2018 – Ekim 2026)")
    R = json.loads((B / "cikti" / "sonuclar.json").read_text())
    ADLAR = {"hep_normal": "Hep normal", "kalicilik": "Kalıcılık", "klimatoloji_dolgu": "İklim ortalaması", "unet_yalniz_yagis": "U-Net, yalnız yağış",
             "unet_temel": "Temel U-Net", "unet_dikkat": "U-Net + dikkat", "unet_odakdice": "U-Net + odak-Dice", "unet_dikkat_odakdice": "U-Net + dikkat + odak-Dice",
             "unet_klim_kanal": "U-Net + fizik kanalı", "fizik_tum": "Fizik + U-Net, tüm değişkenler", "fizik_dikkat": "Fizik + dikkatli U-Net",
             "onerilen": "Önerilen (fizik + U-Net)", "yalniz_fizik": "Yalnız fizik formülü"}
    st.dataframe(sorted(({"Yöntem": a, **{o: round(R[k]["test"][o], 3) for o in ("makroF1", "kurakIoU", "dogruluk")}} for k, a in ADLAR.items()),
                        key=lambda r: -r["makroF1"]), hide_index=True, use_container_width=True, column_config={"makroF1": "Makro F1", "kurakIoU": "Kurak IoU", "dogruluk": "Doğruluk"})
    st.caption("En yüksek başarı yalnız fizik formülünde; U-Net düzeltmesi bu az veriyle onu geçemiyor. Fizik yaklaşımı ilk test sonuçları görüldükten sonra eklendi.")
    st.subheader("Tahmin süresine göre güvenilirlik")
    st.dataframe([{"Süre": a, "Ölçüt": f"SPI-{d['guven'][str(n)]['spi']}", "Beceri (doğrulama)": round(d["guven"][str(n)]["beceri_dogrulama"], 2),
                   "Beceri (test)": round(d["guven"][str(n)]["beceri_test"], 2), "Güvenilirlik": GUVEN[d["guven"][str(n)]["guven"]][0]} for a, n in UFUK.items()],
                 hide_index=True, use_container_width=True)
    st.caption("Beceri: kurak olasılığının Brier beceri puanı. 1 kusursuz, 0 geçmiş ortalamayı söylemekle aynı.")
    with st.expander("Grafikler"):
        for n, (dosya, a) in enumerate([("karisiklik", "Karışıklık matrisi (önerilen)"), ("degisken_onemi", "Değişken önemi"), ("egri_kayip", "Eğitim kaybı"),
                                        ("egri_f1", "Doğrulama makro F1"), ("karsilastirma_kurakIoU", "Kurak IoU karşılaştırması"), ("sinif_dagilimi", "Sınıf dağılımı")]):
            if n % 2 == 0: ks = st.columns(2)
            ks[n % 2].image(str(B / "cikti" / f"{dosya}.png"), caption=a)

st.caption("Deneysel ders prototipidir; resmî uyarı amacıyla kullanılamaz. Veri: CHIRPS v3.0, ERA5-Land. İl sınırı: geoBoundaries (CC BY-SA 2.0).")
