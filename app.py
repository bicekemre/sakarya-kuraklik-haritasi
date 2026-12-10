"""Kuraklık haritası prototipi:  streamlit run app.py"""
import io
from pathlib import Path
import numpy as np, streamlit as st, torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from model import UNet

B = Path(__file__).resolve().parent
RENK, AD = ["#c0392b", "#f4e9c1", "#2e86c1"], ["Kurak (SPI-3 ≤ −1)", "Normal", "Nemli (SPI-3 ≥ 1)"]
st.set_page_config("Sakarya kuraklık haritası", layout="wide")


@st.cache_resource
def yukle():
    m = UNet(44, True); m.load_state_dict(torch.load(B / "cikti" / "onerilen.pt", weights_only=True)); m.eval()
    return m


@st.cache_data
def veri():
    d = np.load(B / "veri.npz"); return {k: d[k] for k in d.files}


def ciz(a, d, baslik):
    f, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(np.where(d["maske"], a, np.nan)[3:-3, 2:-2], cmap=ListedColormap(RENK), vmin=0, vmax=2,
              extent=[d["lon"][0], d["lon"][-1], d["lat"][-1], d["lat"][0]], aspect="auto")
    ax.set(title=baslik, xlabel="Boylam", ylabel="Enlem"); ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(RENK, AD)], fontsize=7)
    return f


d = veri()
st.title("Sakarya ve çevresi – gelecek ay kuraklık haritası")
st.caption("Deneysel ders prototipidir; resmî uyarı amacıyla kullanılamaz.")
test = np.flatnonzero(d["bolum"] == 2)[::-1]
yuk = st.sidebar.file_uploader("Harita dosyası yükle (.npz, 'x': 44×32×32)", type="npz")
i = st.sidebar.selectbox("veya test döneminden hedef ay seç", test, format_func=lambda k: d["tarih"][k])
buf = io.BytesIO(); np.savez_compressed(buf, x=d["X"][i]); st.sidebar.download_button("Seçili ayı örnek dosya olarak indir", buf.getvalue(), f"ornek_{d['tarih'][i]}.npz")
x, gercek = d["X"][i], d["Y"][i]
if yuk:
    try:
        x, gercek = np.load(yuk, allow_pickle=False)["x"].astype("float32"), None
        assert x.shape == (44, 32, 32) and np.isfinite(x).all()
    except Exception:
        st.error("Dosya okunamadı: 'x' adlı, 44×32×32 boyutlu sayısal dizi gerekli."); st.stop()
with torch.no_grad(): p = yukle()(torch.from_numpy(x)[None]).softmax(1)[0].numpy()
y = p.argmax(0); pay = [(y[d["maske"]] == c).mean() for c in range(3)]
for s, a, v in zip(st.columns(3), AD, pay): s.metric(a, f"%{100 * v:.0f}")
s1, s2 = st.columns(2)
s1.pyplot(ciz(y, d, "Model tahmini" + ("" if yuk else f" – {d['tarih'][i]}")))
if gercek is not None: s2.pyplot(ciz(gercek, d, "Gerçekleşen (CHIRPS)"))
