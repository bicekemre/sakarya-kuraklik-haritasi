"""2-12 ay sonrası için fizik modelini (4 parametre, SPI-12) eğitir -> cikti/ufuk.npz, cikti/ufuk.json
U-Net düzeltmesi bu ufuklarda doğrulama başarısını artırmadığı için kullanılmaz.
Güvenilirlik, kurak olasılığının Brier beceri puanıdır (0 = eğitim dönemi sıklığını söylemekle aynı)."""
import copy, json
import numpy as np, torch, torch.nn.functional as F
from model import FizikUNet
from ufuk import B, KANAL, hazirla, yukle


def prob(m, x):
    m.eval()
    with torch.no_grad(): return m(torch.from_numpy(x)).softmax(1).numpy()


def beceri(y, p, ref):
    mk = y != 255; k = (y == 0)[mk]
    return float(1 - ((p[:, 0][mk] - k) ** 2).mean() / ((ref - k) ** 2).mean())


def etiket(dog, test):
    if min(dog, test) <= 0 or max(dog, test) < .05: return "yok"   # iki dönemde de işe yaramalı
    return "iyi" if min(dog, test) >= .3 else "düşük"


def egit(x, y, b):
    torch.manual_seed(0); np.random.seed(0)
    m = FizikUNet(x.shape[1], duzeltme=False); o = torch.optim.AdamW(m.parameters(), 3e-2, weight_decay=0)
    T = {n: (torch.from_numpy(x[b == n]), torch.from_numpy(y[b == n]).long()) for n in (0, 1)}
    kayip = lambda n, i=slice(None): F.cross_entropy(m(T[n][0][i]), T[n][1][i], ignore_index=255)
    eniyi, kopya, sab = 9, None, 0
    for _ in range(60):
        for i in np.array_split(np.random.permutation(len(T[0][0])), len(T[0][0]) // 16):
            o.zero_grad(); kayip(0, i).backward(); o.step()
        with torch.no_grad(): v = kayip(1).item()
        if v < eniyi: eniyi, kopya, sab = v, copy.deepcopy(m.state_dict()), 0
        else: sab += 1
        if sab >= 6: break
    m.load_state_dict(kopya); return m


def main():
    D, Z, R = yukle(), {}, {}
    for h in range(1, 13):
        k = 3 if h == 1 else 12
        x, y, b, ht = hazirla(k, h, *D); x = x[:, KANAL]; ref = float((y[b == 0] == 0).sum() / (y[b == 0] != 255).sum())
        if h == 1:                                  # arayüzdeki mevcut model
            m = FizikUNet(len(KANAL)); m.load_state_dict(torch.load(B / "cikti" / "onerilen.pt", weights_only=True))
        else: m = egit(x, y, b)
        p = prob(m, x); bs = [beceri(y[b == n], p[b == n], ref) for n in (1, 2)]
        R[h] = {"spi": k, "normal_kurak_payi": ref, "beceri_dogrulama": bs[0], "beceri_test": bs[1], "guven": etiket(*bs)}
        print(h, R[h])
        if h > 1:
            s = np.r_[np.flatnonzero(b == 2), len(x) - 1]      # test ayları + son veriden yapılan tahmin
            Z[f"p{h}"], Z[f"y{h}"], Z[f"t{h}"] = p[s].astype("float16"), y[s], ht[s].strftime("%Y-%m").values.astype("U7")
    # Ön veriyle 1 ay: en son ay kesin olmadığından 2 ay sonrasının SPI-3 becerisi alt sınır alınır
    x, y, b, _ = hazirla(3, 2, *D); x = x[:, KANAL]; ref = float((y[b == 0] == 0).sum() / (y[b == 0] != 255).sum()); p = prob(egit(x, y, b), x)
    bs = [beceri(y[b == n], p[b == n], ref) for n in (1, 2)]
    R["1_on"] = R[1] | {"beceri_dogrulama": bs[0], "beceri_test": bs[1], "guven": etiket(*bs)}; print("1_on", R["1_on"])
    np.savez_compressed(B / "cikti" / "ufuk.npz", **Z)
    (B / "cikti" / "ufuk.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
