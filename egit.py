"""Temel/geliştirilmiş modelleri 3 tohumla eğitir, ölçer, ablation ve grafikleri üretir."""
import copy, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from model import FizikUNet, UNet, odak_dice

B = Path(__file__).resolve().parent; C = B / "cikti"; C.mkdir(exist_ok=True)
d = np.load(B / "veri.npz"); X, Y, bol = np.concatenate([d["X"], d["klim_z"][:, None]], 1), d["Y"], d["bolum"]  # 45. kanal: klim_z
YAGIS = [7 * l + k for l in range(6) for k in (0, 1)] + [42, 43]
TUM = list(range(44))
# ad: (kanallar, dikkat, odak-dice kaybı)
DENEY = {"unet_yalniz_yagis": (YAGIS, 0, 0), "unet_temel": (TUM, 0, 0), "unet_dikkat": (TUM, 1, 0),
         "unet_odakdice": (TUM, 0, 1), "unet_dikkat_odakdice": (TUM, 1, 1),
         # tur 2: fizik rehberli (klim_z kanalı + kalan düzeltme)
         "yalniz_fizik": ([44], "f", 0), "unet_klim_kanal": (YAGIS + [44], 0, 0), "fizik_tum": (TUM + [44], 2, 0),
         "fizik_dikkat": (YAGIS + [44], 3, 0), "onerilen": (YAGIS + [44], 2, 0)}
TOHUM = [0, 1, 2]


def karisiklik(y, p):
    m = y != 255
    return np.bincount(y[m].astype(int) * 3 + p[m].astype(int), minlength=9).reshape(3, 3)


def olc(k):
    tp = np.diag(k); iou = tp / np.maximum(k.sum(0) + k.sum(1) - tp, 1); f1 = 2 * tp / np.maximum(k.sum(0) + k.sum(1), 1)
    return {"dogruluk": tp.sum() / k.sum(), "mIoU": iou.mean(), "makroF1": f1.mean(), "kurakIoU": iou[0], "kurakF1": f1[0]}


def tahmin(m, x):
    m.eval()
    with torch.no_grad(): return m(torch.from_numpy(x)).argmax(1).numpy().astype("uint8")


def egit(kan, dik, od, tohum):
    torch.manual_seed(tohum); np.random.seed(tohum)
    xe, ye = X[bol == 0][:, kan], Y[bol == 0]; xd, yd = X[bol == 1][:, kan], Y[bol == 1]
    say = np.bincount(ye[ye < 255], minlength=3); w = torch.tensor((say.sum() / (3 * say)) ** .5, dtype=torch.float32)
    m = FizikUNet(len(kan), dik == 3, dik != 'f') if dik in (2, 3, 'f') else UNet(len(kan), bool(dik)); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    eniyi, sab, gec, kopya = -1, 0, [], None
    for ep in range(60):
        m.train(); top = 0; sira = np.random.permutation(len(xe))
        for i in range(0, len(sira), 16):
            j = sira[i:i + 16]; z = m(torch.from_numpy(xe[j])); y = torch.from_numpy(ye[j]).long()
            k = odak_dice(z, y, w) if od else F.cross_entropy(z, y, weight=w, ignore_index=255)
            o.zero_grad(); k.backward(); o.step(); top += k.item() * len(j)
        # epoch seçimi yalnız doğrulama setine göre
        f = olc(karisiklik(yd, tahmin(m, xd)))["makroF1"]; gec.append((top / len(xe), f))
        if f > eniyi: eniyi, sab, kopya = f, 0, copy.deepcopy(m.state_dict())
        else: sab += 1
        if sab >= 12: break
    m.load_state_dict(kopya); return m, gec, eniyi


def main():
    torch.set_num_threads(6)
    xt, yt = X[bol == 2], Y[bol == 2]; R, P, G = {}, {}, {}
    for ad, p in [("kalicilik", d["kalicilik"]), ("klimatoloji_dolgu", d["klim"])]:
        R[ad] = {"test": olc(karisiklik(yt, p[bol == 2])), "dogrulama": olc(karisiklik(Y[bol == 1], p[bol == 1]))}
    R["hep_normal"] = {"test": olc(karisiklik(yt, np.ones_like(yt)))}
    model = {}
    for ad, (kan, dik, od) in DENEY.items():
        L, t0, v = [], time.time(), []
        for s in TOHUM:
            m, g, e = egit(kan, dik, od, s); p = tahmin(m, xt[:, kan]); L.append(olc(karisiklik(yt, p))); v.append(e)
            P[ad, s] = p; model[ad, s] = m; G.setdefault(ad, g)
        R[ad] = {"test": {k: float(np.mean([l[k] for l in L])) for k in L[0]}, "std": {k: float(np.std([l[k] for l in L])) for k in L[0]},
                 "dogrulama_makroF1": float(np.mean(v)), "parametre": sum(q.numel() for q in m.parameters()), "sure_sn": round(time.time() - t0, 1)}
        print(ad, "dogrulama", round(R[ad]["dogrulama_makroF1"], 3), {k: round(x, 3) for k, x in R[ad]["test"].items()}, "±", round(R[ad]["std"]["makroF1"], 3), R[ad]["sure_sn"], "sn", flush=True)
    for ad in ("kalicilik", "klimatoloji_dolgu", "hep_normal"): print(ad, R[ad].get("dogrulama", {}).get("makroF1"), {k: round(float(x), 3) for k, x in R[ad]["test"].items()})

    # 12 aylık blok bootstrap: makro F1 farkı (3 tohum karışıklıkları toplamı)
    n = len(yt); rng = np.random.default_rng(0)
    ay = lambda p: np.stack([karisiklik(yt[i], p[i]) for i in range(n)])
    A = {a: sum(ay(P[a, s]) for s in TOHUM) for a in DENEY} | {"kalicilik": ay(d["kalicilik"][bol == 2]), "klimatoloji_dolgu": ay(d["klim"][bol == 2])}
    R["bootstrap_makroF1_farki"] = {}
    for a, b in [("onerilen", "unet_temel"), ("onerilen", "kalicilik"), ("onerilen", "klimatoloji_dolgu"), ("unet_temel", "kalicilik"), ("onerilen", "yalniz_fizik")]:
        f = []
        for _ in range(2000):
            j = np.concatenate([np.arange(q, q + 12) % n for q in rng.integers(0, n, n // 12 + 1)])[:n]
            f.append(olc(A[a][j].sum(0))["makroF1"] - olc(A[b][j].sum(0))["makroF1"])
        R["bootstrap_makroF1_farki"][f"{a}-{b}"] = [float(q) for q in np.percentile(f, [2.5, 50, 97.5])]
    print(json.dumps(R["bootstrap_makroF1_farki"]))

    # Değişken önemi: test aylarını karıştırınca makro F1 düşüşü
    m, kan = model["onerilen", 0], DENEY["onerilen"][0]; tem = olc(karisiklik(yt, P["onerilen", 0]))["makroF1"]; R["onem"] = {}
    for k, kad in [(0, 'spi1'), (1, 'spi3'), (44, 'klim_z')]:
        dus = []
        for _ in range(5):
            x = xt.copy(); kn = [44] if k == 44 else [7 * l + k for l in range(6)]; x[:, kn] = x[rng.permutation(n)][:, kn]
            dus.append(tem - olc(karisiklik(yt, tahmin(m, x[:, kan])))["makroF1"])
        R["onem"][str(kad)] = float(np.mean(dus))
    print("önem", {k: round(v, 3) for k, v in R["onem"].items()})
    x1 = torch.from_numpy(xt[:1][:, kan]); t0 = time.time()
    with torch.no_grad(): [m(x1) for _ in range(100)]
    R["cikarim_ms"] = (time.time() - t0) * 10
    # kaydedilecek tohum doğrulama değil ilk tohum: seçim yapılmaz
    for a in ("unet_temel", "onerilen"): torch.save(model[a, 0].state_dict(), C / f"{a}.pt")
    (C / "sonuclar.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))

    def kaydet(ad): plt.tight_layout(); plt.savefig(C / ad, dpi=150); plt.close()
    for i, (b, yl) in enumerate([("kayip", "Eğitim kaybı"), ("f1", "Doğrulama makro F1")]):
        plt.figure(figsize=(6, 4)); [plt.plot([q[i] for q in G[a]], label=a) for a in G]; plt.xlabel("Epoch"); plt.ylabel(yl); plt.legend(); kaydet(f"egri_{b}.png")
    ads = ["hep_normal", "kalicilik", "klimatoloji_dolgu", *DENEY]
    for o in ("makroF1", "kurakIoU"):
        plt.figure(figsize=(7, 4)); plt.barh(ads, [R[a]["test"][o] for a in ads], xerr=[R[a].get("std", {}).get(o, 0) for a in ads]); plt.xlabel(f"Test {o}"); kaydet(f"karsilastirma_{o}.png")
    k = karisiklik(yt, P["onerilen", 0]); k = k / k.sum(1, keepdims=True); plt.figure(figsize=(4.5, 4)); plt.imshow(k, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3): plt.text(j, i, f"{k[i,j]:.2f}", ha="center", color="white" if k[i, j] > .5 else "black")
    et = ["kurak", "normal", "nemli"]; plt.xticks(range(3), et); plt.yticks(range(3), et); plt.xlabel("Tahmin"); plt.ylabel("Gerçek"); kaydet("karisiklik.png")
    plt.figure(figsize=(6, 4)); plt.barh(list(R["onem"]), list(R["onem"].values())); plt.xlabel("Makro F1 düşüşü"); kaydet("degisken_onemi.png")
    plt.figure(figsize=(6, 4)); pb = {a: [np.mean(Y[bol == a][Y[bol == a] < 255] == c) for c in range(3)] for a in range(3)}
    for a, l in enumerate(["eğitim", "doğrulama", "test"]): plt.bar(np.arange(3) + a * .27, pb[a], .27, label=l)
    plt.xticks(np.arange(3) + .27, et); plt.ylabel("Piksel payı"); plt.legend(); kaydet("sinif_dagilimi.png")


if __name__ == "__main__":
    main()
