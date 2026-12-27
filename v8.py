#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kanka-AI v8.0 - offline, CPU dostu Türkçe terminal asistanı.

Kurulum : pip install numpy scipy scikit-learn
Çalıştır: python yapay.py
"""
import os

# Tek çekirdek: fanlar sussun. numpy'den ÖNCE ayarlanmalı.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import ast
import datetime as dt
import heapq
import json
import math
import operator
import random
import re
import sys
import time
from collections import Counter, defaultdict, deque

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

HAFIZA = "ai_hafiza.json"

SICRAMA = False

TOHUM = """
Güneş bir yıldızdır ve çekirdeğinde hidrojeni helyuma dönüştürerek enerji üretir.
Dünya Güneş çevresindeki bir turunu yaklaşık 365 günde tamamlar.
Ay Dünya'nın doğal uydusudur ve gelgitlerin oluşmasında büyük rol oynar.
Su normal basınçta 100 derecede kaynar ve 0 derecede donar.
Yerçekimi kütlesi olan cisimlerin birbirini çekmesine neden olur.
DNA canlıların kalıtsal bilgisini taşıyan bir moleküldür.
Fotosentez bitkilerin ışık enerjisiyle besin ve oksijen üretmesidir.
Işık boşlukta saniyede yaklaşık 300 bin kilometre yol alır.
Atom proton, nötron ve elektronlardan oluşur.
Bilim gözlem, deney ve sorgulama ile ilerler.
Bilimsel bir hipotez deneyle sınanabilir ve yanlışlanabilir olmalıdır.
Evrim canlı popülasyonlarının nesiller boyunca değişmesidir.
Beyin yaklaşık 86 milyar sinir hücresinden oluşur.
Python okunması kolay ve güçlü bir programlama dilidir.
Python veri bilimi, otomasyon ve yapay zeka projelerinde sıkça kullanılır.
Algoritma bir problemi adım adım çözen kurallar dizisidir.
Değişken programda bir veriyi saklayan isimlendirilmiş alandır.
Fonksiyon tekrar kullanılabilen ve belirli bir işi yapan kod bloğudur.
Git kod değişikliklerini takip eden bir sürüm kontrol sistemidir.
GitHub Git depolarını internette barındırmaya ve paylaşmaya yarar.
Hata ayıklama programdaki sorunun kaynağını bulup düzeltme sürecidir.
Döngü aynı kod bloğunu bir koşul sağlandığı sürece tekrar çalıştırır.
Veritabanı bilgileri düzenli biçimde saklayan ve sorgulamayı sağlayan sistemdir.
API iki yazılımın birbiriyle belirli kurallarla konuşmasını sağlar.
HTML web sayfasının yapısını, CSS ise görünümünü belirler.
JavaScript web sayfalarına etkileşim ve hareket kazandırır.
Yapay zeka verilerden örüntü öğrenerek tahmin yapan yazılım sistemlerini kapsar.
Temiz kod okunabilir, sade ve bakımı kolay olan koddur.
Felsefe varlık, bilgi ve değerler üzerine sistemli biçimde düşünmektir.
Sokrates sorular sorarak insanların kendi bilgisini sorgulamasını sağlardı.
Sokrates hiçbir şey bilmediğini bilmenin bilgeliğin başlangıcı olduğunu savundu.
Descartes düşünüyorum öyleyse varım diyerek şüpheden kesinliğe ulaşmaya çalıştı.
Aristoteles erdemin aşırılıklar arasındaki dengeli orta yol olduğunu savundu.
Stoacılık insanın kontrol edebildiği şeylere odaklanmasını öğütler.
Etik doğru ve yanlış davranışın ölçütlerini inceleyen felsefe dalıdır.
Mantık geçerli akıl yürütmenin kurallarını inceler.
Mutluluk çoğu zaman anlamlı ilişkiler ve bir amaç sahibi olmakla bağlantılıdır.
Özgürlük seçim yapabilmek ve o seçimin sorumluluğunu taşımaktır.
Siber güvenlik sistemleri, ağları ve verileri saldırılardan korumayı amaçlar.
Güçlü bir parola uzun, tahmin edilmesi zor ve her site için farklı olmalıdır.
Parola yöneticisi farklı ve güçlü parolaları güvenle saklamaya yardım eder.
İki adımlı doğrulama parola çalınsa bile hesabı ek bir adımla korur.
Oltalama saldırısı sahte mesajlarla kullanıcının parolasını çalmayı hedefler.
Güvenlik duvarı ağ trafiğini kurallara göre süzerek izinsiz erişimi engeller.
Şifreleme veriyi yalnızca anahtara sahip olanların okuyabileceği hale getirir.
Yazılım güncellemeleri bilinen güvenlik açıklarını kapatır.
Düzenli yedekleme fidye yazılımı saldırısında verilerin kurtarılmasını sağlar.
VPN internet trafiğini şifreli bir tünelden geçirir ama tam anonimlik sağlamaz.
Zararlı yazılım bilgisayara zarar vermek veya veri çalmak için hazırlanır.
Düzenli uyku hafızayı güçlendirir ve dikkati artırır.
Yeterli su içmek vücudun düzgün çalışmasına yardımcı olur.
Düzenli egzersiz kalp sağlığını korur ve stresi azaltır.
Ders çalışırken kısa molalar vermek odaklanmayı korumaya yardım eder.
Aralıklı tekrar bilgilerin uzun süreli hafızada kalmasını kolaylaştırır.
Büyük bir işi küçük adımlara bölmek başlamayı kolaylaştırır.
Dengeli beslenme sebze, meyve, protein ve tam tahıl içerir.
Kitap okumak kelime dağarcığını ve düşünme becerisini geliştirir.
Yatmadan önce ekran kullanımını azaltmak daha rahat uyumaya yardım eder.
İyi bir iletişim karşıdakini dikkatle dinlemekle başlar.
Yeni bir beceri düzenli pratik yaparak gelişir.
Ekip çalışması görev paylaşımı ve açık iletişim ile güçlenir.
Robotik yarışmaları öğrencilere programlama ve ekip çalışması öğretir.
""".strip().split("\n")


# ───────────────────────── Türkçe metin araçları ─────────────────────────
def kucult(s):
    return s.replace("İ", "i").replace("I", "ı").lower()


DURAK = set("""ve veya ile bir bu şu o da de ki mi mı mu mü için gibi daha en çok az ne
neden niye nasıl nedir kim kimdir hangi kaç her ise ama fakat ancak olan olarak olur
ben sen biz siz bana sana benim senin onun peki yani şey şeyi hakkında anlat söyle
açıkla bilgi ver işe yarar iyi hangisi nerede nereden nereye neyi neye misin mısın musun müsün lazım gerek kanka aga abi ya""".split())


def kelimeler(s):
    s = re.sub(r"['’]\w+", "", kucult(s))  # Dünya'nın -> dünya
    return re.findall(r"[a-zçğıöşü0-9]+", s)


def kok(w):
    """İlk 6 harf: Türkçe gibi sondan eklemeli dillerde basit ama iş gören kök."""
    return w[:6]


def kavramlar(s):
    return [kok(w) for w in kelimeler(s) if w not in DURAK and len(w) > 1]


def cumlelere_bol(metin):
    parcalar = re.split(r"(?<=[.!?])\s+|\n+", metin)
    return [p.strip() for p in parcalar if 3 <= len(p.split()) <= 60]


def birim(v):
    n = np.linalg.norm(v)
    return v / n if n else v


class Renk:
    C, Y, S, G, X = "\033[96m", "\033[92m", "\033[93m", "\033[90m", "\033[0m"


# ───────────────────────────── Kalıcı hafıza ─────────────────────────────
class Hafiza:
    def __init__(self, yol=HAFIZA):
        self.yol = yol
        self.veri = {"cumleler": list(TOHUM), "qa": [], "kodlar": {}}
        if os.path.exists(yol):
            try:
                with open(yol, encoding="utf-8") as f:
                    self.veri.update(json.load(f))
            except (OSError, ValueError):
                yedek = f"{yol}.bozuk-{int(time.time())}"
                os.replace(yol, yedek)
                print(f"⚠️  Hafıza okunamadı, {yedek} olarak yedeklendi.")
                self.kaydet()
        else:
            self.kaydet()

    def kaydet(self):
        gecici = self.yol + ".tmp"
        with open(gecici, "w", encoding="utf-8") as f:
            json.dump(self.veri, f, ensure_ascii=False, indent=1)
        os.replace(gecici, self.yol)

    def cumle_ekle(self, yeni):
        mevcut = set(self.veri["cumleler"])
        eklenen = [c for c in dict.fromkeys(yeni) if c not in mevcut]
        self.veri["cumleler"] += eklenen
        return len(eklenen)


# ─────────────────────── Katman 1: anlamsal uzay ─────────────────────────
class AnlamUzayi:
    """Co-occurrence -> PPMI -> TruncatedSVD kelime vektörleri."""

    def egit(self, belgeler):
        tok = [kavramlar(c) for c in belgeler]
        self.sozluk = sorted({w for t in tok for w in t})
        self.ix = {w: i for i, w in enumerate(self.sozluk)}
        n = len(self.sozluk)
        sayim = Counter()
        for t in tok:
            for i, a in enumerate(t):
                for j in range(i + 1, min(i + 6, len(t))):
                    x, y = self.ix[a], self.ix[t[j]]
                    sayim[x, y] += 1 / (j - i)
                    sayim[y, x] += 1 / (j - i)
        df = Counter(w for t in tok for w in set(t))
        self.idf = {w: math.log((1 + len(tok)) / (1 + d)) + 1 for w, d in df.items()}
        self.vek = np.zeros((n, 50))
        if n > 2 and sayim:
            r, c = zip(*sayim)
            M = csr_matrix((list(sayim.values()), (r, c)), shape=(n, n))
            toplam = M.sum()
            satir = np.asarray(M.sum(1)).ravel()
            M = M.tocoo()
            pmi = np.log(M.data * toplam / (satir[M.row] * satir[M.col]))
            P = csr_matrix((np.maximum(pmi, 0), (M.row, M.col)), shape=(n, n))
            k = min(50, n - 1)
            V = TruncatedSVD(n_components=k, random_state=42).fit_transform(P)
            norm = np.linalg.norm(V, axis=1, keepdims=True)
            self.vek[:, :k] = V / np.where(norm == 0, 1, norm)

    def vektor(self, kavram_listesi):
        v = np.zeros(50)
        for w in kavram_listesi:
            if w in self.ix:
                v += self.idf[w] * self.vek[self.ix[w]]
        return birim(v)

    def yakinlar(self, w, k=6):
        if w not in self.ix:
            return []
        s = self.vek @ self.vek[self.ix[w]]
        return [(self.sozluk[i], float(s[i])) for i in np.argsort(-s)
                if self.sozluk[i] != w and s[i] > 0.1][:k]


# ─────────────────────── Katman 2: bilgi grafiği ─────────────────────────
class BilgiGrafi:
    def egit(self, cumleler, idf):
        self.idf = idf
        self.uclu = []
        self.kavram_cumle = defaultdict(set)
        self.cumle_kavram = []
        self.yuzey = {}
        for i, c in enumerate(cumleler):
            self.uclu.append(self.uclu_cikar(c))
            ks = set(kavramlar(c))
            self.cumle_kavram.append(ks)
            for k in ks:
                self.kavram_cumle[k].add(i)
            for w in kelimeler(c):
                k = kok(w)
                if k not in self.yuzey or len(w) < len(self.yuzey[k]):
                    self.yuzey[k] = w

    @staticmethod
    def uclu_cikar(c):
        """Türkçe SOV sezgisi: özne başta, yüklem sonda, detay ortada."""
        s = c.rstrip(".!?").split()
        n = 1
        for i, w in enumerate(s[:5]):
            if kucult(w) == "ise" and i:
                n = i
                break
        else:
            if len(s) > 3 and s[0][:1].isupper() and s[1][:1].isupper():
                n = 2
            elif len(s) > 3 and kucult(s[0]) in {"güçlü", "düzenli", "yeni", "iyi", "büyük",
                                                 "iki", "bilimsel", "yeterli", "dengeli"}:
                n = 3 if kucult(s[1]) in {"bir", "adımlı"} else 2
        ozne = " ".join(s[:n]).strip(",")
        return ozne, s[-1], " ".join(s[n:-1])

    def yay(self, baslangic, ilk_skor):
        """2 adımlı gezinme: soru -> cümle -> ortak kavram -> yeni cümle."""
        hop1 = heapq.nlargest(8, range(len(ilk_skor)), key=ilk_skor.__getitem__)
        bonus, kopru = defaultdict(float), {}
        for i in hop1:
            if ilk_skor[i] <= 0.05:
                continue
            for k in self.cumle_kavram[i] - set(baslangic):
                komsu = self.kavram_cumle[k]
                if not 2 <= len(komsu) <= 8:  # çok genel kavramlardan geçme
                    continue
                for j in komsu - {i}:
                    b = ilk_skor[i] * self.idf.get(k, 1) / len(komsu)
                    if b > bonus[j]:
                        bonus[j], kopru[j] = b, (i, k)
        return bonus, kopru

    def ciz(self, w):
        k = kok(w)
        ids = sorted(self.kavram_cumle.get(k, []))
        if not ids:
            return "  (grafta bu kavram yok)"
        satir = [f"  ◉ {kucult(w)}"]
        for i in ids[:8]:
            o, y, d = self.uclu[i]
            satir.append(f"  ├── [{o}] ──({y})──▶ {d[:60]}")
        komsu = Counter(x for i in ids for x in self.cumle_kavram[i] if x != k)
        satir.append("  └── 2. adım bağlantıları:")
        dis = {x: len(self.kavram_cumle[x] - set(ids)) for x in komsu}
        for x in heapq.nlargest(8, (x for x in dis if dis[x]), key=dis.get):
            diger = dis[x]
            satir.append(f"        • {self.yuzey.get(x, x)}  (+{diger} cümle)")
        return "\n".join(satir)


# ─────────────────────────── Bilgi motoru ────────────────────────────────
class KankaAI:
    BAGLAC = ("Bununla birlikte,", "Ayrıca şu da önemli:")

    def __init__(self, hafiza):
        self.h = hafiza
        self.gecmis = deque(maxlen=5)
        self.butce = 3.5
        self.niyet = NiyetAnalizoru()
        self.kod = KodSentezleyici()
        self.mantik = MantikMotoru(hafiza)
        self.son_kod = None
        self.algi = AlgiMotoru(self)
        self.akil = AkilYurutucu(self)
        self.karsi = KarsilastirmaMotoru(self)
        self.konu = None
        self.egit()

    def egit(self):
        self.cumleler = list(self.h.veri["cumleler"])
        sorular = [q for q, _ in self.h.veri["qa"]]
        cevaplar = [a for _, a in self.h.veri["qa"]]
        belgeler = self.cumleler + [f"{q} {a}" for q, a in zip(sorular, cevaplar)]
        self.uzay = AnlamUzayi()
        self.uzay.egit(belgeler)
        self.graf = BilgiGrafi()
        self.graf.egit(self.cumleler, self.uzay.idf)
        self.cvek = np.array([self.uzay.vektor(kavramlar(c)) for c in self.cumleler])
        self.cikarim = CikarimMotoru()
        self.cikarim.egit(belgeler + self.h.veri.get("kurallar", []))
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     preprocessor=kucult, sublinear_tf=True)
        self.X = self.tfidf.fit_transform(self.cumleler + sorular)

    TEPKI = {
        "selam": ["Selam kanka! Bugün neye bakıyoruz?",
                  "Aleykümselam kanka, buradayım. Ne var ne yok?"],
        "hal": ["İyiyim kanka, fanlar sakin, keyif yerinde. Sen nasılsın?",
                "Bomba gibiyim kanka. Sende durumlar ne?"],
        "tesekkur": ["Rica ederim kanka, ne demek!", "Eyvallah kanka, her zaman."],
        "veda": ["Görüşürüz kanka, kendine iyi bak!"],
        "espri": ["Haha iyiydi kanka. Benim espri modülü hâlâ beta, sen devam et.",
                  "Güldüm sayılır kanka, işlemcim kıkırdadı."],
        "teknik": ["\"{k}\" teknik bir mevzuya benziyor ama detayı bende yok kanka. "
                   "Hata mesajını ya da ne yapmaya çalıştığını yazsana."],
        "soru": ["\"{k}\" hakkında elimde bilgi yok kanka, uydurmak istemem. "
                 "Sen ne biliyorsun, biraz anlatsana?",
                 "Şu an \"{k}\" mevzusunun detayları RAM'de yok ama kulağa ilginç "
                 "geliyor kanka, biraz açsana?"],
        "ifade": ["\"{k}\" diyorsun ha. Biraz daha anlat kanka, dinliyorum.",
                  "Anladım kanka, \"{k}\" tarafında olay ne?"],
    }
    TONLAR = (
        ("veda", r"\b(görüşürüz|hoşça kal|bay bay|iyi geceler)\b"),
        ("tesekkur", r"\b(teşekkür\w*|sağ ?ol|eyvallah)\b"),
        ("hal", r"\b(nasılsın|naber|ne haber|nasıl gidiyor|keyifler)\b"),
        ("selam", r"^(selam\w*|merhaba\w*|hey|sa|günaydın|iyi akşamlar)\b"),
        ("espri", r"\b(haha\w*|hehe\w*|lol|şaka|espri|fıkra)\b"),
        ("teknik", r"\b(kod|hata|bug|python|program\w*|sunucu|derle\w*|terminal|script)\b"),
    )

    def ton(self, soru):
        t = " ".join(kelimeler(soru))
        for ad, desen in self.TONLAR:
            if re.search(desen, t):
                return ad
        if "?" in soru or re.search(r"\b(ne|nedir|nasıl|neden|niye|kim|kaç|hangi|mi|mı|mu|mü)\b", t):
            return "soru"
        return "ifade"

    def benzer_yazim(self, w):
        """Bilinmeyen kelimenin SVD vektörü yoktur; yazımı en yakın bilinen kökü ara."""
        def uclu(x):
            x = f" {x} "
            return {x[i:i + 3] for i in range(len(x) - 2)}
        a = uclu(kok(w))
        skor, aday = max(((2 * len(a & uclu(v)) / (len(a) + len(uclu(v))), v)
                          for v in self.uzay.sozluk), default=(0, None))
        return aday if skor >= 0.6 else None

    def dikkat(self, soru):
        """Her kelimeye IDF x pozisyon ağırlığı; baştaki konu kelimesi daha ağır."""
        kel = [w for w in kelimeler(soru) if w not in DURAK and len(w) > 1]
        agirlik, bilinmeyen, tahmin = {}, [], {}
        for i, w in enumerate(kel):
            k = kok(w)
            k = next((k[:n] for n in range(len(k), 3, -1) if k[:n] in self.uzay.ix), k)
            if k not in self.uzay.ix:
                bilinmeyen.append(w)
                yakin = self.benzer_yazim(w)
                if not yakin:
                    continue
                tahmin[w] = yakin
                k, carpan = yakin, 0.6
            else:
                carpan = 1.0
            a = carpan * self.uzay.idf[k] * (1 + 0.5 * (1 - i / len(kel)))
            agirlik[k] = max(a, agirlik.get(k, 0))
        return agirlik, bilinmeyen, tahmin

    def tepki(self, ton, anahtar):
        secenek = [t.format(k=anahtar) for t in self.TEPKI[ton]]
        yeni = [t for t in secenek if t != getattr(self, "son_tepki", None)]
        self.son_tepki = random.choice(yeni or secenek)
        return self.son_tepki

    def sentezle(self, agirlik, ilk):
        """Kritik kelimelerle en alakalı 1-2 cümleyi bozmadan birleştirir."""
        tohum = dict(agirlik)
        for k, a in agirlik.items():
            for komsu, benzerlik in self.uzay.yakinlar(k, 3):
                if benzerlik >= 0.55:
                    tohum.setdefault(komsu, a * benzerlik * 0.5)

        def dikkat_puani(i):
            ks = self.graf.cumle_kavram[i]
            return sum(a for k, a in tohum.items() if k in ks) / sum(agirlik.values())

        ids = [i for i in range(len(self.cumleler)) if dikkat_puani(i) > 0]
        if not ids:
            return None
        havuz = heapq.nlargest(16, ids, key=lambda i: dikkat_puani(i) + ilk[i])
        a = havuz[0]
        if len(havuz) > 1 and dikkat_puani(havuz[1]) >= 0.6 * dikkat_puani(a):
            return (f"{self.cumleler[a]} {random.choice(self.BAGLAC)} {self.cumleler[havuz[1]]}",
                    "kelime sentezi", len(havuz))
        return (f"Tam karşılığı yok ama en yakın ipucum şu kanka: {self.cumleler[a]}",
                "mantıksal çıkarım", 1)

    SOHBET = set("aga kanka abi ya şimdi bak bi bir dinle yok evet hayır tamam tamamdır aynen peki "
                 "olur ok okey doğru ha he hı valla vallahi ne kadar naziksin harikasın iyisin "
                 "güzel süper sağol boşver neyse öyle işte".split())

    ZAMIRLER = set("ben bende benden bana beni benim sen sende senden sana seni senin biz bizde "
                   "bize siz sizde size o onu ona onda onun bu bunu buna bunda bunun şu şunu "
                   "şuna kendi kendim kendin".split())
    BELIRSIZ_GIRDI = ("ne", "e", "ee", "eee", "hı", "ha", "ne alaka", "ne alaka ya", "anlamadım",
                      "nasıl yani", "ne diyorsun", "bende", "ben", "sen")
    TOPARLA = ["Konuyu tam yakalayamadım kanka, neyden bahsediyoruz?",
               "Başka ne var ne yok?",
               "Orada koptum kanka. Bir cümleyle yeniden anlatsana.",
               "Sıfırdan alalım: aklında ne var?"]
    devam = onceki_devam = False
    son_toparlama = None

    def toparla(self):
        """Eski konuyu bırakır, öncekinden farklı bir tepki verir."""
        self.konu, self.devam = None, True
        self.gecmis.clear()
        self.son_toparlama = random.choice([x for x in self.TOPARLA if x != self.son_toparlama])
        return self.son_toparlama

    def sohbet_devami(self, mesaj):
        w = set(kelimeler(mesaj))
        if self.onceki_devam or " ".join(kelimeler(mesaj)) in self.BELIRSIZ_GIRDI:
            return self.toparla()
        self.devam = True
        konu = f"\"{self.konu}\" konusu" if self.konu else "bu mevzu"
        if w & {"naziksin", "harikasın", "iyisin", "güzel", "süper"}:
            return "Eyvallah kanka, sen öyle deyince fanlar bile mutlu."
        if w & {"yok", "hayır", "boşver", "neyse"}:
            return f"Peki kanka. {konu[0].upper() + konu[1:]} kapansın mı, aklında başka bir şey mi var?"
        if w & {"bak", "dinle"}:
            return "Dinliyorum kanka, anlat."
        if w & {"tamam", "tamamdır", "aynen", "evet", "olur", "ok", "okey", "doğru"}:
            return f"Anlaştık. {konu[0].upper() + konu[1:]} üzerinden devam edelim mi?"
        return f"Seni takip ediyorum kanka. {konu[0].upper() + konu[1:]} hakkında biraz daha açar mısın?"

    def yalniz_sohbet(self, mesaj):
        w = kelimeler(mesaj)
        belirsiz = " ".join(w) in self.BELIRSIZ_GIRDI
        return (bool(w) and (belirsiz or (set(w) <= self.SOHBET and "?" not in mesaj))
                and not any(kelimeler(q) == w for q, _ in self.h.veri["qa"]))

    def cevapla(self, soru, ilerleme=lambda *a: None):
        """Arama sonucunu süzer: eşleşme zayıfsa ansiklopediden cümle sızdırmaz."""
        metin, b = self._ara(soru, ilerleme)
        zayif = b["tur"] != "öğretilmiş cevap" and (
            b["guven"] < 0.5 or (b["tur"] == "mantıksal çıkarım" and b["guven"] < 0.6))
        if zayif:
            return self.sohbet_devami(soru), dict(b, tur="sohbet devamı")
        konu = [w for w in kelimeler(soru) if w not in DURAK and len(w) > 2
                and w not in self.SOHBET and w not in self.ZAMIRLER
                and not AlgiMotoru.kufur_mu(w)]
        if konu:
            self.konu = max(konu, key=len)
        if self.akil.acik and b["tur"] in ("doğrudan bilgi", "graf bağlantısı", "kelime sentezi"):
            iz = self.akil.dusun(soru)
            if iz:
                metin = f"\n{iz}💡 Bulduğum: {metin}"
        return metin, b

    def kod_kaydet(self, anahtar):
        if not self.son_kod:
            return "Önce bir kod üretmem lazım kanka."
        kodlar, ad, i = self.h.veri["kodlar"], anahtar, 2
        while ad in kodlar and kodlar[ad] != self.son_kod:
            ad, i = f"{anahtar}-{i}", i + 1
        kodlar[ad] = self.son_kod
        self.h.kaydet()
        return f"💾 Kaydedildi: /kod {ad}"

    def kod_yaniti(self, istek):
        sonuc = self.kod.uret(istek)
        if not sonuc:
            return f"Bu tür kodu henüz üretemiyorum kanka. Yapabildiklerim: {self.kod.DESTEK}."
        self.son_kod, aciklama = sonuc
        yanit = f"\n{self.son_kod}\n\n💡 {aciklama}"
        if "kaydet" in kucult(istek) and "json" not in kucult(istek):
            ad = next((k for k in kelimeler(istek) if k in (
                "asal", "tek", "çift", "şifre", "tahmin", "kronometre", "fibonacci",
                "faktöriyel", "port")), "uretilen")
            yanit += "\n" + self.kod_kaydet(ad)
        else:
            yanit += "\n(Saklamak için: /kaydet anahtar)"
        return yanit

    # ── ilk tarama ──
    def ortusme(self, q, ks):
        payda = sum(self.uzay.idf.get(k, 3) for k in q)
        return sum(self.uzay.idf.get(k, 3) for k in q & ks) / payda if payda else 0

    def _ara(self, soru, ilerleme=lambda *a: None):
        basla = time.perf_counter()
        # Sorudaki ekli kelimeyi bilinen köke bağla: uykumu -> uyku
        q = {next((k[:n] for n in range(len(k), 3, -1) if k[:n] in self.uzay.ix), k)
             for k in kavramlar(soru)}
        kel = kelimeler(soru)
        takip = bool(self.gecmis) and (not q or bool(
            {"peki", "onun", "bunun", "ona", "buna", "onu", "bunu"} & set(kel)))
        baglam = set().union(*self.gecmis) if self.gecmis else set()
        arama = q | (self.gecmis[-1] if takip else set())
        ilerleme("🔍 Kavram uzayı taranıyor...")

        qv = self.uzay.vektor(sorted(arama))
        qx = self.tfidf.transform([" ".join(kel) or soru])
        harf = (self.X @ qx.T).toarray().ravel()
        n = len(self.cumleler)

        # Öğretilmiş soru-cevap yakın eşleşirse aynen döndür.
        for i, (s, c) in enumerate(self.h.veri["qa"]):
            sk = set(kavramlar(s))
            ortak = len(q & sk) / len(q | sk) if q | sk else 0
            if kelimeler(s) == kel or (ortak >= 0.6 and harf[n + i] > 0.5):
                self.gecmis.append(q)
                return c, {"tur": "öğretilmiş cevap", "aday": 1,
                           "guven": 1.0, "sure": time.perf_counter() - basla}

        anlam = self.cvek @ qv
        kelime = np.array([self.ortusme(arama, ks) for ks in self.graf.cumle_kavram])
        ilk = 0.5 * kelime + 0.3 * harf[:n] + 0.2 * np.maximum(anlam, 0)

        # v5: her soruya bir karşılık var.
        ton = self.ton(soru)
        agirlik, bilinmeyen, tahmin = self.dikkat(soru)
        guclu = n and (kelime.max() >= 0.65 or harf[:n].max() >= 0.55) and not bilinmeyen

        def bitir_bos():
            return ("Tam anlayamadım kanka, neyi merak ediyorsun? Bir iki kelime daha yaz.",
                    {"tur": "sohbet tepkisi", "aday": 1, "guven": 0.0,
                     "sure": time.perf_counter() - basla})

        def bitir(metin, tur, aday):
            self.gecmis.append(q or baglam)
            return metin, {"tur": tur, "aday": aday,
                           "guven": min(float(ilk.max()), 1.0) if n else 0,
                           "sure": time.perf_counter() - basla}

        if not agirlik and not bilinmeyen and not takip and ton in ("soru", "ifade"):
            return bitir_bos()

        if ton in ("selam", "hal", "tesekkur", "veda") and not guclu:
            return bitir(self.tepki(ton, ""), "sohbet tepkisi", len(self.TEPKI[ton]))

        if not guclu and not (takip and not bilinmeyen):
            sonuc = self.sentezle(agirlik, ilk) if agirlik else None
            if sonuc:
                metin, tur, aday = sonuc
                if bilinmeyen:
                    tur = "mantıksal çıkarım"
                    not_ = ", ".join(f"\"{w}\"≈\"{self.graf.yuzey.get(tahmin[w], tahmin[w])}\""
                                     if w in tahmin else f"\"{w}\"" for w in bilinmeyen)
                    metin = f"(Tam bilmediğim: {not_}) {metin}"
                return bitir(metin, tur, aday)
            anahtar = next((x for x in bilinmeyen + kel
                            if not AlgiMotoru.kufur_mu(x) and x not in AlgiMotoru.UNLEM), "bu")
            tur = "sohbet tepkisi" if ton in ("espri", "ifade") else "mantıksal çıkarım"
            return bitir(self.tepki(ton if ton in self.TEPKI else "soru", anahtar),
                         tur, len(self.TEPKI.get(ton, self.TEPKI["soru"])))

        ilerleme("🕸️  Bilgi grafiği bağlanıyor...")
        bonus, kopru = self.graf.yay(arama, ilk)
        toplam = ilk.copy()
        for j, b in bonus.items():
            toplam[j] += 0.15 * min(b, 1)
        havuz = heapq.nlargest(20, range(n), key=toplam.__getitem__)
        en_iyi = toplam[havuz[0]]
        ilgili = {i for i in havuz if ilk[i] >= 0.6 * ilk.max()}

        adaylar = {}  # metin -> (puan, tür)

        def puanla(metin, kaynak, tur, ek=0.0):
            if metin in adaylar:
                return
            ks = set(kavramlar(metin))
            w = kelimeler(metin)
            tekrar = 1 - len(set(w)) / max(len(w), 1)
            anlamsal = float(self.uzay.vektor(sorted(ks)) @ qv)
            ilgi = sum(toplam[i] for i in kaynak) / len(kaynak)
            baglam_p = len(ks & baglam) / max(len(ks), 1) if takip else 0
            zayif = sum(1 for i in kaynak if i not in ilgili and i not in kopru)
            p = (0.35 * self.ortusme(arama, ks) + 0.25 * max(anlamsal, 0)
                 + 0.40 * ilgi / max(en_iyi, 1e-9) - 0.8 * tekrar
                 + 0.1 * baglam_p - 0.25 * zayif - 0.012 * max(len(w) - 25, 0) + ek)
            adaylar[metin] = (p, tur)

        # Aday grubu 1: tek cümleler ve grafla bağlanan çiftler.
        for i in havuz:
            # "X nedir" sorusunda X ile başlayan tanım cümlesi öne geçsin.
            tanim = {"nedir", "ne", "kimdir"} & set(kel) and kavramlar(self.cumleler[i])[:1] == kavramlar(soru)[:1]
            puanla(self.cumleler[i], [i], "doğrudan bilgi", 0.08 + (0.25 if tanim else 0))
        for a in havuz[:12]:
            for b in havuz:
                if a == b:
                    continue
                ortak = self.graf.cumle_kavram[a] & self.graf.cumle_kavram[b]
                # İkinci cümle ya soruyla ilgili ya da ilk cümleye graftan bağlı olmalı.
                bagli = ortak and (b in ilgili or kopru.get(b, (None,))[0] == a)
                for bag in self.BAGLAC:
                    ikinci = self.cumleler[b]
                    puanla(f"{self.cumleler[a]} {bag} {ikinci}", [a, b],
                           "graf bağlantısı", 0.1 * (b in ilgili) if bagli else -1.0)

        metin, (puan, tur) = max(adaylar.items(), key=lambda x: x[1][0])
        self.gecmis.append(q or baglam)
        return metin, {"tur": tur, "aday": len(adaylar),
                       "guven": min(float(ilk.max()), 1.0),
                       "sure": time.perf_counter() - basla}


# ─────────────────────── Matematik ve tarih/saat ─────────────────────────
class Araclar:
    OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow,
           ast.USub: operator.neg, ast.UAdd: operator.pos}
    GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]

    @classmethod
    def hesapla_agac(cls, d):
        if isinstance(d, ast.Constant) and type(d.value) in (int, float):
            return d.value
        if isinstance(d, ast.UnaryOp) and type(d.op) in cls.OPS:
            return cls.OPS[type(d.op)](cls.hesapla_agac(d.operand))
        if isinstance(d, ast.BinOp) and type(d.op) in cls.OPS:
            a, b = cls.hesapla_agac(d.left), cls.hesapla_agac(d.right)
            if isinstance(d.op, ast.Pow) and (abs(b) > 1000 or abs(a) > 1e6):
                raise OverflowError
            r = cls.OPS[type(d.op)](a, b)
            if isinstance(r, complex) or abs(r) > 1e300:
                raise OverflowError
            return r
        if (isinstance(d, ast.Call) and getattr(d.func, "id", "") == "sqrt"
                and len(d.args) == 1):
            return math.sqrt(cls.hesapla_agac(d.args[0]))
        raise ValueError

    @classmethod
    def matematik(cls, s):
        t = kucult(s).strip().rstrip("?=. ")
        t = re.sub(r"(\d),(\d)", r"\1.\2", t)
        t = re.sub(r"['’]\w+", "", t)
        sayi = r"(\d+(?:\.\d+)?)"
        t = re.sub(rf"yüzde\s*{sayi}\s+{sayi}", r"(\2*\1/100)", t)
        t = re.sub(rf"{sayi}\s+yüzde\s*{sayi}", r"(\1*\2/100)", t)
        t = re.sub(rf"(?:karekök|kök)\s*{sayi}", r"sqrt(\1)", t)
        t = re.sub(rf"{sayi}\s*(?:in|ın|un|ün)?\s*karekökü", r"sqrt(\1)", t)
        for eski, yeni in (("artı", "+"), ("eksi", "-"), ("çarpı", "*"), ("bölü", "/"),
                           ("üzeri", "**"), ("üssü", "**"), ("^", "**"), ("×", "*"), ("÷", "/")):
            t = t.replace(eski, yeni)
        t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", t)
        t = re.sub(r"\b(kaç|eder|yapar|hesapla|nedir|sonucu|işleminin|işlemi)\b", "", t).strip()
        if not re.fullmatch(r"(?:sqrt|[\d\s+\-*/().%])+", t) or not re.search(r"[+\-*/%]|sqrt", t):
            return None
        if len(t) > 200:
            return "İşlem çok uzun kanka."
        try:
            r = cls.hesapla_agac(ast.parse(t, mode="eval").body)
            if isinstance(r, float):
                r = int(r) if r.is_integer() and abs(r) < 1e15 else round(r, 10)
            return f"🧮 Sonuç: {r}"
        except ZeroDivisionError:
            return "Sıfıra bölme tanımsız kanka."
        except (OverflowError, ValueError, SyntaxError, TypeError, RecursionError):
            return "Bu işlemi hesaplayamadım (hatalı ya da aşırı büyük)."

    @classmethod
    def tarih(cls, s):
        t = " ".join(kelimeler(s))
        simdi = dt.datetime.now()

        def yaz(d):
            return f"{d:%d.%m.%Y}, {cls.GUNLER[d.weekday()]}"

        m = re.search(r"\b(\d{1,5}) gün (sonra|önce)\b", t)
        if m and re.search(r"tarih|hangi gün|günlerden", t):
            fark = dt.timedelta(days=int(m[1]))
            return f"📅 {yaz(simdi + fark if m[2] == 'sonra' else simdi - fark)}"
        if re.search(r"\bsaat (şu an )?kaç\b|\bşu an saat\b", t):
            return f"🕒 Saat {simdi:%H:%M}"
        for ad, fark in (("yarın", 1), ("dün", -1), ("bugün", 0)):
            if re.search(rf"\b{ad}\b.*\b(günlerden|tarih\w*|hangi gün|ayın kaçı)", t):
                return f"📅 {ad.capitalize()}: {yaz(simdi + dt.timedelta(days=fark))}"
        if re.fullmatch(r"(tarih ne|tarih nedir|günlerden ne|ayın kaçı)", t):
            return f"📅 {yaz(simdi)}"
        return None


# ───────────────────────── v6: Niyet analizörü ───────────────────────────
class NiyetAnalizoru:
    AGIR = re.compile(r"\b(salak\w*|aptal\w*|gerizekalı\w*|ahmak\w*|dangalak\w*|amk|aq|"
                      r"siktir\w*|kapa çeneni|sus lan)\b")
    # Bu kelimeler ancak kısa ve sataşma tonundaki mesajda argo sayılır.
    BELIRSIZ = {"git", "mal", "oha", "yuh", "lan", "ulan", "saçma", "saçmalama", "çüş", "sus"}
    DOLGU = set("lan ulan ya be sen ne kanka aga abi hadi mi mı misin mısın bas ordan "
                "oradan işine başımdan artık bi bir şey şu git mal oha yuh yok daha".split())
    KOD = re.compile(
        r"\b(kod\w*|fonksiyon\w*|program\w*|script\w*|oyunu?|üretici\w*|makine\w*|"
        r"kronometre\w*|tarayıcı\w*)\b.*\b(yaz|yap|oluştur|üret|hazırla|ver)(ın|sana|ar|ur|ir|abilir|ıver)?\b"
        r"|\b(yaz|yap|oluştur|üret)(sana|ar|ur|ir)?\b.*\bkod\w*\b"
        r"|\b(asal|fibonacci|faktöriyel|sıralama|arama|şifre|json|dosya)\b.*\bkodu\b")

    def siniflandir(self, metin, mantik):
        t = " ".join(kelimeler(metin))
        w = t.split()
        if self.AGIR.search(t) or (
                w and len(w) <= 4 and set(w) & self.BELIRSIZ and set(w) <= self.DOLGU | self.BELIRSIZ):
            return "SATASMA_ARGO"
        if self.KOD.search(t):
            return "KOD_URET"
        if mantik.ilgili_mi(metin):
            return "MANTIK_OGREN_VE_SOR"
        return "BILGI_VE_SOHBET"


ATISMA = [
    "Ooo kanka, sigortalar mı attı? Ben sakinim, işlemcim de serin. Derdin ne, onu söyle.",
    "Bunu duymamış gibi yapıyorum kanka, RAM'e de yazmadım. Hadi asıl meseleye gelelim.",
    "Laf sokma modülün gayet iyi çalışıyor. Şimdi o enerjiyi bir soruya harcayalım mı?",
    "Kanka ben terminaldeyim, gidecek yerim yok. Buradayım, anlat bakalım.",
    "Eyvallah, not ettim: moral puanım eksi bir. Yine de yardım ederim, sor.",
]


# ───────────────────────── v6: Kod sentezleyici ──────────────────────────
class KodSentezleyici:
    DESTEK = ("tek/çift/asal sayılar, dosya okuma/yazma/satır sayma/kelime arama, JSON, "
              "şifre üretici, sayı tahmin oyunu, hesap makinesi, kronometre, port tarayıcı "
              "simülasyonu, sıralama, ikili arama, sözlük filtreleme, faktöriyel, fibonacci")

    def uret(self, istek):
        """(kod, açıklama) ya da tanımadığı istek için None döndürür."""
        t = kucult(istek)
        dosyalar = re.findall(r"[\w\-]+\.(?:txt|json|csv|log|md|py)\b", istek)
        temiz = t
        for d in dosyalar:
            temiz = temiz.replace(kucult(d), " ")
        temiz = re.sub(r"['’]\w+", "", temiz)
        sayilar = [int(x) for x in re.findall(r"(?<![\w.])-?\d{1,9}(?![\w])", temiz)]

        def var(desen):
            return re.search(desen, t) is not None

        dosya = dosyalar[0] if dosyalar else None
        if var(r"port"):
            return self.port(sayilar)
        if var(r"şifre|parola"):
            return self.sifre(sayilar)
        if var(r"tahmin"):
            return self.tahmin(sayilar)
        if var(r"hesap makine"):
            return self.hesap()
        if var(r"kronometre"):
            return self.kronometre()
        if var(r"faktöriyel"):
            return self.faktoriyel(sayilar)
        if var(r"fibonac"):
            return self.fibonacci(sayilar)
        if var(r"ikili arama|binary"):
            return self.ikili(sayilar)
        if var(r"sözlü[kğ]"):
            return self.sozluk(sayilar)
        if var(r"sırala"):
            return self.sirala(sayilar, var(r"azalan|büyükten"), var(r"kabarcık|bubble"))
        if var(r"json"):
            return self.json_kod(dosya or "veri.json", var(r"yaz(an|ma|dır)|dosyasına|kaydet|ekle"))
        if var(r"asal|\btek\b|çift"):
            return self.sayilar_kod(t, sayilar)
        if var(r"dosya|satır|\.txt|\.log"):
            d = dosya or "veri.txt"
            if var(r"satır"):
                return self.satir(d)
            if var(r"ara|bul"):
                m = re.search(r"[\"“'‘]([^\"”'’]+)[\"”'’](?!\w)", istek)
                return self.ara(d, m[1] if m else None)
            if var(r"yazma|yazan|yazdıran|dosyaya|ekle"):
                return self.yaz(d)
            return self.oku(d)
        return None

    def sayilar_kod(self, t, s):
        alt, ust = sorted(s[:2]) if len(s) >= 2 else (1, s[0] if s else 100)
        alt, ust = min(alt, ust), max(alt, ust)
        if "asal" in t:
            ad, kosul = "asal", "n > 1 and all(n % b for b in range(2, int(n**0.5) + 1))"
        elif "çift" in t:
            ad, kosul = "cift", "n % 2 == 0"
        else:
            ad, kosul = "tek", "n % 2 != 0"
        son = [f'print("{ad.title()} sayılar:", sonuc)']
        if re.search(r"topla", t):
            son = ['print("Toplam:", sum(sonuc))']
        elif re.search(r"\bsay(an|ısını|sın)\b|kaç tane", t):
            son = ['print("Adet:", len(sonuc))']
        kod = f"""def uygun_mu(n):
    return {kosul}


sonuc = [n for n in range({alt}, {ust} + 1) if uygun_mu(n)]
{son[0]}"""
        return kod, f"{alt} ile {ust} arasındaki (ikisi de dahil) {ad.replace('cift', 'çift')} sayıları işler."

    def port(self, s):
        alt, ust = sorted(s[:2]) if len(s) >= 2 else (1, 1024)
        return f"""import random

# SİMÜLASYON: ağa bağlanmaz, sonuçlar rastgeledir.
BILINEN = {{22: "SSH", 80: "HTTP", 443: "HTTPS"}}

for port in range({max(alt, 1)}, {min(ust, 65535)} + 1):
    if random.random() < (0.5 if port in BILINEN else 0.01):
        print(f"[SİMÜLASYON] {{port}} açık ({{BILINEN.get(port, 'bilinmiyor')}})")""", \
            "Port taramasının mantığını gösteren sahte tarama; hiçbir cihaza bağlanmaz."

    def sifre(self, s):
        n = min(max(s[0] if s else 16, 4), 128)
        return f"""import secrets
import string

HARFLER = [string.ascii_lowercase, string.ascii_uppercase, string.digits, "!@#$%&*?-_"]


def sifre_uret(uzunluk={n}):
    karakterler = [secrets.choice(grup) for grup in HARFLER]
    karakterler += [secrets.choice("".join(HARFLER)) for _ in range(uzunluk - len(karakterler))]
    secrets.SystemRandom().shuffle(karakterler)
    return "".join(karakterler)


print(sifre_uret())""", f"{n} karakterlik, her gruptan en az bir karakter içeren güvenli şifre üretir."

    def tahmin(self, s):
        alt, ust = sorted(s[:2]) if len(s) >= 2 else (1, s[0] if s else 100)
        alt, ust = min(alt, ust), max(alt, ust)
        return f"""import random

hedef = random.randint({alt}, {ust})
deneme = 0
while True:
    try:
        tahmin = int(input("{alt}-{ust} arası tahminin: "))
    except ValueError:
        print("Sayı gir kanka.")
        continue
    deneme += 1
    if tahmin == hedef:
        print(f"Bildin! {{deneme}} denemede.")
        break
    print("Daha büyük" if tahmin < hedef else "Daha küçük")""", f"{alt}-{ust} arasında tutulan sayıyı tahmin oyunu."

    def hesap(self):
        return """import operator

ISLEMLER = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}

while True:
    satir = input("İşlem (örn: 3 * 4, çıkış: q): ").strip()
    if satir == "q":
        break
    try:
        a, op, b = satir.split()
        print(ISLEMLER[op](float(a), float(b)))
    except ZeroDivisionError:
        print("Sıfıra bölünmez.")
    except (ValueError, KeyError):
        print("Biçim: sayı boşluk işlem boşluk sayı")""", "Dört işlem yapan, eval kullanmayan hesap makinesi."

    def kronometre(self):
        return """import time

input("Başlatmak için Enter...")
basla = time.perf_counter()
input("Durdurmak için Enter...")
print(f"Geçen süre: {time.perf_counter() - basla:.2f} saniye")""", "Enter ile başlayıp duran kronometre."

    def faktoriyel(self, s):
        n = min(abs(s[0]) if s else 10, 1000)
        return f"""def faktoriyel(n):
    sonuc = 1
    for i in range(2, n + 1):
        sonuc *= i
    return sonuc


print(faktoriyel({n}))""", f"{n}! değerini döngüyle hesaplar."

    def fibonacci(self, s):
        n = min(abs(s[0]) if s else 10, 1000)
        return f"""def fibonacci(adet):
    a, b = 0, 1
    for _ in range(adet):
        yield a
        a, b = b, a + b


print(list(fibonacci({n})))""", f"İlk {n} Fibonacci sayısını listeler (0'dan başlar)."

    def sirala(self, s, azalan, kabarcik):
        liste = s if len(s) > 1 else [42, 7, 19, 3, 88, 1]
        if kabarcik:
            kod = f"""def sirala(liste):
    a = list(liste)
    for tur in range(len(a) - 1):
        for i in range(len(a) - 1 - tur):
            if a[i] {'<' if azalan else '>'} a[i + 1]:
                a[i], a[i + 1] = a[i + 1], a[i]
    return a


print(sirala({liste}))"""
        else:
            kod = f"print(sorted({liste}, reverse={azalan}))"
        return kod, f"Listeyi {'büyükten küçüğe' if azalan else 'küçükten büyüğe'} sıralar."

    def ikili(self, s):
        # Kural: tek sayı verilirse aranan odur; çok sayı varsa sonuncusu aranır.
        liste = sorted(s[:-1]) if len(s) > 2 else [2, 5, 8, 12, 16, 23, 38]
        hedef = s[-1] if s else 23
        return f"""def ikili_ara(liste, hedef):
    sol, sag = 0, len(liste) - 1
    while sol <= sag:
        orta = (sol + sag) // 2
        if liste[orta] == hedef:
            return orta
        if liste[orta] < hedef:
            sol = orta + 1
        else:
            sag = orta - 1
    return -1


print(ikili_ara({liste}, {hedef}))""", f"Sıralı listede {hedef} değerinin indeksini bulur, yoksa -1."

    def sozluk(self, s):
        esik = s[0] if s else 50
        return f"""notlar = {{"Ali": 45, "Ayşe": 82, "Mert": 67, "Zeynep": 91}}

gecenler = {{ad: puan for ad, puan in notlar.items() if puan >= {esik}}}
print(gecenler)""", f"Değeri {esik} ve üstü olan kayıtları süzer."

    def _dosyali(self, d, govde, aciklama):
        ic = "\n".join("    " + x for x in govde.split("\n"))
        return (f"DOSYA = {d!r}\n\ntry:\n{ic}\nexcept FileNotFoundError:\n"
                f"    print(\"Dosya bulunamadı:\", DOSYA)"), aciklama

    def oku(self, d):
        return self._dosyali(d, 'with open(DOSYA, encoding="utf-8") as f:\n    print(f.read())',
                             f"{d} dosyasını okuyup ekrana yazar.")

    def satir(self, d):
        return self._dosyali(d, 'with open(DOSYA, encoding="utf-8") as f:\n'
                                '    print("Satır sayısı:", sum(1 for _ in f))',
                             f"{d} dosyasındaki satırları sayar.")

    def ara(self, d, kelime):
        hedef = repr(kelime) if kelime else 'input("Aranacak kelime: ")'
        return self._dosyali(d, f'aranan = {hedef}\nwith open(DOSYA, encoding="utf-8") as f:\n'
                                '    for no, satir in enumerate(f, 1):\n'
                                '        if aranan.casefold() in satir.casefold():\n'
                                '            print(no, satir.rstrip())',
                             f"{d} içinde kelimenin geçtiği satırları numarasıyla gösterir.")

    def yaz(self, d):
        return (f'DOSYA = {d!r}\n\nmetin = input("Eklenecek metin: ")\n'
                'with open(DOSYA, "a", encoding="utf-8") as f:\n    f.write(metin + "\\n")\n'
                'print("Yazıldı:", DOSYA)'), f"Girilen metni {d} dosyasının sonuna ekler."

    def json_kod(self, d, yazma):
        if yazma:
            return (f'import json\n\nDOSYA = {d!r}\nveri = {{"ad": "Kanka", "puan": 100}}\n\n'
                    'with open(DOSYA, "w", encoding="utf-8") as f:\n'
                    '    json.dump(veri, f, ensure_ascii=False, indent=2)\n'
                    'print("Kaydedildi:", DOSYA)'), f"Sözlüğü {d} dosyasına yazar (varsa üzerine)."
        k, a = self._dosyali(d, 'with open(DOSYA, encoding="utf-8") as f:\n    print(json.load(f))',
                             f"{d} dosyasını okuyup içeriğini yazar.")
        return "import json\n\n" + k, a


# ───────────────────────── v6: Mantık motoru ─────────────────────────────
KOPULA = re.compile(r"(?:y?[dt][ıiuü]r)(?:l[ae]r)?$")


class MantikMotoru:
    """"A bir B'dir" ve "Eğer X olursa Y" kuralları üzerinde zincirleme çıkarım."""

    def __init__(self, hafiza):
        self.h = hafiza
        self.h.veri.setdefault("kurallar", [])
        self.son_ozne = None

    # ── ayrıştırma ──
    @staticmethod
    def sade(s):
        return " ".join(re.findall(r"[a-zçğıöşü0-9]+", kucult(re.sub(r"['’]", "", s))))

    @staticmethod
    def ad(s):
        """Varlık anahtarı: çoğul eki at, 'bir' at."""
        w = [x for x in s.split() if x != "bir"]
        if w:
            w[-1] = re.sub(r"(?<=..)l[ae]r$", "", w[-1])
        return " ".join(w)

    @staticmethod
    def kosul(s):
        """Koşul cümleciği anahtarı: kökler + olumsuzluk işareti."""
        w = [x for x in s.split() if x not in ("eğer", "ise", "o", "zaman", "bir")]
        if not w:
            return ()
        olumsuz = any(re.search(r"(m[ae]z|m[ıiuü]yor|m[ae]d[ıi]|m[ae]y[ae]c[ae]|m[ae]s[ae])", x)
                      or x == "değil" for x in w[-2:])
        anahtar = [x[:5] for x in w[:-1] if x != "değil"] + [w[-1][:3]]
        return tuple(anahtar) + (("¬",) if olumsuz else ())

    def ayristir(self, cumle):
        """Cümle bir kuralsa (tür, sol, sağ) döndürür; değilse None."""
        if "?" in cumle:
            return None
        t = self.sade(cumle)
        w = t.split()
        if len(w) < 2 or len(w) > 16 or w[-1] in ("nedir", "kimdir", "midir", "mıdır", "mudur", "müdür"):
            return None
        m = (re.match(r"eğer (.+?) (?:ise|olursa) (.+)", t)
             or re.match(r"eğer (.+?\w+(?:rs[ae]|ys[ae]|m[ae]zs[ae])) (.+)", t)
             or re.match(r"(.+?) olursa (.+)", t))
        if m and m[2] not in ("ne olur", "ne olacak"):
            sol = m[1] if not m[0].startswith(m[1] + " olursa") else m[1] + " olur"
            return ("kosul", self.kosul(sol), self.kosul(m[2]))
        if w[0] in ("bazı", "belki", "bence"):
            return None
        degil = w[-1] in ("değildir", "değil")
        evrensel = w[0] in ("bütün", "tüm", "her", "hiçbir")
        if evrensel:
            olumsuz_evrensel = w[0] == "hiçbir"
            w = w[1:]
            degil = degil or olumsuz_evrensel
        if w and w[-1] in ("değildir", "değil"):
            w = w[:-1]
        elif w and KOPULA.search(w[-1]) and len(KOPULA.sub("", w[-1])) > 1:
            w[-1] = KOPULA.sub("", w[-1])
        elif not (evrensel and degil):
            return None
        if "bir" in w[1:]:
            i = w.index("bir", 1)
            ozne, tur = w[:i], w[i + 1:]
        else:
            ozne, tur = w[:-1], w[-1:]
        # Uzun özneli cümleler düz bilgidir, kural değil.
        if not ozne or not tur or len(ozne) > 2 or len(tur) > 2:
            return None
        return ("degil" if degil else "tur", self.ad(" ".join(ozne)), self.ad(" ".join(tur)))

    def sonuc_metni(self, cumle):
        m = re.match(r".+?(?:\bise|\bolursa|\w(?:rs[ae]|ys[ae]|zs[ae])) (.+)", self.sade(cumle))
        return m[1] if m else self.sade(cumle)

    def kurallar(self):
        for cumle in self.h.veri["kurallar"]:
            k = self.ayristir(cumle)
            if k:
                yield k + (cumle,)

    def ogren(self, cumle):
        if not self.ayristir(cumle):
            return False
        temiz = cumle.strip().rstrip(".!") + "."
        if temiz not in self.h.veri["kurallar"]:
            self.h.veri["kurallar"].append(temiz)
            self.h.kaydet()
        return True

    # ── ileri zincirleme (BFS) ──
    def zincir(self, baslangic, tur):
        """Ulaşılan her sonuç için onu kanıtlayan cümle listesi."""
        yol, kuyruk = {baslangic: []}, deque([baslangic])
        kurallar = list(self.kurallar())
        while kuyruk:
            x = kuyruk.popleft()
            for t, a, b, c in kurallar:
                if t == tur and a == x and b not in yol:
                    yol[b] = yol[x] + [c]
                    kuyruk.append(b)
        return yol

    def olumsuzlar(self, yol):
        return {b: yol[a] + [c] for t, a, b, c in self.kurallar() if t == "degil" and a in yol}

    # ── sorular ──
    @staticmethod
    def cumlelere(metin):
        return [x.strip() for x in re.split(r"(?<=[.!?])\s+", metin.strip()) if x.strip()]

    def ilgili_mi(self, metin):
        return any(self.ayristir(c) or self.soru(c, dene=True) for c in self.cumlelere(metin))

    def acikla(self, sonuc, nedenler):
        return f"Mantıksal çıkarımım: {sonuc}, çünkü {' '.join(nedenler)}"

    def soru(self, cumle, dene=False):
        t = self.sade(cumle)
        w = [x for x in t.split() if x not in ("öyleyse", "peki", "o", "halde", "zaman", "yani")]
        if not w or not self.h.veri["kurallar"]:
            return None
        varliklar = {a for k, a, b, _ in self.kurallar() if k != "kosul"}

        m = re.match(r"(.+?) (?:ne olur|ne olacak)$", " ".join(w))
        if m:  # "X olursa ne olur?"
            bas = self.kosul(re.sub(r"^eğer | (ise)$", "", m[1]).replace(" olursa", " olur"))
            yol = self.zincir(bas, "kosul")
            if len(yol) > 1:
                _, nedenler = max(yol.items(), key=lambda x: len(x[1]))
                sonuclar = [self.sonuc_metni(c) for c in nedenler]
                return self.acikla(f"sonuç \"{sonuclar[-1]}\"", nedenler)
            if any(k[0] == "kosul" for k in self.kurallar()):
                return ("Bu koşul için kuralım yok kanka. (Bir kuralın tersi otomatik "
                        "doğru sayılmaz.)")
            return None

        if w[-1] in ("mi", "mı", "mu", "mü", "midir", "mıdır", "mudur", "müdür"):
            govde = w[:-1]
            for i in range(1, len(govde)):  # "Sokrates | ölümlü mü"
                ozne, yuklem = self.ad(" ".join(govde[:i])), self.ad(" ".join(govde[i:]))
                if ozne not in varliklar:
                    continue
                if not dene:
                    self.son_ozne = ozne
                yol = self.zincir(ozne, "tur")
                if yuklem in yol and yol[yuklem]:
                    return self.acikla(f"evet, {ozne} için \"{yuklem}\" doğru", yol[yuklem])
                olmaz = self.olumsuzlar(yol)
                if yuklem in olmaz:
                    return self.acikla(f"hayır, {ozne} için \"{yuklem}\" doğru değil", olmaz[yuklem])
                return f"{ozne} için \"{yuklem}\" sonucunu kurallarımdan çıkaramıyorum (yanlış da diyemem)."
            # Koşul sonucu sorusu: "yol kayar mı" -> geri zincirleme
            hedef = self.kosul(" ".join(govde))
            for t_, a, b, c in self.kurallar():
                if t_ == "kosul" and b == hedef:
                    kanit, gorulen = [c], {b, a}
                    while True:
                        ust = next(((x, z) for k, x, y, z in self.kurallar()
                                    if k == "kosul" and y == a and x not in gorulen), None)
                        if not ust:
                            break
                        a = ust[0]
                        gorulen.add(a)
                        kanit.insert(0, ust[1])
                    return self.acikla("ilk koşul gerçekleşirse evet", kanit)
            return None

        if w[-1] in ("nedir", "kimdir", "ne"):
            ozne = self.ad(" ".join(w[:-1])) or self.son_ozne
            if ozne not in varliklar:
                return None
            if not dene:
                self.son_ozne = ozne
            yol = self.zincir(ozne, "tur")
            if len(yol) < 2:
                return None
            nedenler = max(yol.values(), key=len)
            return self.acikla(f"{ozne} → " + " → ".join(k for k in yol if k != ozne), nedenler)
        return None

    def isle(self, metin):
        yanit, ogrenilen = [], 0
        for c in self.cumlelere(metin):
            if self.ogren(c):
                ogrenilen += 1
                k = self.ayristir(c)
                if k[0] != "kosul":
                    self.son_ozne = k[1]
            else:
                c_yanit = self.soru(c)
                if c_yanit:
                    yanit.append(c_yanit)
        if ogrenilen:
            yanit.insert(0, f"📐 {ogrenilen} kuralı mantık tablosuna yazdım.")
        return "\n".join(yanit)


# ───────────────────── v7: Algı ve sağduyu motoru ────────────────────────
class AlgiMotoru:
    """Ansiklopediye gitmeden önce: kriz, küfür, duygu, sorun ve bağlam."""

    KRIZ = re.compile(
        r"güvende değilim|ölmek ist|ölsem|intihar|kendimi öldür|canıma kıy|hayatıma son|kendime zarar|"
        r"kendimi kes|yaşamak istem|yaşamanın (bir )?anlamı (yok|kalmadı)")
    # Tam eşleşen kelimeler ve güvenle önek sayılabilecek kökler ayrı tutulur.
    KUFUR_TAM = set("amk aq amq mk mq oç piç göt sik bok döl yarak yarrak kahpe puşt sg sktr "
                    "ananı ananızı gavat kaltak ibne lan ulan".split())
    KUFUR_KOK = ("siktir", "sikeyim", "sikik", "sikim", "amına", "amcık", "orospu", "yavşak",
                 "göten", "pezevenk", "gerizekalı", "salak", "aptal", "ahmak", "dangalak",
                 "şerefsiz", "haysiyetsiz", "yarrağ", "bokum", "boktan")
    UNLEM = set("oha yuh çüş lan ulan of off öf hmm hmmm ıı eee vay be yaa".split())

    NEGATIF = re.compile(
        r"\b(kötüyüm|kötü hissed\w+|üzgünüm|üzüldüm|mutsuzum|yoruldum|yorgunum|sıkıldım|"
        r"sıkılıyorum|canım sıkkın|moralim (çok )?bozuk|stresliyim|yalnızım|sinirliyim|"
        r"kızgınım|bunaldım|(kötü|berbat) geçti|korkuyorum|endişeliyim|(iyi|mutlu) değilim)\b")
    POZITIF = re.compile(
        r"\b(mutluyum|iyiyim|süperim|harikayım|keyfim yerinde|sevindim|başardım|"
        r"kazandım|heyecanlıyım)\b")
    KIMLIK = re.compile(r"\b(ben kimim|adım ne|beni tanıyor musun|sen kimsin|sen nesin|adın ne)\b")
    SELAM = re.compile(
        r"^(kanka|selam\w*|merhaba\w*|hey|sa|günaydın|iyi akşamlar)( kanka| aga)?$|"
        r"\b(naber|napıyorsun|napıyon|napıon|ne yapıyorsun|nasılsın|ne haber)\b")
    SORU = re.compile(r"\b(nedir|kimdir|nasıl|neden|niye|kaç|hangi|nerede|mi|mı|mu|mü|misin|mısın)\b")
    BIRINCI = re.compile(r"\b(ben|benim|bana)\b|\w{2,}(yorum|dım|dim|dum|düm|tım|tim|tum|tüm|"
                         r"yım|yim|yum|yüm)\b")

    SOSYAL = {
        "NEGATIF_DUYGU": [
            "Hayırdır kanka, moralini bozan ne? İstersen anlat dertleşelim, ya da kafanı "
            "dağıtacak bir kod/oyun açalım.",
            "Üzüldüm kanka. Ne oldu? Acele yok, anlat.",
        ],
        "POZITIF_DUYGU": [
            "Oo süper kanka! Ne oldu da keyfin yerinde?",
            "Bunu duymak güzel. Anlat bakalım, iyi haber ne?",
        ],
        "SELMALASMA": [
            "Selam kanka! Buradayım, sende ne var ne yok?",
            "İyiyim kanka, fanlar sakin. Sen napıyorsun?",
        ],
        "BIRINCI": [
            "Anlıyorum kanka. Biraz daha anlat, dinliyorum.",
            "Hmm, peki bu sende nasıl bir his bıraktı kanka?",
        ],
    }
    SAKIN = [
        "Sakin ol kanka, sinirini klavyeden çıkarma; mevzu neyse çözelim.",
        "Klavye de insan sayılır kanka, biraz nazik. Derdin ne, onu söyle.",
        "Sinir seviyesi yüksek, işlemci sıcaklığı düşük. Ben hazırım, sorunu yaz.",
    ]
    SEBEP = {
        "sınav|ders|okul|hoca|not": ("sınav/okul",
            "Tek bir sonuç seni tanımlamaz. Yanlışlarını bir gözden geçir, hangi konuda "
            "takıldığını birlikte küçük parçalara bölelim."),
        "arkadaş|kavga|aile|annem|babam|kardeş|sevgili": ("yakınlarınla ilgili mesele",
            "Biraz sakinleşince onunla açıkça konuşmak çoğu zaman işe yarar. Ne yaşandı?"),
        "iş|patron|proje|maç|yarışma|turnuva": ("emek verdiğin iş",
            "Emek verince koyuyor, normal. Neyin ters gittiğini yazarsan bir sonraki "
            "adımı çıkaralım."),
        "kod|program|bug|hata|bilgisayar": ("teknik sorun",
            "Hata mesajını yapıştır kanka, adım adım bakalım."),
    }
    # (ad, desen, hafızada aranacak kökler, tavsiye)
    SORUNLAR = (
        ("uyku", r"uykum? (var|geldi|bastı)|uykusuz|uyuyam", ("uyku", "uyumak", "uyuma"),
         "Vücudun dinlenmek istiyor; ekranı kapatıp biraz uyumak en doğrusu."),
        ("açlık", r"karnım (çok )?(aç|zil)|acıktım|açlıktan", ("beslenme", "yemek", "protein"),
         "Bir şeyler ye; mümkünse protein ve sebzeli olsun."),
        ("yavaş kod", r"(kod|program|script|algoritma)\w*.*yavaş",
         ("algoritma", "optimizasyon", "karmaşıklık", "o(n"),
         "Önce ölç (cProfile), sonra iç içe döngülere bak. Listede tekrar tekrar arama "
         "yapıyorsan set/dict kullan; O(n²) yerine O(n) ya da O(n log n) hedefle."),
        ("kod hatası", r"(kod|program|script)\w*.*(hata|çalışmıyor|patlıyor|çöküyor)",
         ("hata ayıklama", "debug"),
         "Hata mesajının son satırını ve satır numarasını oku, sorunu küçük bir örnekle "
         "tekrar üret, değişkenleri yazdırıp kontrol et."),
        ("bilgisayar sorunu", r"(bilgisayar|pc|laptop)\w*.*(donuyor|dondu|kasıyor|yavaş|ısınıyor)",
         ("bellek", "işlemci", "ram", "disk", "güncelleme"),
         "Görev yöneticisinden CPU, RAM ve diske bak; çok yiyen programı kapat, disk "
         "doluysa yer aç, havalandırmayı temizle."),
        ("hesap güvenliği", r"(hesab|şifre|parola)\w*.*(çalın|ele geçir|hacklen)",
         ("parola", "doğrulama", "oltalama"),
         "Temiz bir cihazdan parolanı hemen değiştir, iki adımlı doğrulamayı aç, açık "
         "oturumları kapat."),
        ("baş ağrısı", r"başım (çok )?ağrıyor", ("su içmek", "uyku"),
         "Su iç, ekrana ara ver, dinlen. Çok şiddetliyse, aniden başladıysa ya da "
         "geçmiyorsa doktora görün."),
        ("odaklanma", r"odaklanam|dikkatim dağıl|ders çalışam", ("odaklan", "mola", "tekrar"),
         "Telefonu uzağa koy, 25 dakika tek işe bak, 5 dakika mola ver."),
    )
    NEDENSEL = re.compile(r"için|nedeniyle|sağlar|önler|yardım|artırır|azaltır|güçlendirir|"
                          r"neden olur|korur|kolaylaştırır|onar", re.I)

    def __init__(self, ai):
        self.ai = ai
        self.duygu, self.duygu_omru = None, 0
        self.son_sorun = None
        self.son_oneri = None
        self.kriz_modu = False
        self.son = None

    def sec(self, liste):
        yeni = [x for x in liste if x != self.son] or liste
        self.son = random.choice(yeni)
        return self.son

    @classmethod
    def kufur_mu(cls, w):
        w = re.sub(r"(.)\1{2,}", r"\1", w)  # siktiiir -> siktir
        return w in cls.KUFUR_TAM or w.startswith(cls.KUFUR_KOK)

    @classmethod
    def argo_var(cls, mesaj):
        t = kucult(mesaj)
        t = re.sub(r"\b([a-zçğıöşü])\.(?=[a-zçğıöşü]\b)", r"\1", t)  # a.q -> aq
        t = re.sub(r"(?<=[a-zçğıöşü])1(?=[a-zçğıöşü])", "i", t)         # s1k -> sik
        return any(cls.kufur_mu(x) for x in kelimeler(t))

    def neden_sonuc(self, kokler):
        """Hafızada hem konuyu hem nedensellik kalıbını içeren en iyi cümle."""
        desen = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, kokler)) + ")")
        en, en_puan = None, 0
        for c in self.ai.cumleler:
            k = kucult(c)
            bulunan = set(desen.findall(k))
            if bulunan and self.NEDENSEL.search(k):
                puan = len(bulunan) * 10 - len(k.split()) * 0.1
                if puan > en_puan:
                    en, en_puan = c, puan
        return en

    def cikarim(self, sorun):
        _, _, kokler, tavsiye = sorun
        self.son_sorun, self.son_oneri = sorun, None
        bilgi = self.neden_sonuc(kokler)
        dayanak = f"Hafızamda şu var: \"{bilgi}\"\n" if bilgi else ""
        if self.ai.akil.acik:
            yollar = self.ai.cikarim.zincirler([k[:5] for k in kokler if " " not in k])
            zincir = self.ai.cikarim.anlat(yollar[0]) + "\n" if yollar else ""
            iz = f"\n🧠 Akıl Yürütme: Bu bir \"{sorun[0]}\" durumu.\n{dayanak}{zincir}"
            self.ai.konu = sorun[0]
            return f"{iz}💡 Önerim: {tavsiye}", "sağduyu çıkarımı"
        return f"{dayanak}Önerim: {tavsiye}", "sağduyu çıkarımı"

    def isle(self, mesaj):
        """(yanıt, etiket) döndürür; None ise mesaj normal yoluna devam eder."""
        t = " ".join(kelimeler(mesaj))
        w = t.split()
        self.duygu_omru = max(self.duygu_omru - 1, 0)

        if self.KRIZ.search(t):
            self.kriz_modu = True
            return ("Bunu yazman önemli, ciddiye alıyorum. Kendine zarar verme tehliken varsa "
                    "hemen 112'yi ara. Güvendiğin birine şimdi haber ver ve mümkünse yalnız "
                    "kalma. Ben basit bir programım, bu konuda tek başıma sana yetemem. "
                    "Şu an güvende misin?"), "önemli"

        if self.kriz_modu and len(w) <= 5 and set(w) & {"yok", "hayır", "değilim", "evet",
                                                        "tamam", "peki", "bilmiyorum"}:
            return ("Buradayım. Güvende değilsen ya da emin değilsen şimdi 112'yi ara ve "
                    "yanına güvendiğin birini çağır."), "önemli"

        # Öğretilmiş cevap her zaman önceliklidir.
        if any(kelimeler(s) == w for s, _ in self.ai.h.veri["qa"]):
            return None

        kufur = any(self.kufur_mu(x) for x in w)
        negatif = self.NEGATIF.search(t)

        if self.kriz_modu and (negatif or kufur or self.BIRINCI.search(t)):
            return ("Seni duyuyorum. Bunu tek başına taşıma; güvendiğin birini ara, tehlike "
                    "hissedersen 112'yi ara. Şu an yanında biri var mı?"), "önemli"
        if kufur and not negatif:
            return self.sec(self.SAKIN), "sakin mod"
        if w and set(w) <= self.UNLEM | {"kanka", "aga", "ya"}:
            return self.sec(["Hop, bir şey mi oldu kanka? Anlat.",
                             "Tepki alındı kanka. Mevzu ne?"]), "sohbet tepkisi"

        m = re.search(r"^(?:benim )?adım (\w+)$", t)
        if m and m[1] not in ("ne", "adım"):
            ad = m[1].capitalize()
            self.ai.h.veri.setdefault("kullanici", {})["ad"] = ad
            self.ai.h.kaydet()
            return f"Memnun oldum {ad}, aklımda.", "tanışma"
        if self.KIMLIK.search(t):
            if re.search(r"\b(sen|adın)\b", t):
                return ("Ben Kanka-AI: internetsiz, kurallar ve arama üzerine kurulu küçük "
                        "bir terminal programı."), "SORU_KIMLIK"
            ad = self.ai.h.veri.get("kullanici", {}).get("ad")
            return ((f"Sen {ad}'sin, bana öyle söylemiştin.", "SORU_KIMLIK") if ad else
                    ("Adını henüz söylemedin kanka. \"Adım ...\" diye yaz, aklımda tutayım.",
                     "SORU_KIMLIK"))

        niyet = self.ai.niyet.siniflandir(mesaj, self.ai.mantik)
        if niyet in ("KOD_URET", "MANTIK_OGREN_VE_SOR"):
            return None

        for sorun in self.SORUNLAR:
            if re.search(sorun[1], t):
                return self.cikarim(sorun)

        if re.search(r"\b(ne yapayım|ne yapmalıyım|ne önerirsin|çözümü ne)\b", t):
            if self.son_oneri:
                return self.son_oneri, "bağlam"
            if self.son_sorun:
                return self.cikarim(self.son_sorun)
            if self.duygu == "negatif":
                return ("Önce küçük bir şey: su iç, iki dakika ayağa kalk. Sonra canını "
                        "sıkan şeyi tek cümleyle yaz, birlikte parçalayalım."), "bağlam"

        soru = "?" in mesaj or bool(self.SORU.search(t))
        if self.SELAM.search(t) and len(w) <= 5:
            return self.sec(self.SOSYAL["SELMALASMA"]), "SELMALASMA"

        # Önceki duygunun sebebi mi anlatılıyor?
        if self.duygu and self.duygu_omru and not soru:
            for desen, (konu, oneri) in self.SEBEP.items():
                if re.search(rf"\b({desen})\w*", t):
                    self.duygu_omru = 3
                    self.son_oneri, self.son_sorun = oneri, None
                    if self.duygu == "pozitif" and not re.search(r"kötü|berbat|olmadı|kaldım", t):
                        return f"Demek keyfinin sebebi {konu}! Helal kanka.", "bağlam"
                    return (f"Demek canını sıkan {konu}. {oneri}"), "bağlam"

        if negatif:
            self.duygu, self.duygu_omru = "negatif", 4
            yanit = self.sec(self.SOSYAL["NEGATIF_DUYGU"])
            for desen, (konu, oneri) in self.SEBEP.items():
                if re.search(rf"\b({desen})\w*", t):
                    yanit = f"Demek canını sıkan {konu}. {oneri}"
                    self.son_oneri, self.son_sorun = oneri, None
            return yanit, "NEGATIF_DUYGU"
        if self.POZITIF.search(t):
            self.duygu, self.duygu_omru = "pozitif", 4
            return self.sec(self.SOSYAL["POZITIF_DUYGU"]), "POZITIF_DUYGU"

        # Kısa, birinci tekil şahıs anlatım: ansiklopediye gitme.
        if not soru and len(w) <= 7 and self.BIRINCI.search(t):
            return self.sec(self.SOSYAL["BIRINCI"]), "sohbet"
        return None


# ───────────────────── v8: Zincirleme çıkarım motoru ─────────────────────
NITELEYICI = set("düzenli yeterli güçlü iyi yeni dengeli aşırı kısa uzun büyük küçük bir çok "
                 "daha her bazı farklı bilinen temiz".split())


class CikarimMotoru:
    """Hafızadaki neden-sonuç kalıplarından yönlü bir kural grafiği kurar."""

    FIIL = re.compile(r"^(.+?) (sağlar|artırır|güçlendirir|geliştirir|kolaylaştırır|korur|"
                      r"azaltır|önler)$")
    SORU = re.compile(r"neye (yol açar|neden olur)|neye yarar|ne sağlar|ne olur|etkisi|"
                      r"için ne (gerekir|lazım)|neden olur")

    def __init__(self):
        self.kaynaktan = defaultdict(list)  # kaynağın baş kökü -> kenarlar
        self.hedeften = defaultdict(list)

    @staticmethod
    def anahtar(ifade):
        return [w[:5] for w in ifade.split() if w not in NITELEYICI and w not in DURAK]

    @classmethod
    def ayristir(cls, cumle):
        """Cümleden (kaynak, ilişki, hedef, cümle) kenarları çıkarır."""
        s = " ".join(re.findall(r"[a-zçğıöşü0-9]+", kucult(re.sub(r"['’]", "", cumle))))
        if not s or "?" in cumle or len(s.split()) > 20:
            return []
        ham = []
        if m := re.match(r"eğer (.+?(?: ise|rs[ae]|ys[ae])) (.+)", s):
            ham.append((m[1].removesuffix(" ise"), "yol açar", m[2]))
        elif m := re.match(r"(.+?\w[ae]) (?:neden olur|yol açar)$", s):
            if "," in cumle:  # virgül özneyi kesin olarak ayırır
                n = len(cumle.split(",")[0].split())
            else:  # niteleyicileri atlayıp ilk asıl kelimeyi özne say
                n = next((i + 1 for i, x in enumerate(m[1].split()) if x not in NITELEYICI), 1)
            w = m[1].split()
            if "," not in cumle and len(w) > 2 and w[1].endswith(("ğı", "ği", "ğu", "ğü", "sı", "si")):
                n = 2  # "dikkat dağınıklığı hataya": iki kelimelik özne
            ham.append((" ".join(w[:n]), "yol açar", " ".join(w[n:])))
        elif m := re.match(r"(.+?) için (.+?) (?:gerekir|gereklidir|gerekli|şarttır)$", s):
            ham.append((m[2], "gereklidir", m[1]))
        elif m := re.match(r"(.+?) bir (\w+?)(?:dır|dir|dur|dür|tır|tir|tur|tür)$", s):
            ham.append((m[1], "bir tür", m[2]))
        else:
            ozne = None
            for parca in s.split(" ve "):  # "X A'yı korur ve B'yi azaltır"
                m = cls.FIIL.match(parca)
                if not m:
                    continue
                w = [x for x in m[1].split() if x not in NITELEYICI]
                if ozne is None:
                    if len(w) < 2:
                        continue
                    ozne, w = w[0], w[1:]
                if w:
                    ham.append((ozne, m[2], " ".join(w[-2:])))
        return [(a, r, b, cumle) for a, r, b in ham
                if 1 <= len(cls.anahtar(a)) <= 3 and 1 <= len(cls.anahtar(b)) <= 5]

    def egit(self, cumleler):
        self.kaynaktan.clear()
        self.hedeften.clear()
        for c in cumleler:
            for kenar in self.ayristir(c):
                self.ekle(kenar)

    def ekle(self, kenar):
        a, b = self.anahtar(kenar[0]), self.anahtar(kenar[2])
        if kenar not in self.kaynaktan[a[-1]]:
            self.kaynaktan[a[-1]].append(kenar)
            self.hedeften[b[-1]].append(kenar)

    def zincirler(self, kokler, derinlik=3):
        """Sorudaki köklerden başlayan en fazla 3 adımlı yollar, uzun olan önce."""
        sonuc = []

        def yuru(yol, gorulen):
            sonuc.append(yol)
            _, iliski, hedef, _ = yol[-1]
            if len(yol) >= derinlik or iliski in ("azaltır", "önler"):
                return  # olumsuz etkiden sonra zincirlemek anlamı tersine çevirir
            bas = self.anahtar(hedef)[-1]
            for k in self.kaynaktan.get(bas, [])[:6]:
                if k[3] not in gorulen and set(self.anahtar(k[0])) <= set(self.anahtar(hedef)):
                    yuru(yol + [k], gorulen | {k[3]})

        for kok_ in kokler:
            for k in self.kaynaktan.get(kok_, [])[:8]:
                if set(self.anahtar(k[0])) <= set(kokler):
                    yuru([k], {k[3]})
            if len(sonuc) > 200:
                break
        return sorted(sonuc, key=len, reverse=True)

    @staticmethod
    def anlat(yol):
        adimlar = "\n".join(f"  {i}. {k[3]}" for i, k in enumerate(yol, 1))
        ok = " ➔ ".join([yol[0][0]] + [f"({k[1]}) {k[2]}" for k in yol])
        uyari = ("\n  (Halkalar ortak kelimeyle bağlandı: kesin kanıt değil, çıkarım tahmini.)"
                 if len(yol) > 1 else "")
        return f"🔗 Zincir: {ok}\n{adimlar}{uyari}"

    def isle(self, mesaj):
        t = " ".join(kelimeler(mesaj))
        if not self.SORU.search(t):
            return None
        kokler = [w[:5] for w in t.split() if w not in DURAK and w not in NITELEYICI
                  and w not in ("neye", "olur", "açar", "yol", "yarar", "sağlar", "etkisi",
                                "gerekir", "lazım")]
        if not kokler:
            return None
        if "için ne" in t:
            kenar = [k for x in kokler for k in self.hedeften.get(x, []) if k[1] == "gereklidir"]
            return self.anlat(kenar[:1]) if kenar else None
        yollar = self.zincirler(kokler)
        if not yollar:
            return None
        if len(yollar[0]) == 1:  # zincir yoksa bilinen doğrudan etkilerin hepsini ver
            return "\n".join(self.anlat(y) for y in yollar[:3])
        return self.anlat(yollar[0])


# ─────────────────────── v8: Karşılaştırma motoru ────────────────────────
class KarsilastirmaMotoru:
    KALIPLAR = (
        r"^(.+?) (?:ile|ve) (.+?) (?:arasındaki )?(?:farkı?|fark) ?(?:ne|nedir|neler)?$",
        r"^(.+?) m[ıiuü] (?:daha \w+ )?(.+?) m[ıiuü](?: daha \w+)?$",
        r"^(.+?) yoksa (.+?)(?: m[ıiuü])?$",
        r"^(.+?) vs (.+)$",
    )

    def __init__(self, ai):
        self.ai = ai
        self.son = None

    def ayikla(self, mesaj):
        t = " ".join(kelimeler(mesaj))
        t = re.sub(r"^(?:kanka |aga |sence |peki )+| (?:kanka|aga|sence)$", "", t)
        t = re.sub(r"^hangisi daha \w+ ", "", t)
        for desen in self.KALIPLAR:
            m = re.match(desen, t)
            if m and all(1 <= len(x.split()) <= 3 for x in m.groups()):
                return m[1], m[2]
        if self.son and re.fullmatch(r"(peki )?hangisi( daha \w+)?", t):
            return self.son
        return None

    def ozellikler(self, terim):
        kalip = r"\s+".join(re.escape(w) + r"[a-zçğıöşü]{0,4}" for w in terim.split())
        desen = re.compile(rf"(?<![a-zçğıöşü]){kalip}(?![a-zçğıöşü])")
        bulunan = []
        for i, c in enumerate(self.ai.cumleler):
            m = desen.search(kucult(c))
            if m:
                bulunan.append((m.start() > 0, len(c), i))  # konu başta olan önce
        return [self.ai.cumleler[i] for *_, i in heapq.nsmallest(3, bulunan)]

    def isle(self, mesaj):
        cift = self.ayikla(mesaj)
        if not cift:
            return None
        x, y = cift
        ox, oy = self.ozellikler(x), self.ozellikler(y)
        if not ox and not oy:
            return None
        self.son = cift

        def liste(ad, bilgiler):
            govde = "\n".join(f"  • {c}" for c in bilgiler) or "  • (kayıt yok)"
            return f"{ad}:\n{govde}"

        yanit = f"Bende bu ikisi için şunlar kayıtlı:\n{liste(x, ox)}\n{liste(y, oy)}\n"
        if not ox or not oy:
            return yanit + f"💡 {x if not ox else y} hakkında bilgim yok, adil kıyaslayamam."
        if ox == oy:
            return yanit + ("💡 İkisi aynı cümlelerde birlikte anlatılıyor; aradaki fark yukarıdaki "
                            "kayıtta. Daha fazlasını ayrı ayrı öğretirsen kıyaslayabilirim.")
        kx = {k for c in ox for k in kavramlar(c)}
        ky = {k for c in oy for k in kavramlar(c)}
        ortak = [self.ai.graf.yuzey.get(k, k) for k in sorted(kx & ky)
                 if k not in kavramlar(f"{x} {y}")][:4]
        sonuc = (f"Ortak geçen kavramlar: {', '.join(ortak)}." if ortak else
                 "Kayıtlarda ortak bir kavram geçmiyor.")
        return (yanit + f"💡 {sonuc} Hangisinin daha iyi olduğunu bu cümlelerden "
                "çıkaramam; ne için kullanacağını söylersen ona göre bakalım.")


# ───────────────────────── v8: Sesli düşünme ─────────────────────────────
class AkilYurutucu:
    def __init__(self, ai):
        self.ai = ai
        self.acik = True

    def dusun(self, mesaj):
        """Yalnızca gerçekten yapılan aramaları raporlar."""
        uzay, yuzey = self.ai.uzay, self.ai.graf.yuzey
        bilinen, yabanci = [], []
        for w in kelimeler(mesaj):
            if w in DURAK or len(w) < 3 or AlgiMotoru.kufur_mu(w):
                continue
            k = next((w[:n] for n in (6, 5, 4) if w[:n] in uzay.ix), None)
            (bilinen.append((w, k)) if k else yabanci.append(w))
        satir = []
        for w, k in sorted(bilinen, key=lambda x: -uzay.idf[x[1]])[:3]:
            komsu = [yuzey.get(n, n) for n, p in uzay.yakinlar(k, 3) if p >= 0.5]
            ek = f"; birlikte en çok anıldıkları: {', '.join(komsu)}" if komsu else ""
            satir.append(f"\"{yuzey.get(k, w)}\" bende {len(self.ai.graf.kavram_cumle.get(k, []))} "
                         f"cümlede var{ek}.")
        if yabanci:
            satir.append(f"Bende olmayan: {', '.join(yabanci[:4])}.")
        if not bilinen:
            return ""
        return "🧠 Akıl Yürütme:\n" + "\n".join("  - " + s for s in satir) + "\n"


# ───────────────────────────── Terminal arayüzü ──────────────────────────
class Terminal:
    YARDIM = """
  /öğret <soru> | <cevap>     yeni bilgi öğret
  /metin-ogren <dosya.txt>    metin dosyasından öğren
  /kod-ekle <anahtar> | <kod> kod sakla (çok satır için \\n yaz)
  /kod [anahtar]              kodu göster / listele
  /graf <kelime>              X-Ray: kavram ağı ve yakın kelimeler
  /butce <saniye>             düşünme süresi üst sınırı (0.5 - 5)
  /kaydet <anahtar>           son üretilen kodu sakla
  /kurallar, /unut <no>       mantık tablosunu gör / sil
  /dusun aç|kapat             akıl yürütme adımlarını göster
  /yardim, /cikis"""

    def __init__(self):
        self.h = Hafiza()
        self.m = KankaAI(self.h)

    @staticmethod
    def ilerleme(msg):
        if sys.stdout.isatty():
            print(f"\r\033[K{Renk.G}{msg}{Renk.X}", end="", flush=True)

    def kural_kaydet(self, cumle):
        temiz = cumle.strip().rstrip(".!") + "."
        kurallar = self.h.veri.setdefault("kurallar", [])
        if temiz not in kurallar:
            kurallar.append(temiz)
            self.h.kaydet()
        for kenar in self.m.cikarim.ayristir(temiz):
            self.m.cikarim.ekle(kenar)
        print("📐 Neden-sonuç kuralını grafa ekledim.")

    def komut(self, satir):
        ad, _, arg = satir.partition(" ")
        ad, arg = kucult(ad).replace("ö", "o").replace("ü", "u").replace("ç", "c").replace("ğ", "g").replace("ı", "i"), arg.strip()
        v = self.h.veri
        if ad in ("/cikis", "/exit", "/q"):
            return False
        if ad == "/ogret":
            if "|" not in arg and self.m.mantik.ogren(arg):
                print("📐 Kuralı mantık tablosuna yazdım.")
                return True
            s, _, c = (x.strip() for x in arg.partition("|"))
            if not s or not c:
                print("Kullanım: /öğret soru | cevap")
                return True
            v["qa"] = [p for p in v["qa"] if kelimeler(p[0]) != kelimeler(s)] + [[s, c]]
            self.h.cumle_ekle(cumlelere_bol(c))
            self.h.kaydet()
            self.m.egit()
            print("✅ Öğrendim, matrisler güncellendi.")
        elif ad == "/kaydet":
            print(self.m.kod_kaydet(kucult(arg) or "uretilen"))
        elif ad == "/kurallar":
            print("\n".join(f"{i}. {c}" for i, c in enumerate(v.get("kurallar", []), 1))
                  or "Henüz kural yok.")
        elif ad == "/unut":
            if arg.isdigit() and 0 < int(arg) <= len(v["kurallar"]):
                print("Silindi:", v["kurallar"].pop(int(arg) - 1))
                self.h.kaydet()
                self.m.egit()
            else:
                print("Kullanım: /unut <kural no>  (numaralar: /kurallar)")
        elif ad == "/dusun":
            self.m.akil.acik = kucult(arg) not in ("kapat", "off", "kapalı")
            print("Sesli düşünme:", "açık" if self.m.akil.acik else "kapalı")
        elif ad == "/metin-ogren":
            yol = os.path.expanduser(arg.strip("\"'"))
            try:
                if os.path.getsize(yol) > 2_000_000:
                    print("Dosya 2 MB'tan büyük, parçalara böl kanka.")
                    return True
                with open(yol, "rb") as f:
                    ham = f.read()
                try:
                    metin = ham.decode("utf-8-sig")
                except UnicodeDecodeError:
                    metin = ham.decode("cp1254")
            except (OSError, UnicodeDecodeError) as e:
                print(f"Dosya okunamadı: {e}")
                return True
            # Tek satır sonlarıyla kırılmış paragrafları birleştir.
            metin = re.sub(r"(?<![.!?:\n])\n(?!\n)", " ", metin.replace("\r", ""))
            n = self.h.cumle_ekle(cumlelere_bol(metin))
            self.h.kaydet()
            self.m.egit()
            print(f"✅ {n} yeni cümle. Sözlük: {len(self.m.uzay.sozluk)} kök.")
        elif ad == "/kod-ekle":
            k, _, kod = arg.partition("|")
            if not k.strip() or not kod.strip():
                print("Kullanım: /kod-ekle anahtar | kod")
                return True
            v["kodlar"][kucult(k.strip())] = kod.strip().replace("\\n", "\n")
            self.h.kaydet()
            print("✅ Kod saklandı.")
        elif ad == "/kod":
            if kucult(arg) in v["kodlar"]:
                print(v["kodlar"][kucult(arg)])
            else:
                print("Kayıtlı kodlar:", ", ".join(v["kodlar"]) or "yok")
        elif ad == "/graf":
            w = kelimeler(arg)
            if not w:
                print("Kullanım: /graf kelime")
                return True
            print(self.m.graf.ciz(w[0]))
            print("\n  En yakın kavramlar (vektör uzayı):")
            for k, s in self.m.uzay.yakinlar(kok(w[0])):
                print(f"    {self.m.graf.yuzey.get(k, k):<16} {'█' * int(s * 20)} {s:.2f}")
        elif ad == "/butce":
            try:
                self.m.butce = min(max(float(arg.replace(",", ".")), 0.5), 5.0)
                print(f"Düşünme bütçesi: {self.m.butce}s")
            except ValueError:
                print("Kullanım: /butce 3.5")
        else:
            print(self.YARDIM)
        return True

    def calistir(self):
        print(f"{Renk.C}🤖 Kanka-AI v8.0 hazır · {len(self.m.cumleler)} cümle · "
              f"/yardim yaz{Renk.X}")
        while True:
            try:
                s = input(f"\n{Renk.Y}sen> {Renk.X}").strip()
                if not s:
                    continue
                if s.startswith("/"):
                    if not self.komut(s):
                        break
                    continue
                self.m.onceki_devam, self.m.devam = self.m.devam, False
                t = " ".join(kelimeler(s))
                if (not self.m.algi.kriz_modu and not AlgiMotoru.KRIZ.search(t)
                        and not AlgiMotoru.NEGATIF.search(t)  # duygu varsa empati öncelikli
                        and not any(kelimeler(q) == kelimeler(s) for q, _ in self.h.veri["qa"])
                        and (AlgiMotoru.argo_var(s) or self.m.niyet.siniflandir(
                            s, self.m.mantik) == "SATASMA_ARGO")):
                    print(f"{Renk.C}kanka>{Renk.X} {self.m.algi.sec(AlgiMotoru.SAKIN)}")
                    print(f"{Renk.G}   [sakin mod]{Renk.X}")
                    continue
                if not self.m.algi.kriz_modu and self.m.yalniz_sohbet(s):
                    print(f"{Renk.C}kanka>{Renk.X} {self.m.sohbet_devami(s)}")
                    print(f"{Renk.G}   [sohbet devamı]{Renk.X}")
                    continue
                if (not self.m.algi.kriz_modu and not AlgiMotoru.KRIZ.search(" ".join(kelimeler(s)))
                        and not any(AlgiMotoru.kufur_mu(x) for x in kelimeler(s))
                        and self.m.niyet.siniflandir(s, self.m.mantik) != "KOD_URET"):
                    yanit = self.m.karsi.isle(s) or self.m.cikarim.isle(s)
                    if yanit:
                        print(f"{Renk.C}kanka>{Renk.X} {yanit}")
                        continue
                    # "X, Y'ye neden olur" / "X için Y gerekir" öğretimi
                    kenarlar = self.m.cikarim.ayristir(s)
                    if kenarlar and kenarlar[0][1] in ("yol açar", "gereklidir") \
                            and not kucult(s).startswith("eğer"):
                        self.kural_kaydet(s)
                        continue
                algi = self.m.algi.isle(s)
                if algi:
                    print(f"{Renk.C}kanka>{Renk.X} {algi[0]}")
                    print(f"{Renk.G}   [{algi[1]}]{Renk.X}")
                    continue
                niyet = self.m.niyet.siniflandir(s, self.m.mantik)
                if niyet == "SATASMA_ARGO" and self.m.algi.kriz_modu:
                    print("Buradayım. İyi değilsen güvendiğin birine ya da 112'ye ulaş.")
                    continue
                if niyet == "SATASMA_ARGO":
                    print(f"{Renk.C}kanka>{Renk.X} {random.choice(ATISMA)}")
                    continue
                hizli = Araclar.matematik(s) or Araclar.tarih(s)
                if hizli:
                    print(hizli)
                    continue
                kod = next((v for k, v in self.h.veri["kodlar"].items()
                            if re.search(rf"\b{re.escape(k)}\b", kucult(s))
                            and re.search(r"kod\w* (ver|göster|getir)", kucult(s))), None)
                if kod:
                    print(kod)
                    continue
                if niyet == "KOD_URET":
                    print(f"{Renk.C}kanka>{Renk.X} {self.m.kod_yaniti(s)}")
                    continue
                if niyet == "MANTIK_OGREN_VE_SOR":
                    yanit = self.m.mantik.isle(s)
                    for c in MantikMotoru.cumlelere(s):
                        for kenar in self.m.cikarim.ayristir(c):
                            self.m.cikarim.ekle(kenar)
                    if yanit:
                        print(f"{Renk.C}kanka>{Renk.X} {yanit}")
                        continue
                cevap, b = self.m.cevapla(s, self.ilerleme)
                if sys.stdout.isatty():
                    print("\r\033[K", end="")
                print(f"{Renk.C}kanka>{Renk.X} {cevap}")
                print(f"{Renk.G}   [{b['tur']} · {b['aday']} aday · "
                      f"eşleşme %{b['guven'] * 100:.0f} · {b['sure']:.1f}s]{Renk.X}")
                if b["tur"] in ("kelime sentezi", "mantıksal çıkarım"):
                    print(f"{Renk.S}   ⚠️ Tahmin ya da birleştirme içerir, doğruluğunu kontrol et.{Renk.X}")
            except (KeyboardInterrupt, EOFError):
                print()
                break
        print("Görüşürüz kanka 👋")


if __name__ == "__main__":
    if os.name == "nt":
        os.system("")  # Windows'ta ANSI renklerini aç
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    Terminal().calistir()
