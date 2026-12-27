#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kanka-AI v5.0 - offline, CPU dostu Türkçe terminal asistanı.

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
# True yaparsan 2-gram sıçraması açılır: daha yaratıcı ama sık sık yanlış cümle kurar.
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
açıkla bilgi ver iyi hangisi nerede nereden nereye neyi neye misin mısın musun müsün lazım gerek kanka aga abi ya""".split())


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


# ─────────────────── Katman 3: n-gram + beam search ──────────────────────
class NGram:
    def __init__(self, cumleler):
        self.t = {n: defaultdict(Counter) for n in (1, 2, 3)}
        self.baslar = []
        for c in cumleler:
            w = ["<s>", "<s>", "<s>"] + c.split() + ["</s>"]
            self.baslar.append(tuple(w[3:5]))
            for n in (1, 2, 3):  # 2-, 3- ve 4-gram
                for i in range(3, len(w)):
                    self.t[n][tuple(w[i - n:i])][w[i]] += 1

    def sonraki(self, dizi):
        d = ["<s>"] * 3 + dizi
        aday = {}
        for n, agirlik in ((3, 0.7), (2, 0.3)):
            c = self.t[n].get(tuple(d[-n:]))
            if c:
                top = sum(c.values())
                for w, a in c.items():
                    aday[w] = aday.get(w, 0) + agirlik * a / top
        # 2-gram sıçraması: yalnızca anlamlı (uzun, bağlaç olmayan) kelimeden.
        if SICRAMA and dizi and len(dizi[-1]) > 4 and kucult(dizi[-1]) not in DURAK:
            c = self.t[1].get((dizi[-1],))
            if c:
                top = sum(c.values())
                for w, a in c.items():
                    aday[w] = aday.get(w, 0) + 0.1 * a / top
        return aday

    def beam(self, kelime_puani, son, genislik=8, sicaklik=0.3, tohumlar=None):
        kaynak = tohumlar or [list(b) for b in self.baslar]
        isinlar = [(0.0, list(b)) for b in random.sample(kaynak, min(genislik, len(kaynak)))]
        biten = []
        for _ in range(32):
            if time.perf_counter() > son or not isinlar:
                break
            yeni = []
            for skor, dizi in isinlar:
                for w, p in self.sonraki(dizi).items():
                    if w == "</s>":
                        biten.append(" ".join(dizi))
                        continue
                    s = skor + math.log(p) + 0.4 * kelime_puani(w) + sicaklik * random.random()
                    yeni.append((s, dizi + [w]))
            isinlar = heapq.nlargest(genislik, yeni, key=lambda x: x[0])
        return biten


class Motor:
    BAGLAC = ("Ayrıca", "Bununla bağlantılı olarak", "Buna ek olarak")

    def __init__(self, hafiza):
        self.h = hafiza
        self.gecmis = deque(maxlen=5)
        self.butce = 3.5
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

    def sentezle(self, agirlik, ilk, qv, son, ilerleme):
        """Kritik kelimelerden dallanan beam search ile cümleler arası harman."""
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
        model = NGram([self.cumleler[i] for i in havuz])
        dallar = []  # cümlenin, kritik kelimede biten baş kısmı
        for i in havuz:
            w = self.cumleler[i].split()
            for j, kelime in enumerate(w[:-1]):
                if set(kavramlar(kelime)) & set(tohum):
                    dallar.append(w[:j + 1])
        if not dallar:
            return None
        asil = set(self.cumleler)
        sozcukler = {i: " " + self.cumleler[i] + " " for i in havuz}
        adaylar, son_cizim = {}, 0
        while time.perf_counter() < son:
            for metin in model.beam(lambda w: float(bool(set(kavramlar(w)) & set(tohum))),
                                    son, random.randint(6, 20), random.uniform(0.1, 1.5), dallar):
                w = metin.split()
                if metin in asil or metin in adaylar or not 5 <= len(w) <= 22:
                    continue
                if len(set(map(kucult, w))) < len(w) or not metin.endswith("."):
                    continue
                # Gerçek harman: baş ve son farklı cümlelerden, en az 3'er kelime.
                bas = {i for i in havuz if " " + " ".join(w[:3]) + " " in sozcukler[i]}
                kuyruk = {i for i in havuz if " " + " ".join(w[-3:]) + " " in sozcukler[i]}
                if not bas or not kuyruk or bas & kuyruk:
                    continue
                ks = set(kavramlar(metin))
                adaylar[metin] = (sum(a for k, a in tohum.items() if k in ks)
                                  / sum(agirlik.values())
                                  + 0.3 * float(self.uzay.vektor(sorted(ks)) @ qv)
                                  - 0.01 * len(w))
            if time.perf_counter() - son_cizim > 0.15:
                son_cizim = time.perf_counter()
                ilerleme(f"🧵 Kelimeler harmanlanıyor: {len(adaylar)} melez aday...")
        if adaylar:
            metin = max(adaylar, key=adaylar.get)
            return f"Aklımdakileri harmanlayınca: {metin}", "kelime sentezi", len(adaylar)
        # temiz ek yeri yoksa iki (yakın derecede ilgili) bilgiyi köprüyle bağla
        if len(havuz) > 1 and dikkat_puani(havuz[1]) >= 0.6 * dikkat_puani(havuz[0]):
            a, b = havuz[0], havuz[1]
            return (f"Kanka şöyle bağlayayım: {self.cumleler[a]} "
                    f"Bununla ilgili bir de şu var: {self.cumleler[b]}"), "kelime sentezi", len(havuz)
        return (f"Tam karşılığı yok ama en yakın ipucum şu kanka: {self.cumleler[havuz[0]]}",
                "mantıksal çıkarım", 1)

    # ── ilk tarama ──
    def ortusme(self, q, ks):
        payda = sum(self.uzay.idf.get(k, 3) for k in q)
        return sum(self.uzay.idf.get(k, 3) for k in q & ks) / payda if payda else 0

    def cevapla(self, soru, ilerleme=lambda *a: None):
        basla = time.perf_counter()
        son = basla + self.butce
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
            sonuc = self.sentezle(agirlik, ilk, qv, son, ilerleme) if agirlik else None
            if sonuc:
                metin, tur, aday = sonuc
                if bilinmeyen:
                    tur = "mantıksal çıkarım"
                    not_ = ", ".join(f"\"{w}\"≈\"{self.graf.yuzey.get(tahmin[w], tahmin[w])}\""
                                     if w in tahmin else f"\"{w}\"" for w in bilinmeyen)
                    metin = f"(Tam bilmediğim: {not_}) {metin}"
                return bitir(metin, tur, aday)
            anahtar = bilinmeyen[0] if bilinmeyen else next(iter(kel), "bu")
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
            puanla(self.cumleler[i], [i], "doğrudan bilgi", 0.08)
        for a in havuz[:12]:
            for b in havuz:
                if a == b:
                    continue
                ortak = self.graf.cumle_kavram[a] & self.graf.cumle_kavram[b]
                # İkinci cümle ya soruyla ilgili ya da ilk cümleye graftan bağlı olmalı.
                bagli = ortak and (b in ilgili or kopru.get(b, (None,))[0] == a)
                for bag in self.BAGLAC:
                    ikinci = self.cumleler[b]
                    puanla(f"{self.cumleler[a]} {bag}: {ikinci}", [a, b],
                           "graf bağlantısı", 0.1 * (b in ilgili) if bagli else -1.0)

        # Aday grubu 2: süre dolana kadar 3/4-gram beam search.
        model = NGram([self.cumleler[i] for i in havuz])
        asil = {self.cumleler[i]: i for i in havuz}
        puan_onbellek = {}

        def kelime_puani(w):
            if w not in puan_onbellek:
                ks = kavramlar(w)
                puan_onbellek[w] = (1.0 if set(ks) & arama else
                                    max(float(self.uzay.vektor(ks) @ qv), 0))
            return puan_onbellek[w]

        tur_sayisi, simule, son_cizim = 0, 0, 0
        while time.perf_counter() < son:
            for metin in model.beam(kelime_puani, son, genislik=random.randint(6, 24),
                                    sicaklik=random.uniform(0.1, 1.5)):
                simule += 1
                if metin in asil:
                    continue
                w = set(metin.split())
                kaynak = heapq.nlargest(2, havuz, key=lambda i: len(
                    w & set(self.cumleler[i].split())))
                puanla(metin, kaynak, "n-gram sentezi", -0.08)  # sentez risklidir
            tur_sayisi += 1
            simdi = time.perf_counter()
            if simdi - son_cizim > 0.15:
                son_cizim = simdi
                ilerleme(f"🧠 {len(adaylar)} farklı aday, {simule} ışın sonucu "
                         f"({simdi - basla:.1f}s)...")

        metin, (puan, tur) = max(adaylar.items(), key=lambda x: x[1][0])
        self.gecmis.append(q or baglam)
        return metin, {"tur": tur, "aday": len(adaylar), "isin": simule,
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


# ───────────────────────────── Terminal arayüzü ──────────────────────────
class Terminal:
    YARDIM = """
  /öğret <soru> | <cevap>     yeni bilgi öğret
  /metin-ogren <dosya.txt>    metin dosyasından öğren
  /kod-ekle <anahtar> | <kod> kod sakla (çok satır için \\n yaz)
  /kod [anahtar]              kodu göster / listele
  /graf <kelime>              X-Ray: kavram ağı ve yakın kelimeler
  /butce <saniye>             düşünme süresi (0.5 - 5)
  /yardim, /cikis"""

    def __init__(self):
        self.h = Hafiza()
        self.m = Motor(self.h)

    @staticmethod
    def ilerleme(msg):
        if sys.stdout.isatty():
            print(f"\r\033[K{Renk.G}{msg}{Renk.X}", end="", flush=True)

    def komut(self, satir):
        ad, _, arg = satir.partition(" ")
        ad, arg = kucult(ad).replace("ö", "o").replace("ü", "u").replace("ç", "c").replace("ğ", "g").replace("ı", "i"), arg.strip()
        v = self.h.veri
        if ad in ("/cikis", "/exit", "/q"):
            return False
        if ad == "/ogret":
            s, _, c = (x.strip() for x in arg.partition("|"))
            if not s or not c:
                print("Kullanım: /öğret soru | cevap")
                return True
            v["qa"] = [p for p in v["qa"] if kelimeler(p[0]) != kelimeler(s)] + [[s, c]]
            self.h.cumle_ekle(cumlelere_bol(c))
            self.h.kaydet()
            self.m.egit()
            print("✅ Öğrendim, matrisler güncellendi.")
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
        print(f"{Renk.C}🤖 Kanka-AI v5.0 hazır · {len(self.m.cumleler)} cümle · "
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
                hizli = Araclar.matematik(s) or Araclar.tarih(s)
                if hizli:
                    print(hizli)
                    continue
                kod = next((v for k, v in self.h.veri["kodlar"].items()
                            if re.search(rf"\b{re.escape(k)}\b", kucult(s))
                            and "kod" in kucult(s)), None)
                if kod:
                    print(kod)
                    continue
                cevap, b = self.m.cevapla(s, self.ilerleme)
                if sys.stdout.isatty():
                    print("\r\033[K", end="")
                print(f"{Renk.C}kanka>{Renk.X} {cevap}")
                print(f"{Renk.G}   [{b['tur']} · {b['aday']} aday · "
                      f"eşleşme %{b['guven'] * 100:.0f} · {b['sure']:.1f}s]{Renk.X}")
                if b["tur"] in ("n-gram sentezi", "kelime sentezi", "mantıksal çıkarım"):
                    print(f"{Renk.S}   ⚠️ Tahmin/harman içerir, doğruluğunu kontrol et.{Renk.X}")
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