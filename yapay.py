import json
import os
import random
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HAFIZA_DOSYASI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ai_hafiza.json")
egitim_verisi = []

ARKADASCALAR = [
    "Ooo kanka bu terimi henüz hafıza matrislerime işlemedin ama kulağa tam 24 çekirdekli Xeon sunucumuzda koşturulacak canavar bir proje gibi geliyor! Ne olduğunu bana hızlıca çıtlatsana? 📡",
    "Bak bu kavramı henüz sistem çekirdeğine enjekte etmedin patron! Eğitmek için '/öğret [anahtar] [cevap]' formatıyla bana hemen öğret! 🚀",
    "Kanka emektar i5 bilgisayarımızın işlemcisini yakacak cinsten gizemli bir istek bu! Bana bunun jilet gibi bir tanımını versene. 💻",
    "Format dışı veya bilinmeyen veri algılandı knk! Yoksa yine koddaki while True döngüsünü açık unuttun da potasyum nitrat tozu nöronlarımın arasına mı kaçtı? Bana bunu hemen /öğret! 💥"
]

def hafiza_kaydet():
    try:
        with open(HAFIZA_DOSYASI, "w", encoding="utf-8") as f:
            json.dump({"egitim_verisi": egitim_verisi}, f, ensure_ascii=False, indent=4)
        print("💾 [Hafıza Motoru] Eğitim verileri 'ai_hafiza.json' dosyasına kaydedildi!")
    except (OSError, TypeError) as error:
        print(f"❌ Hafıza dosyası kaydedilemedi: {error}")

def hafiza_yukle():
    global egitim_verisi
    if os.path.exists(HAFIZA_DOSYASI):
        try:
            with open(HAFIZA_DOSYASI, "r", encoding="utf-8") as f:
                veri = json.load(f)
            kayitlar = veri["egitim_verisi"]
            if not isinstance(kayitlar, list):
                raise ValueError("'egitim_verisi' bir liste olmalıdır.")
            if any(
                not isinstance(kayit, list)
                or len(kayit) != 2
                or not all(isinstance(deger, str) for deger in kayit)
                for kayit in kayitlar
            ):
                raise ValueError("Her eğitim kaydı iki metin alanı içermelidir.")
            egitim_verisi = [tuple(kayit) for kayit in kayitlar]
            print(f"🧠 [Hafıza Motoru] {len(egitim_verisi)} eğitim kaydı yüklendi kanka!")
            return True
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"⚠️ Hafıza dosyası okunamadı: {error}")
    return False

def koruma_kontrolu(metin):
    illegaller = ["ddos", "hackle", "saldır", "çökert", "sız", "darkweb", "awazon"]
    for suc in illegaller:
        if suc in metin:
            return "🚨 [KANKA-AI GÜVENLİK FİLTRESİ: UYARI]\nHop dur bakalım deha kanka! Kapıya gelen o Türk Telekom ekiplerini ve o yazılı ihtarları ne çabuk unuttun? Zekamızı kurumsal sistemlere saldırmak için değil, yasal SaaS projelerinde paraya çevireceğiz kanka. Sığınağı tehlikeye atmayalım! 🤝🔐"
    return None

def canli_saat_ver():
    simdi = datetime.now(); saat_str = simdi.strftime("%H:%M:%S"); saat_int = simdi.hour
    if 0 <= saat_int < 6: durum = "Siber sığınakta tam bir gece yarısı operasyonu dönüyor kanka! 24 çekirdekli Xeon fan sesleri dışında çıt yok. Tam kod saati! 📡🌃"
    elif 6 <= saat_int < 12: durum = "Günaydın deha kanka! Güne Proton VPN siber hijyeni ve emektar i5'i uzay üssüne çevirme projeleriyle başlamak için harika bir sabah! 🚀🌅"
    elif 12 <= saat_int < 18: durum = "Tünaydın SaaS patronu! Dev.to analitiğini coşturacak o kodları geliştirmenin tam zamanı. 💻🔥"
    else: durum = "İyi akşamlar kanka! Günün siber bilançosunu çıkarma..."
    return f"📅 Bugün: {simdi.strftime('%d.%m.%Y')} | ⏱️ Canlı Saat: {saat_str}\n\n🤖 Kanka-AI Durum Raporu: {durum}"

def yapay_zekaya_sor(metin):
    for soru, cevap in egitim_verisi:
        if soru == metin:
            return cevap

    if not egitim_verisi:
        return random.choice(ARKADASCALAR)

    try:
        sorular_listesi = [soru for soru, _ in egitim_verisi]
        vectorizer = TfidfVectorizer()
        hafiza_matrisi = vectorizer.fit_transform(sorular_listesi)
        sorgu_matrisi = vectorizer.transform([metin])
        benzerlikler = cosine_similarity(sorgu_matrisi, hafiza_matrisi)[0]
        en_yuksek_benzerlik_idx = max(
            range(len(benzerlikler)),
            key=lambda index: benzerlikler[index],
        )

        if benzerlikler[en_yuksek_benzerlik_idx] > 0.25:
            return egitim_verisi[en_yuksek_benzerlik_idx][1]
    except ValueError as error:
        print(f"⚠️ Eğitim verisi TF-IDF ile işlenemedi: {error}")

    return random.choice(ARKADASCALAR)

if __name__ == "__main__":
    if os.name == "nt":
        os.system("color 0A")
    hafiza_yukle()
    print("\n🎉 [KANKA-AI v3.9] AKTİF PATRON!")
    print("------------------------------------------------------------------")
    print("💡 TF-IDF ve Kosinüs Benzerliği ile hafızadan yanıt aranıyor.")
    print("💡 Öğretilen soru-cevap kayıtları JSON dosyasına kalıcı olarak yazılıyor.")
    while True:
        try:
            soru = input("\n👤 Utku: ").strip()
            if soru.lower() in ['exit', 'quit', 'kapat']:
                print("\n🤖 Kanka-AI uyku moduna geçti. Siber sığınak her zaman güvende patron!"); break
            if not soru: continue
            uyari_mesaji = koruma_kontrolu(soru.lower())
            if uyari_mesaji: print(f"\n🤖 Kanka-AI: {uyari_mesaji}"); continue
            
            if soru.lower().startswith("/kod-ekle"):
                parcalar = soru.split(" ", 2)
                if len(parcalar) >= 3:
                    anahtar = parcalar[1].lower(); enjekte_kod = parcalar[2]
                    kod_blogu = f"\n```python\n# UTKU-AI CANLI KOD MOTORU ÇIKTISI\n# DOSYA ADI: {anahtar}.py\n{enjekte_kod}\n```"
                    egitim_verisi.append((anahtar, kod_blogu)); hafiza_kaydet()
                    print(f"\n🤖 Kanka-AI: Kod motoru aktif! '{anahtar}' hafızaya eklendi kanka!")
                else: print("❌ Hatalı format kanka! Örnek: /kod-ekle socket-kod print('hello world')")
                continue
                
            if soru.lower().startswith("/öğret"):
                parcalar = soru.split(" ", 2)
                if len(parcalar) >= 3:
                    g_kelime = parcalar[1].lower(); h_cumle = parcalar[2]
                    egitim_verisi.append((g_kelime, h_cumle)); hafiza_kaydet()
                    print(f"\n🤖 Kanka-AI: Siber hafıza güncellendi! '{g_kelime}' kaydedildi kanka!")
                else: print("❌ Hatalı format kanka! Örnek: /öğret knk ne oldu kanka?")
                continue
                
            temiz_soru = soru.lower().replace(" ", "").replace("ç", "c").replace("×", "x")
            if temiz_soru in ["saat", "saatkac", "zaman", "tarih"]: print(f"\n🤖 Kanka-AI:\n{canli_saat_ver()}"); continue
            
            sorgu_temiz = soru.lower().replace("×", "x")
            cevap = yapay_zekaya_sor(sorgu_temiz)
            print(f"\n🤖 Kanka-AI:\n{cevap}")
        except (KeyboardInterrupt, EOFError):
            print("\n[!] Siber sığınak acil durum moduna alındı kanka.")
            break
