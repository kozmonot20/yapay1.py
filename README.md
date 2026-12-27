# Kanka-AI

**Kanka-AI** is a lightweight assistant that runs in a Turkish-language command line and stores taught question-and-answer pairs in persistent JSON memory. It vectorizes text using TF-IDF and uses cosine similarity to select the closest match in its memory. Its style retains the playful “cyber shelter / buddy” persona.

## Features

- Turkish terminal interface and friendly assistant personality
- Persistent question-and-answer memory created with the `/öğret` command
- Store code snippets under keywords with the `/kod-ekle` command
- Answer similar questions using TF-IDF and cosine similarity
- Store training data only in the `ai_hafiza.json` file
- Display the date and time; optional green text in the Windows terminal

## Requirements and Installation

- Python 3
- scikit-learn

```bash
pip install scikit-learn
python yapay.py
```

## Commands

| Command | Description | Example |
|---|---|---|
| `/öğret <soru> <cevap>` | Adds a question-and-answer pair to memory. | `/öğret merhaba Merhaba kanka!` |
| `/kod-ekle <anahtar> <kod>` | Stores a code snippet under a keyword. | `/kod-ekle selam print("Merhaba")` |
| `saat` | Displays the current date and time. | `saat` |
| `kapat` | Closes the assistant. | `kapat` |

`exit` and `quit` can also be used to exit. Entries are written to the `ai_hafiza.json` file in the same directory as the script.

## Example Usage

First, teach the assistant a few facts:

```text
👤 Utku: /öğret merkez nerede Toplanma noktası okul bahçesidir.
🤖 Kanka-AI: Cyber memory updated! 'merkez' has been saved, buddy!
👤 Utku: merkez
🤖 Kanka-AI: The meeting point is the schoolyard.
```

Similar questions are also compared with the training questions in memory. If no answer is found, the assistant responds in its cyber-shelter style. You can also retrieve code stored with `/kod-ekle` later by entering its keyword.


🤖 Kanka-AI v5.0

Kanka-AI, tamamen Türkçe çalışan, terminal tabanlı, %100 offline ve donanımı yormadan (GPU gerektirmeden, fanları bile açtırmadan) kendi kendine öğrenip muhakeme yapabilen hafif bir bilişsel yapay zeka asistanıdır.
Ağır derin öğrenme kütüphaneleri (PyTorch, Transformers vb.) yerine; SVD kelime vektörleri, otomatik bilgi grafiği (Knowledge Graph), çok adımlı gezinme (multi-hop reasoning) ve olasılıksal kelime sentezi kullanarak kendi hafızasından özgün yanıtlar üretir.

✨ Temel Özellikler

• Zero-Fan & %100 Offline Mimari: Ekran kartı gerektirmez, internet bağlantısı veya harici API kullanmaz. Tek CPU çekirdeğinde düşük kaynak tüketimiyle çalışır.
• SVD Kelime Vektörleri (Word Embeddings): Öğretilen metinlerden kelimelerin birlikte geçme (co-occurrence) matrisini çıkarır ve eş anlamlı/yakın kavramları matematiksel olarak kendi keşfeder.
• Otomatik Bilgi Grafiği & Multi-Hop Çıkarım: Cümleleri (Özne, İlişki, Nesne) düğümlerine ayırarak kavramlar arası 2 adımlı bağlantılar kurar.
• Kelime Bazlı Yaratıcı Sentez (Zero "Bilmiyorum" Motoru): Birebir eşleşme bulamadığında bile soruyu kelime bazında analiz eder, vektör uzayındaki yakın kavramları birleştirerek mantıklı yanıtlar sentezler.
• Toplu Metin & Wikipedia Öğrenme (/metin-ogren): Uzun makaleleri, ders notlarını veya Wikipedia metinlerini otomatik temizleyip tek komutla hafızasına (ai_hafiza.json) kazır.
• Zihin Röntgeni (/graf): Herhangi bir kelimenin zihin haritasındaki bağlantılarını ve vektör uzayındaki en yakın komşularını görselleştirir.
• Yerleşik Araçlar: Güvenli (ast tabanlı) doğal dil matematik çözücü, tarih/saat sorgulama ve kod parçacığı depolama (/kod-ekle, /kod).

🛠️ Kurulum

Sistem yalnızca hafif bilimsel Python kütüphanelerine ihtiyaç duyar:
bash
git clone https://github.com/kozmonot20/yapay1.py.git
cd yapay1.py
pip install numpy scipy scikit-learn
python yapay.py
Kodu dikkatli kullanın.

🎮 Komutlar


Komut	Açıklama	Örnek Kullanım
/öğret <soru> | <cevap>
	Hafızaya doğrudan soru-cevap çifti ekler.	/öğret merkez nerede | Toplanma noktası siber sığınak.
/metin-ogren <dosya.txt>
	Uzun bir .txt dosyasını okuyup cümlelere böler ve tüm modeli günceller.	/metin-ogren bilgi_paketi.txt
/graf <kelime>
	Kelimenin bilgi grafiği bağlantılarını ve en yakın vektör komşularını gösterir.	/graf algoritma
/kod-ekle <anahtar> | <kod>
	Kod parçacığını anahtar kelime altında kaydeder.	/kod-ekle selam | print("Merhaba Kanka!")
/kod <anahtar>
	Kaydedilmiş kod parçacığını geri çağırır.	/kod selam
/butce <saniye>
	Yanıt üretme ve aday arama düşünme süresini ayarlar (varsayılan: 3.5s).	/butce 2
/yardim
	Tüm komutların özet listesini ekrana getirir.	/yardim
kapat / exit
	Asistanı güvenli bir şekilde kapatır.	kapat


🧠 Örnek Kullanım (X-Ray & Sentez Modu)

Kodu Göster
Diyagram SVG'sini indir

📂 Proje Yapısı

• yapay.py — Tüm NLP motoru, SVD vektör uzayı, bilgi grafiği ve terminal arayüzünü içeren ana uygulama.
• ai_hafiza.json — Öğretilen cümlelerin, kodların ve çıkarılan ilişkilerin saklandığı kalıcı yerel hafıza dosyası.

📄 Lisans

Bu proje MIT Lisansı altında açık kaynak olarak sunulmaktadır.
