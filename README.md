# Kanka-AI

**Kanka-AI**, Türkçe komut satırında çalışan, öğretilen soru-cevap çiftlerini kalıcı JSON hafızasında saklayan hafif bir asistandır. Sorulara yanıt bulmak için TF-IDF ile metinleri vektörlere dönüştürür ve Kosinüs Benzerliği kullanarak hafızadaki en yakın eşleşmeyi seçer. Üslubu, eğlenceli “siber sığınak / kanka” karakterini korur.

## Özellikler

- Türkçe terminal arayüzü ve samimi asistan üslubu
- `/öğret` komutuyla kalıcı soru-cevap hafızası oluşturma
- `/kod-ekle` komutuyla kod parçalarını anahtar sözcükle saklama
- TF-IDF ve Kosinüs Benzerliği ile benzer sorulara yanıt verme
- `ai_hafiza.json` dosyasında yalnızca eğitim verilerini saklama
- Tarih ve saati gösterme; Windows terminalinde isteğe bağlı yeşil renk

## Gereksinimler ve kurulum

- Python 3
- scikit-learn

```bash
pip install scikit-learn
python yapay.py
```

## Komutlar

| Komut | Açıklama | Örnek |
|---|---|---|
| `/öğret <soru> <cevap>` | Hafızaya soru-cevap çifti ekler. | `/öğret merhaba Merhaba kanka!` |
| `/kod-ekle <anahtar> <kod>` | Kod parçasını bir anahtar sözcükle saklar. | `/kod-ekle selam print("Merhaba")` |
| `saat` | Güncel tarih ve saati gösterir. | `saat` |
| `kapat` | Asistanı kapatır. | `kapat` |

`exit` ve `quit` de kapatma komutu olarak kullanılabilir. Kayıtlar, betiğin bulunduğu klasördeki `ai_hafiza.json` dosyasına yazılır.

## Örnek kullanım

Önce asistanı birkaç bilgiyle öğretin:

```text
👤 Utku: /öğret merkez nerede Toplanma noktası okul bahçesidir.
🤖 Kanka-AI: Siber hafıza güncellendi! 'merkez' kaydedildi kanka!
👤 Utku: merkez
🤖 Kanka-AI: Toplanma noktası okul bahçesidir.
```

Benzer bir soru da hafızadaki eğitim sorularıyla karşılaştırılır. Yanıt bulunamazsa asistan siber sığınak üslubunda bir geri dönüş mesajı verir. `/kod-ekle` ile saklanan kodu da daha sonra anahtar kelimesini yazarak çağırabilirsiniz.
