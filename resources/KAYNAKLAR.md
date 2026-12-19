# resources/: kaynak ve lisans dökümü

Bu klasör depoya girecek, çalışma zamanında gereken ve kaynağı doğrulanmış dosyaları tutar.
Telifi belirsiz test dosyaları buraya konmaz; onlar yerel `assets/` ve `lib-assets/`
klasörlerinde kalır (ikisi de `.gitignore`'da).

| Yol | Kaynak | Lisans / not |
| --- | --- | --- |
| `font/Inter/` | Inter, Rasmus Andersson | SIL Open Font License 1.1 (`font/Inter/OFL.txt`) |
| `font/JetBrains_Mono/` | JetBrains Mono, JetBrains | SIL Open Font License 1.1 (`font/JetBrains_Mono/OFL.txt`) |
| `icons/` | Cam Tüy ikon seti; `sirca_icons*.py` + `build_icons.py` ile üretilir | Projeye ait |
| `logo.png` | Sırça logosu, proje sahibi yapay zekâ aracıyla ürettirdi | Projeye ait; kullanılan aracın kullanım koşulları geçerli |
| `cursor/classic20.png`, `cursor/classic32.png` | İmleç, proje sahibi yapay zekâ aracıyla ürettirdi | Projeye ait; kullanılan aracın kullanım koşulları geçerli |
| `scenes/scene_ui.kvlcm` | Başlangıç ekranı sahnesi | Projeye ait |
| `ornek/kivilcim_imza_1080p.png` | İmza ve örnek görsel (1920×1080), `ornek/imza_uret.py` ile tamamen prosedürel üretildi | Projeye ait |
| `ornek/imza_uret.py` | Görsel üreticisi (Python, numpy + Pillow) | Projeye ait |

## Notlar
- Şimdilik kopya: Kod hâlâ `lib-assets/` ve `assets/` yollarını kullanıyor. Faz 0'daki "varlık
  yolları" adımında kod bu klasöre geçirilecek.
- İmza görselinde bilerek derinlik ipuçları var: uzaklaştıkça pus ve odak bulanıklığı artıyor,
  nesneler yukarı çıkıyor; alçak ve arkadan gelen güneş uzun gölgeler düşürüyor. Bu yüzden
  görsel Fiziksel Katman ve Sanal Işık için de test görseli olarak kullanılabilir.
  Yeniden üretmek için: `python resources/ornek/imza_uret.py` (aynı tohumla aynı görsel çıkar).
