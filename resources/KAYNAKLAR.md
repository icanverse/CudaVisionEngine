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
| `lisanslar/` | Üçüncü taraf lisans metinleri (`tools/lisans_topla.py` toplar) | Her dosya kendi lisansı |
| `simge/` | Program simgesi ve mağaza logosu; `sirca_kus/referans/sirca_kus_gemini_169_kivilcim.jpg` görselinden kesildi (`tools/simge_uret.py`) | Projeye ait; Gemini koşulları geçerli |
| `scenes/scene_ui.kvlcm` | Başlangıç ekranı sahnesi | Projeye ait |
| `lensfun/*.xml` | Lensfun lens veritabanı, Lensfun katkıcıları; https://github.com/lensfun/lensfun, `data/db`, commit `4305b30012fc9fff7fe167dafd140116837be698` | CC BY-SA 3.0 (`lensfun/COPYING.CC_BY-SA_3.0`). Dosyalar değiştirilmedi. Yalnızca veri alındı, Lensfun kütüphanesinin kodu kullanılmıyor. Dosyalar değiştirilirse aynı lisansla ve değiştirildiği belirtilerek dağıtılmalıdır |
| `eklentiler/kivilcim.lens/ikonlar/` | Perspektif, bozulma, lens profili ve gürültü ikonları | Projeye ait |
| `kus/bas.png` | Kuş yardımcının başı, `logo.png`den kesildi | Projeye ait; logonun koşulları geçerli |
| `kus/ozellikler.kvlcm-kus` | Kuş yardımcının özellik kataloğu | Projeye ait. Modeli (depoda yok) multilingual-e5-small'dan türetilir: Liang Wang ve ark., https://huggingface.co/intfloat/multilingual-e5-small, MIT; dağıtılırken lisans metni eklenmelidir |
| `sirca_kus/` | Sırça kuşu: imza görseli (proje sahibi Gemini ile ürettirdi), Blender modeli ve videosu (`sirca_kus_uret.py` ile prosedürel) | Projeye ait; imza görselinde Gemini koşulları geçerli |

### sirca_kus/
Sırça hem cam hem bir kuş adı. İmza görseli, proje sahibinin Gemini ile ürettiği görseldir
(aşağıdaki `referans/`). Blender modeli ve videosu bu görsele göre betikle kurulur: kehribar cam
gövde (göğüs sarı-altın, baş tepesi ve sırt kırmızı-turuncu), koyu kırmızı ve kat kat tüylerden
kanatlar, açık renkli uzun kuyruk. Uçuşta kuşun çevresinde akan kıvılcım şeritleri ve parçacıklar
dolanır. Blender tarafındaki her şey (sahne, bokeh, kıvılcımlar dahil) betikle üretilir; dış varlık
kullanılmaz.

| Dosya | İçerik |
| --- | --- |
| `sirca_kus_uret.py` | Üretici betik: model, malzeme, animasyon, kıvılcım akışları, sahne, render |
| `sirca_kus_ucus_1080p.png` | Uçuş pozundan tek kare, 1920×1080 |
| `sirca_kus_dongu_1080p.mp4` | Kesintisiz dönen 2 saniyelik kanat çırpma videosu, kıvılcım akışlarıyla, 1080p 30 fps |
| `dongu_512/kus_####.png` | Şeffaf zeminli 512×512 kare dizisi (60 kare, kıvılcımlar dahil); başlangıç ekranı için |
| `sirca_kus.glb` | Uçuş pozu, animasyonlu glTF (yüksek detay) |
| `sirca_kus_tunek.glb` | Tünek pozu (kanatlar kapalı), kuş + cam dal + yapraklar, statik glTF |
| `sirca_kus.obj` | Uçuş pozu, ~26 bin üçgene sadeleştirilmiş statik model (Kıvılcım'ın OBJ okuyucusu üçgen bekler; motorda BVH olmadığı için hafif tutuldu) |
| `sirca_kus_ucus.blend`, `sirca_kus_tunek.blend` | Blender kaynak dosyaları |
| `sirca_kus_imza_gemini_1080p.png` | İmza görseli, 1920×1080: `referans/sirca_kus_gemini_169_kivilcim.jpg` (meşe dalı, kıvılcım akışları) küçültüldü, sağ alttaki görünür filigran çevre dokusuyla kapatıldı | Projeye ait; Gemini koşulları geçerli, SynthID içerir |
| `referans/sirca_kus_gemini_169_kivilcim.jpg` | Proje sahibinin Gemini ile ürettiği revize 16:9 sürüm (2000×1125): meşe dalı, dala sarılan kıvılcım akışları | Projeye ait; Gemini koşulları geçerli |
| `referans/sirca_kus_gemini_169.jpg` | Proje sahibinin Gemini ile ürettiği 16:9 sürüm (2000×1125), çayır sahnesi | Projeye ait; Gemini koşulları geçerli |
| `referans/genislet.py` | Kare görseli 16:9'a genişletme betiği (eski yol; artık gerekmiyor) | Projeye ait |
| `referans/sirca_kus_gemini.webp` | Proje sahibinin Gemini ile ürettiği Sırça kuşu görseli (752×753); stil hedefi ve geçici imza | Projeye ait; Google Gemini kullanım koşulları geçerli, görünür filigran ve SynthID içerir |
| `cam_tuy/` | Önceki yüzeyli "Cam Tüy" sürümü (ikon diliyle uyumlu alternatif): kendi betiği, modeli ve görseli |

Yeniden üretmek için (proje kökünden; Blender 4.2 gerekir, adımlar isteğe bağlı):

```text
blender -b -P resources/sirca_kus/sirca_kus_uret.py -- resources/sirca_kus model,ucus_kare,video,dongu
```

Aynı tohumla aynı sonuç çıkar. Render NVIDIA OptiX ile yapılır, yoksa CUDA ya da CPU kullanılır.
`imza` adımı Blender'da tünek pozunu çizer (`sirca_kus_imza_1080p.png`); asıl imza Gemini görseli olduğu
için varsayılan olarak çalıştırılmaz. Hızlı deneme için sona `onizleme` eklenir (960×540, düşük örnek).

## Notlar
- Şimdilik kopya: Kod hâlâ `lib-assets/` ve `assets/` yollarını kullanıyor. Faz 0'daki "varlık
  yolları" adımında kod bu klasöre geçirilecek.
- Başlangıç ekranındaki canlı kuş için `dongu_512/` kareleri hazır; uygulamaya bağlanması ayrı bir adım.
