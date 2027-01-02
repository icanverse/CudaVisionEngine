# Sırça eklentileri: yazar rehberi (motor API 1)

Bir eklenti, içinde `eklenti.kvlcm-eklenti` manifesti bulunan bir klasördür. Sırça açılışta iki yerden yükler:

- Programla gelen: `<program>/resources/eklentiler/<klasör>/`
- Kullanıcının kurduğu: `%APPDATA%/Sirca/eklentiler/<klasör>/` (Linux: `~/.config/sirca/eklentiler/`).
  `KIVILCIM_EKLENTILER` ortam değişkeni bu klasörü değiştirir (geliştirme ve test için).

Hatalı bir eklenti uygulamayı çökertmez. Eklenti "hatalı" ya da "devre dışı" işaretlenir ve
nedeni günlüğe yazılır. `KivilcimHeadless --eklentiler` kurulu eklentileri, ayarları ve
içerikleri listeler; ön ayarları da okuyup denetler.

## Kurma, kapatma, kaldırma

Arayüzde: karşılama ekranındaki **Eklentiler** sekmesi, Tercihler › Eklentiler ya da çalışma
alanında Filtreler › Eklentileri yönet.

- **Kurma:** Klasörden ya da zip'ten yapılır. Paket kullanıcı klasörüne `<kimlik>/` adıyla kopyalanır.
  - Yeni eklenti hemen yüklenir.
  - Aynı kimliğin yeni sürümü yeniden başlatınca yüklenir.
- **Kapatma:** Yeniden başlatınca geçerli olur. Tercih kullanıcı klasöründeki
  `eklenti_durumu.kvlcm` dosyasında saklanır. Yerleşik eklenti kapatılamaz.
- **Kaldırma:** Yalnızca kullanıcı eklentileri kaldırılabilir. Klasör Geri Dönüşüm Kutusu'na
  taşınır; ayarlar yeniden başlatınca kalkar.
- **Yeniden tara:** Klasöre elle kopyalanan paketleri yükler.
- **Keşfet:** Eklenti deposunun katalogundan kurma ve güncelleme. Ağa yalnızca Keşfet açılınca ve
  "Yenile"ye basınca çıkılır (yalnızca https). İndirilen zip ve açılan paket katalogdaki özetlerle
  doğrulanır. `KIVILCIM_KATALOG` ortam değişkeni başka bir katalog adresi ya da yerel dosya gösterir.

Başsız motordan:

```text
KivilcimHeadless --eklenti-kur <klasör|zip>
KivilcimHeadless --eklenti-kaldir <kimlik>
KivilcimHeadless --eklenti-kapat <kimlik>
KivilcimHeadless --eklenti-ac <kimlik>
KivilcimHeadless --katalog-oku [adres|dosya]             # Keşfet'in göreceği liste
KivilcimHeadless --katalog-kur <kimlik> [adres|dosya]    # katalogdan indir, doğrula, kur
KivilcimHeadless --katalog-uret <eklentiler> <çıktı>     # yayımlama: zip'ler + katalog.kvlcm
```

## Kademeler

| KADEME | Ne getirir | Kod çalıştırır mı |
| --- | --- | --- |
| `icerik` | ön ayar, LUT, betik, materyal, fırça ucu | Hayır |
| `cekirdek` | CUDA çekirdeğiyle yeni ayar ya da sayfa geçişi (ARKA_UC cuda gerekir) | Yalnızca ekran kartında, verilen görüntüde |
| `betik` | Arayüz öğeleri (menü, alt bar, panel, sayfa arası, dışa aktarma) ve belge işlemleri | Evet, betik dilinde ve sınırlı: ağ yok; yalnızca açık belge, kendi klasörü ve kullanıcının seçtiği dosyalar |
| `yerel` | DLL | Bu sürümde desteklenmiyor |

## Manifest

Satır tabanlı .kvlcm biçimindedir:

- Her satırın ilk sözcüğü komut kelimesidir.
- Boşluk içeren değerler "çift tırnak" içine yazılır.
- `#` ile başlayan kısım yorumdur.

```text
KVLCM_EKLENTI 1
KIMLIK com.ornek.film             # ters alan adı: küçük harf, rakam, _ ve .
AD "Film efektleri" "Film effects"
ACIKLAMA "Türkçe açıklama" "English description"
SURUM 1.0.0
MOTOR_API 1
KADEME cekirdek
ARKA_UC cuda
YAYINCI "Örnek"
OZET <sha256>                     # isteğe bağlı paket özeti
IMZA <imza>                       # mağaza paketleri için; henüz doğrulanmıyor
IKON ikonlar/film.png             # isteğe bağlı eklenti ikonu
LISANS MIT                        # isteğe bağlı SPDX lisans kimliği (Eklentiler sekmesinde görünür)
BETIK betik/ana.kvlcm-betik       # yalnızca KADEME betik'te, zorunlu
```

İkonun beyaz ve şeffaf arka planlı bir PNG olması gerekir (64 px önerilir), çünkü Sırça
ikonu temanın rengiyle boyar. İkon verilmezse kademeye göre varsayılan ikon kullanılır.

### Uygulama özelliği (OZELLIK)

`OZELLIK sunum` uygulamada hazır duran sunum araçlarını (tam ekran gösterim, müzik ve sayfa sesleri,
sayfa geçişleri, Sunum ayarları) görünür yapar. Her kademede yazılabilir; bu sürümdeki adlar `sunum` ve
`birlestirme`'dir (odak birleştirme).
Eklenti kapatılınca araçlar gizlenir, belgelerdeki sunum verisi silinmez.

### Ayar (KADEME cekirdek)

```text
AYAR film_greni "Film greni" "Film grain"
  ACIKLAMA "Özellikler panelinde görünen açıklama" "Description"
  KAYNAK kernels/film.cu           # paket içi göreli yol
  GIRIS filmGreni                  # extern "C" __global__ çekirdeğin adı
  IKON ikonlar/gren.png            # isteğe bağlı; yoksa eklentinin ikonu
  PARAMETRE miktar "Miktar" "Amount" 0 0 1 "%.2f"   # anahtar, ad, nötr, en az, en çok, biçim
SON
```

Ayarın tam kimliği `<eklenti kimliği>/<ayar>` biçimindedir, örneğin `com.ornek.film/film_greni`.
Proje dosyası ayarları bu kimlik ve parametre anahtarlarıyla saklar. Bu yüzden yayımlandıktan
sonra kimliği ve anahtarları değiştirmeyin.

- En çok 32 parametre olabilir.
- Biçim dizgesi tek bir `%f` içermelidir; `%+.0f` gibi işaretli biçim de olur.
- Nötr değerdeki ayar atlanır: hiç çalıştırılmaz.

Sayı dışındaki parametreler ve isteğe bağlı satırlar:

| Satır | Anlamı |
| --- | --- |
| `EGRI <anahtar> "Ad" "Name" <ton\|renk\|duz>` | Eğri. `ton`: köşegen etkisizdir. `renk`: yatay eksen renk çemberi, 0.5 etkisizdir. `duz`: 0-1 ekseni, 0.5 etkisizdir |
| `RENK <anahtar> "Ad" "Name" "#rrggbb"` | Renk seçici; yazılan renk varsayılandır (tırnaksız `#` yorum başlatır) |
| `LUT <anahtar> "Ad" "Name"` | LUT seçici ve galeri |
| `GRUP "Ad" "Name"` | Sonraki parametreleri bir sekmede toplar |
| `NOKTASAL` | Ayar her pikseli yalnızca kendi rengine bakarak değiştirir. Bu ayarlar "Ayarları LUT olarak kaydet"e girer; konuma ya da komşu piksele bakıyorsa yazmayın |
| `GORUNUM <seviyeler\|renk_araliklari>` | Hazır düzenleyici: histogramlı seviyeler (her grupta siyah, gama, beyaz, çıkış siyahı, çıkış beyazı) ya da 8 renk aralığı (her grupta 8 parametre) |

Yalnızca eğrilerden oluşan ayarda her eğri bir sekmedir. Tam örnek: `kivilcim.renk` paketi.

Aralığı 0-1 ve biçimi `"%.0f"` olan sayı parametresi kaydırıcı yerine aç / kapat düğmesi olarak çizilir;
çekirdek 0 ya da 1 alır. Örnek: `kivilcim.lens` paketindeki `kirp`.

`GORUNUM lens_profili` programla gelen `kivilcim.lens` paketine özeldir: düzenleyici, lens katsayılarını
paketin parametre anahtarlarına yazar. Kendi ayarınızda kullanmayın.

Özellikler panelindeki kaydırıcılar parametre tanımlarından otomatik üretilir; eklenti arayüz kodu yazmaz.

### Çekirdek sözleşmesi

Derleyici `kivilcim_eklenti.cuh` başlığını kaynağın başına kendisi ekler:

```cpp
struct KvImage  { float* data; const float* source; int width, height, channels; };
struct KvParams { float values[32]; int count; /* eğri, renk ve LUT tabloları */ };

extern "C" __global__ void filmGreni(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;          // bu iş parçacığının pikseli
    float3 c = kvLoad(image, x, y);             // kaynaktan oku (kenarda sınırlanır)
    float m = params.values[0];                 // PARAMETRE sırasıyla
    kvStore(image, x, y, make_float3(c.x + m, c.y + m, c.z + m));
}
```

Görüntünün yapısı:

- Biçim float RGB'dir.
- Satır 0 alt kenardır.
- Değerler 0-1 aralığındadır ama sınırlanmaz.

Komşu pikselleri `source`'tan (ya da `kvLoad` ile) okuyun, sonucu `data`'ya yazın.

Hazır yardımcılar:

- `kvLuma(c)`: parlaklık
- `kvHash(x, y, tohum)`: konuma bağlı sözde rastgele sayı (0-1)
- `kvHas(params, i)`: i. parametrede (eğri, renk, LUT) kullanıcı değeri var mı
- `kvCurve(params, i, x)`: eğrinin x'teki değeri; eğri etkisizse x. Renk ve düz eğride
  `kvCurve(params, i, x, 0.5f)` yazın (etkisizken dönecek değer)
- `kvColor(params, i)`: renk (float3, 0-1)
- `kvLut(params, i, c)`: rengin LUT'taki karşılığı; LUT yoksa c

```text
AYAR renkli_egri "Renkli eğri" "Tinted curve"
  KAYNAK kernels/renkli.cu
  GIRIS renkliEgri
  NOKTASAL
  EGRI egri "Eğri" "Curve" ton
  RENK renk "Renk" "Color" "#ffffff"
  PARAMETRE miktar "Miktar" "Amount" 1 0 1 "%.2f"
SON
```

```cpp
extern "C" __global__ void renkliEgri(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float3 c = kvLoad(image, x, y);
    const float3 tint = kvColor(params, 1);
    const float m = params.values[2];
    kvStore(image, x, y, make_float3(c.x + (kvCurve(params, 0, c.x) * tint.x - c.x) * m,
                                     c.y + (kvCurve(params, 0, c.y) * tint.y - c.y) * m,
                                     c.z + (kvCurve(params, 0, c.z) * tint.z - c.z) * m));
}
```

Kaynak ilk kullanımda NVRTC ile derlenir; derleme hatası NVRTC günlüğüyle bildirilir.

### Sayfa geçişi (KADEME cekirdek)

```text
GECIS perde "Perde" "Curtain"
  KAYNAK kernels/perde.cu
  GIRIS perde                      # extern "C" __global__ void perde(KvTransition t, KvParams params)
  SURE 0.9                         # önerilen süre, saniye (0.1-10)
  YONLU                            # isteğe bağlı: kullanıcı yön seçer
  PPTX split                       # isteğe bağlı PowerPoint karşılığı; yoksa fade yazılır
  PARAMETRE yumusaklik "Yumuşaklık" "Softness" 0.05 0 0.3 "%.2f"   # nötr değer burada varsayılandır
SON
```

`t.progress` 0'da eski sayfa, 1'de yeni sayfa aynen görünmelidir. Yardımcılar: `kvPixel(t, x, y, u, v)`,
`kvFrom(t, u, v)`, `kvTo(t, u, v)`, `kvStore(t, x, y, c)`, `kvDirection(t)`, `kvMix`, `kvSmooth`,
`kvClamp01`. Deneme: `KivilcimHeadless --gecis-dene <eski> <yeni> <klasör> [kimlik]`.

### İçerik (KADEME icerik)

```text
ICERIK on_ayar sicak icerik/sicak.kvlcm-onayar "Sıcak ton" "Warm tone"
```

İçerik türleri: `on_ayar`, `lut`, `betik`, `materyal`, `firca`, `sunum_sablonu`, `kus`, `isik_efekti`. Bu sürümde arayüze bağlı olanlar:

- `on_ayar`: Filtreler › Ön ayarlar.
- `lut`: LUT galerisinde "Eklentilerden" başlığı altında. Dosya `.cube` olmalıdır:
  `ICERIK lut aksam icerik/aksam.cube "Akşam" "Evening"`.
- `isik_efekti`: sağ şeritteki Işık efektleri. Biçimi aşağıda.

Ön ayar dosyasının biçimi:

```text
KVLCM_ONAYAR 1
AD "Sıcak ton" "Warm tone"
AYAR ayar.renk_dengesi sicaklik=25 ton=4
AYAR com.ornek.film/film_greni miktar=0.3
AYAR kivilcim.renk/egriler rgb=0,0;0.25,0.2;1,1
AYAR com.ornek.renkli/renkli_egri renk=#ffcc88
```

Eğri, renk ve LUT değerleri tırnaksız yazılır; boşluk içeriyorsa çiftin tamamı tırnağa alınır: `"lut=kullanici/yaz akşamı.cube"`.

Kurulu olmayan bir eklentinin ayarı ön ayarda atlanır.

#### Işık efekti

Bir katman grubu tarif eder; kullanıcı kurduktan sonra her katmanı elle değiştirebilir. Uzantı `.kvlcm-isik`:

```text
ICERIK isik_efekti gece icerik/gece.kvlcm-isik "Gece" "Night"
```

```text
KVLCM_ISIK 1
RENK "#ff1f33" "#12d3ff"
KATMAN disari "Çevre" "Surroundings" yumusaklik=0.01
  AYAR kivilcim.renk/odak_vurgusu karartma=0.6*guc
KATMAN ozne "Renkli ışık" "Colored light"
  STIL kenar_isigi renk=renk1 guc=1.5*guc boy=0.06 aci=180 miktar=1
KATMAN cizgi "Neon" "Neon"
  STIL neon renk=renk2 guc=1.6*guc boy=0.09 uzaklik=0.0035
```

- `RENK`: panelde görünen ana renk ve (varsa) ikinci renk. Renkler tırnak içinde yazılır; tırnaksız `#` yorumdur.
- `KATMAN <alan> "Ad" "Name"`: alttan üste. Alan `tum` (her yer), `ozne`, `disari` (öznenin dışı) ya da `cizgi`
  (kullanıcının seçili çizgi katmanı, yoksa öznenin kenarı).
- `AYAR`: o alana uygulanan ayar; ön ayardaki gibi yazılır. Kurulu olmayan eklentinin ayarı atlanır.
- `STIL`: `golge`, `ic_golge`, `isima`, `ic_isima`, `kontur`, `renk_kaplama`, `kabartma`, `neon`, `kenar_isigi`.
  Anahtarları: `renk`, `renk2`, `guc`, `boy`, `uzaklik`, `aci`, `miktar`, `bicim`.
- Sayılar `a`, `b*guc` ya da `a+b*guc` olabilir; `guc` paneldeki güç kaydırıcısıdır. `boy`, `uzaklik` ve `yumusaklik`
  belge genişliğinin payıdır. Renk olarak `renk1` ve `renk2` kullanıcının seçtiği renklerdir.

#### Kuş sözleri (her kademede)

Kuş yardımcının eklentinizi tanıması için:

```text
ICERIK kus sozler kar.kvlcm-kus "Kar sözleri" "Snow phrases"
```

```text
KVLCM_KUS 1
OZELLIK kar "Kar yağışı" "Snowfall"
  EYLEM ayar kar miktar=1
  YON 1
  TERIM "kar yağ*" "snow*"
  ORNEK "kar yağdır" "kar yağsın" "kar efekti ekle" "kar taneleri olsun"
  ORNEK "make it snow" "add snow" "falling snow effect" "snowflakes"
SON
```

- `EYLEM`: `ayar <kimlik> [anahtar=değer ...]` ya da `onayar <kimlik>`. Kendi ayarınız kısa adıyla yazılabilir. Değerler
  orta güçteki istek içindir; değer yazılmazsa ayar yalnızca açılır.
- `ORNEK`: kullanıcının yazabileceği cümleler, özellik başına 8-100. Türkçe ve İngilizce karışık verin.
- `TERIM`: geçince özelliği kesinleştiren sözler (`*` ek alabilir). Genel sözcük koymayın, başka istekleri de kapar.
- `YON`: 1 ya da -1; "daha çok / daha az" sorulmadan uygulanır.
- Dosya başına en çok 16 özellik. Hatalı dosyadan hiçbir şey alınmaz, nedeni günlüğe yazılır.
- Deneme: `KivilcimHeadless --istek <kus.kvlcm-model> "kar yağdır"`.

### Betik (KADEME betik)

Eklenti arayüz kodu yazmaz: öğeler manifestte tanımlanır, tıklanınca betikteki bir işlem çağrılır.
Katkı satırlarının ikinci sözcüğü öğenin yerel kimliğidir (küçük harf, rakam, `_`).

| Satır | Nerede | İşlemin parametreleri |
| --- | --- | --- |
| `MENU <yerel> <dosya\|duzen\|katmanlar\|filtreler\|araclar> "Ad" "Name" <işlem>` | Menünün "Eklentiler" alt menüsünde | Yok |
| `ALT_BAR <yerel> <ikon> "İpucu" "Tooltip" <işlem>` | Alt barda düğme | Yok |
| `PANEL <yerel> "Başlık" "Title"` … `SON` | Sağ araç kutusunda düğme, denetimler Özellikler'de | Denetime göre |
| `SAYFA_ARASI <yerel> <ikon> "Ad" "Name" <işlem>` | Sayfa şeridinde iki küçük resim arasındaki düğmenin penceresinde (geçiş seçicinin altında) | 2: önceki, sonraki sayfa |
| `DISA_AKTAR <yerel> <uzantı> "Ad" "Name" <işlem>` | Dışa aktarma penceresinde biçim | 1: hedef yol |

İkon paket içi `.png` ya da yerleşik ikon adıdır (`Star`, `Info`, `Add`, `Link` …).

```text
PANEL ayarlar "Bölüm yardımcısı" "Section helper"
  KAYDIRICI hatirlat "Hatırlatma" "Reminder" 10 0 30 bicim=%.0f islem=hatirlatDegisti
  ANAHTAR git "Eklenen sayfaya geç" "Go to the new page" 1
  METIN onek "Bölüm adı" "Section name" "varsayilan=Bölüm" islem=onekDegisti
  DUGME ekle "Bölüm ekle" "Add section" islem=bolumEkle
SON
```

Denetim değerleri eklenti ayarlarında saklanır (`ayarOku("hatirlat")`). `islem=` verilmişse değer
değişince işlem yeni değerle çağrılır; `DUGME` parametresiz çağırır. Yüklenirken her işlemin
betikte tanımlı olduğu ve parametre sayısı denetlenir.

Betik:

```text
sayac = 0                                  # üst düzey satırlar yüklenince bir kez çalışır
islem bolumEkle() {
    sayac = sayac + 1                      # aynı adlı üst düzey değişkeni günceller
    yeni = belge.sayfaEkle()
    yeni.adlandir(ayarOku("onek") + " " + sayac)
    eger ayarOku("git") == 1 { belge.git(yeni.numara()) } degilse { bildir("eklendi") }
}
olay sayfaEklendi(sayfa) { yaz("eklendi: " + sayfa.ad()) }
```

- İşleçler: `+ - * / %`, `== != < > <= >=`, `ve veya degil`, `dogru` / `yanlis`.
- Belge: `belge.sayfaSayisi()`, `etkinSayfa()`, `sayfa(n)`, `sayfaEkle([gorsel])`, `git(n)`,
  `disaAktar(yol, [bicim])`; sayfa: `ad()`, `numara()`, `adlandir(ad)`, `tasi(n)`.
- Eklenti: `ayarOku`, `ayarYaz`, `bildir`, `dosyaSec`, `kayitYeriSec`, `yaz`.
- Olaylar: `acildi`, `sayfaDegisti(sayfa)`, `sayfaEklendi(sayfa)`, `kaydedildi`,
  `ayarDegisti(anahtar)`, `gosterimBasladi`, `gosterimBitti`. Eklentinin kendi değişikliği kendisine
  dönmez; gösterim olayları her durumda gelir.
- Sunum (Sunum eklentisi kurulu ve belge sunum olmalı): `belge.gosterimBaslat([n])`, `gosterimBitir()`,
  `gosterimde()`, `muzik(dosya, [duzey])`, `otomatikIlerle(saniye)`, `slaytBoyutu(genislik, yukseklik)`;
  `sayfa.gecis(kimlik, [saniye], [yon])`, `gecisKimligi()`, `ses(dosya, [duzey])`. Boş yazı müziği, geçişi
  ya da sesi kaldırır.
- Resim komutları eklenti betiklerinde kullanılamaz.

Sınırlar: ağ yok. Okuma: paket içi göreli yollar ve kullanıcının seçtiği dosyalar. Yazma:
`kayitYeriSec` ile seçilen yer ve `DISA_AKTAR` işlemine verilen hedef. 5 saniyede bitmeyen çağrı
durdurulur. Her eklenti kendi iş parçacığında çalışır; belge değişiklikleri ana iş parçacığında
uygulanır.

## Eklenti ayarını betikte kullanma

```text
foto.ayar("com.ornek.film/film_greni", 0.4, 1.5)   # değerler PARAMETRE sırasıyla
foto.ayar("com.ornek.renkli/renkli_egri", "egri=0,0;0.3,0.2;1,1", "renk=#ffcc88")   # anahtar=değer
foto.lut("com.ornek.renkli/aksam", 0.7)            # paketteki LUT, yoğunluk
```

Eğri, renk ve LUT yalnızca `anahtar=değer` ile verilir. Son değer maske olabilir.

## Paket özeti

`KivilcimHeadless --eklenti-ozet <klasör>` iki iş yapar: manifesti doğrular ve `OZET` satırını yazar.

- Özet, manifest dışındaki tüm dosyaların baytlarından hesaplanır.
- Satır sonu dönüşümü (ör. git) de dosyayı değiştirir; özeti paket son haline geldikten sonra hesaplayın.
- Özet tutmazsa eklenti yüklenmez.

## Eksik eklenti

Bir proje kurulu olmayan bir eklentinin ayarını kullanıyorsa proje yine açılır:

- Ayar katmanlar panelinde kırmızı ikonla görünür.
- Görüntüye etkisi yoktur.
- Değerleri kaydederken silinmez; eklenti kurulunca yeniden etkinleşir.
