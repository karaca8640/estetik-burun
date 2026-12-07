# Fotoğraftan 3D Burun Simülasyonu

Telefonla çekilmiş üç fotoğraftan (ön, sağ çapraz, sol çapraz) kişinin kendisine benzeyen, kendi ten dokusu giydirilmiş bir 3D kafa üretir. Burnu 12 araçla (mm / derece cinsinden) düzenletir ve sonucu 6 standart görünümde, aynı kamerayla, öncesiyle karşılaştırır.

Bütün hesaplar yerel bilgisayarda yapılır. Ekran kartı gerekmez; gerçek fotoğraflarla ölçülen süre (Intel i5-10300H, 4 çekirdek, 8 GB RAM) 3 fotoğrafla yaklaşık 41 saniye, 5 fotoğrafla yaklaşık 50 saniyedir; en uzun adım ten dokusudur (~33–40 s).

**Takım:** Lumera (Takım 25): Halil Karaca, Fevzi Aslan · Marmara Bölgesi Yapay Zekâ Hackathonu, 5–6 Aralık 2026, Sakarya Üniversitesi

**Kaynak kod:** https://github.com/karaca8640/estetik-burun (dal: `experimental/face-quality`)

## Demo ve teslim belgeleri

Jüriye ayrıca teslim edilen dosyalar:

| Dosya | İçerik |
|---|---|
| `NoseSim_Tanitim.mp4` | 3:28 tanıtım videosu: problem, akış, iki gerçek demo, kalite kontrolleri, hız |
| `Kisi1_ekran_kaydi_demo_github.mp4` | Kişi 1 demosu: 5 fotoğraf → model (~51 s) → burun düzenleme → karşılaştırma |
| `Test_ekran_kaydi_demo_github.mp4` | Test kişisi demosu: 3 fotoğraf + video → model (~63 s) → düzenleme |
| `Lumera_NoseSim_Proje_Raporu.pdf` | Proje raporu |
| `NoseSim_Model_Raporu.pdf` | Model raporu: doğrulama sonuçları, karşılaştırma, sınırlar |
| `Hackathon_3D_Burun_Sunum.pptx` | Sunum |

Demo videoları ve üretilen 3D modeller kişisel yüz verisi içerdiği için bu depoya **eklenmez**.

Demoda ölçülenler (iki model için de): araç hatası 0,00 mm, dikiş açıklığı 0, burun dışında hareket yok, ters dönmüş üçgen 0, güncelleme başına ~1 ms.

> Simülasyon bir görselleştirmedir; tıbbi tanı ya da ameliyat sonucu garantisi değildir.

## Hızlı başlangıç (Windows)

```powershell
git clone -b experimental/face-quality https://github.com/karaca8640/estetik-burun.git nosesim
cd nosesim
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt
.\run.bat
```

Tarayıcıda **http://localhost:8000** adresini açın.

`models/` klasöründe şu dosyalar bulunmalıdır:
- `flame2023_Open.pkl`: FLAME 2023 Open, flame.is.tue.mpg.de adresinden kayıtla indirilir.
- `face_landmarker.task`: MediaPipe yüz noktası modeli.

`data/` klasöründeki varlıklar `tools/` altındaki betiklerle yeniden üretilebilir (aşağıya bakın).

### Gereken donanım
- Geliştirme ve test ortamı: Intel i5-10300H (4 çekirdek), 8 GB RAM, GTX 1650 Ti. Ekran kartı yalnızca tarayıcıdaki 3D görüntüleme için (WebGL) kullanılır.
- Model üretimi tamamen işlemcide çalışır (PyTorch CPU).

## Akış

```
3 fotoğraf (+ isteğe bağlı profil fotoğrafları / video)
  │
  ├─ 1. Kontrol      MediaPipe Face Landmarker → 478 nokta, bulanıklık, ışık, poz (yaw), ifade
  │                   uygunsuz fotoğrafta teknik olmayan Türkçe uyarı
  ├─ 2. Kamera       her görüş için OpenCV PnP (ortalama kafa ile)
  ├─ 3. Şekil        FLAME 2023 Open: 150 kimlik + 40 ifade katsayısı ve tüm görüşlerin pozları
  │                   birlikte optimize edilir (PyTorch, CPU); her nokta her kameraya yeniden izdüşürülür,
  │                   görünmeyen noktalar ağırlıksız, burun noktaları ağırlıklı
  ├─ 3b. Yüz        göz kapakları, kaşlar ve çene hattı için serbest köşe inceltmesi (yumuşak sınırlı,
  │                   göz küreleri sabit, dudaklar FLAME ifadesinde kalır); katlanma koruması: ters dönen
  │                   üçgen olursa köşe kaydırmaları yarıya indirilir, yüz FLAME ortalamasına değil fotoğrafa oturur
  │                   (ölçüm: `tests/fit_fidelity.py`, bölge başına piksel hatası)
  │                   isteğe bağlı göz kapağı şekilleri (`data/eyelids/`, varsa): her göz için kapak kapanıklığı
  │                   serbest inceltmeden SONRA, son yüz üzerinde ayrıca aranır; hedef göz açıklığıdır (üst–alt
  │                   kapak arası, 3 noktada). En önden fotoğraf 4 kat ağırlıklıdır, çünkü göz dokusu oradan
  │                   alınır ve kapak ile doku aynı fotoğrafı anlatır. Kapağı 4'ten fazla üçgen katlayan
  │                   değerler atlanır. İnce kapak üçgenleri serbest inceltmede katlanıyordu, koruma da
  │                   kaydırmaların yarısını geri alıyordu; bu yüzden serbest aşamada yalnız göz köşeleri çeker.
  │                   Fotoğraflarda göz açıklığı belirgin farklıysa (gülümseme, kısma) kullanıcı uyarılır.
  ├─ 3c. Kulak       MediaPipe'ta kulak noktası yok: profil fotoğrafında kulak, yüz ayrıştırmayla (BiSeNet)
  │                   bölütlenir; FLAME kulak kepçesi (heliks, konka, lob; kalınlık ölçütüyle bulunur, FLAME
  │                   "ear" bölgesindeki kafa derisi parçası hariç) ölçek + kaydırmayla kulağın serbest dış
  │                   hattına (heliks üstü, lob ucu, arka kenar) oturtulur. Kulak kökü 15 mm'de yumuşar;
  │                   göz/burun/dudağın 2 cm yakını hareket etmez (backend/ear_fit.py)
  ├─ 4. Burun        kişiye özgü burun: burun bölgesindeki köşelere serbest öteleme,
  │                   Laplace düzgünlüğüyle (şablonun ortalama burnu yerine kişinin burnu)
  ├─ 5. Doku         (ayrıntı: "Doku hattı" bölümü) dokuseller ekranda/GLB'de gösterilen yoğun ağın
  │                   yüzeyine yerleşir; her fotoğrafta tam çözünürlükte derinlik tamponu ve örtme kenarları;
  │                   landmark hizalama alanı; yüz başına en iyi fotoğraf (MRF), fotometrik aykırı eleme,
  │                   pozlama kazancı, iki bantlı dikiş; görülmeyen bölgeler doldurulur ve güven haritasında 0
  ├─ 5b. Yoğun ağ    butterfly alt bölümleme (5k → 20k köşe) sabit doğrusal harita olarak; tarayıcıda
  │                   her kaydırıcı hareketinde yeniden hesaplanır, özgün köşeler yerinde kalır (mm birebir)
  │                   + boyun/omuz büstü
  ├─ 6. Anatomi      nasion, rhinion, pronasale, subnasale, kanat tabanı, uç noktaları… (köşe indeksleri)
  └─ 7. Çıktı        GLB, OBJ+MTL+PNG, görüntüleyici verisi
Tarayıcı (Three.js)
  ├─ burun araçları  her araç önceden tanımlı bölgeyi yumuşak geçişle deforme eder (frontend/js/tools.js)
  ├─ karşılaştırma   6 sabit kamera (buruna yakın ya da tüm yüz), yan yana ve perde; "Değişimi işaretle":
  │                   eklenen hacim turuncu, alınan hacim mavi (0,35 mm üstü, derinlik testiyle);
  │                   ölçüm çizgileri, mm fark haritası, pafta (PNG)
  └─ dışa aktarma    orijinal GLB / OBJ, düzenlenmiş GLB, değişiklik JSON'u
```

### Doku hattı (fotoğraftan UV dokusuna)
Yöntem, mvs-texturing'in (Waechter, Moehrle, Goesele: *Let There Be Color!*, ECCV 2014, BSD-3) adımlarını izler. Kod kopyalanmamıştır, algoritmalar yeniden yazılmıştır. openMVS (AGPL-3) ve NextFace (GPL-3) yalnızca okunmuştur. FFHQ-UV (MIT) başka kişilerin dokularından oluşur, bu yüzden kullanılmaz: hastaya başkasının dokusu aktarılmaz.

1. **Doku yüzeyi = görünen yüzey.** Dokuseller, GLB'de ve görüntüleyicide gösterilen butterfly yoğun ağın üzerine yerleştirilir. Kaba ağ ile yoğun ağ aynı UV'de dudakta 28 mm'ye, kulakta 8 mm'ye kadar ayrışıyordu; çift kenarın ve dudak bozulmasının ana nedeni buydu. FLAME UV'sinde dudak/bıyık ağız içiyle örtüşür; örtüşen dokusel dış yüzeye verilir.
2. **Görünürlük.** Her fotoğraf için yoğun ağın tam çözünürlüklü derinlik tamponu çıkarılır (OpenCV, ressam algoritması). Eski z-buffer 700 px'te çalışıyordu ve 60 kat yavaştı. Bir derinlik sıçramasının arkada kalan tarafı (burun ucunun arkasındaki yanak/dudak, kulak kenarının arkası) 3 px boyunca güvenilmez sayılır, çünkü 1 px'lik bir kayma oraya öndeki yüzeyin rengini boyardı. Arka plan GrabCut ile ayrılır. 75°'den eğik bakış kullanılmaz.
3. **Hizalama alanı.** Oturtulmuş kafa her fotoğrafa birkaç piksel hatayla oturur. Her fotoğrafta görünen iç yüz noktaları (göz, kaş, burun, dudak; siluete bağlı çene hattı hariç), örnekleme konumunu σ≈12 mm'lik yumuşak bir alanla düzeltir. Bu alan noktalardan uzakta sıfıra iner. Gözün ve dudağın fotoğraftaki çizgisi modeldeki yerine oturur. Geometri değişmez.
4. **Yüz başına tek fotoğraf.** Her yoğun üçgen için her fotoğrafın kalitesi hesaplanır: dik bakış², √çözünürlük, görüntü gradyanı (GMI benzeri, keskinlik) ve o bölgedeki landmark uyumu. En az 3 fotoğrafın gördüğü yüzlerde rengi diğerlerinden ayrılan fotoğraf atılır (fotometrik aykırı: saç, parlama, kayma). Seçim Potts MRF ile yapılır (ICM, λ=0,8), böylece yamalar parçalanmaz. Fotoğraflar ortalanmaz; ayrıntı tek fotoğraftan, keskin gelir. Gözler (çevresindeki 10 mm dahil) ve ağız, kişinin içine baktığı en önden fotoğraftan alınır; çapraz fotoğrafın irisi 3D kafada yana bakar.
5. **Pozlama ve dikiş.** Fotoğraf başına kanal kazancı, örtüşen tüm fotoğraf çiftleri üzerinde en küçük kareler ile bulunur (ön fotoğraf = 1). Dikişte alçak bant (~1 cm ölçeğinde renk/ışık) bir fotoğraftan diğerine ~1,5 cm içinde geçer. İnce ayrıntı ise yalnızca ~3 mm içinde geçer: sert bir geçiş, birkaç piksel kaymayla göz kapağı ve burun sırtı çizgilerini basamaklı yırtıklara bölüyordu. Dikişten uzakta dokusel tam olarak kendi fotoğrafının rengidir. Waechter'in küresel dikiş eşitlemesi de uygulanmıştır (`SEAM_MODE="leveling"`). Kafa ışığa göre döndüğü için gölgeler fotoğraftan fotoğrafa değişir; köşe başına tek bir renk farkı bunu tam kapatamaz, bu yüzden varsayılan iki bantlı geçiştir.
5b. **Yüz ayrıştırma (BiSeNet, 19 sınıf).** Her fotoğraf pikseli ten / saç / kulak / göz / dudak / boyun / giysi / arka plan olarak etiketlenir (CPU, fotoğraf başına ~0,4 s). Bir dokusel yalnızca kendi bölgesine uygun sınıftan renk alır: arka plan ve giysi hiçbir yere; kulak sınıfı yalnız kulak kepçesine ve köküne; kepçeye saç, göz ya da dudak pikseli konmaz. Bir yüzde fotoğraflar saç/ten konusunda ayrışırsa azınlıktaki fotoğraf atılır. Yerine geçecek fotoğraf, en iyinin en az %30'u kalitede olmalıdır (aksi halde kenardan görülen fotoğraf kulağa yayılıyordu). `USE_PARSING=False` ya da ağırlık dosyası yoksa eski renk kuralları kullanılır.
6. **Doldurma ve güven haritası.** Hiçbir fotoğrafta görünmeyen dokuseller saç/ten/kulak kurallarıyla doldurulur ve `confidence.png`'de 0'dır. Saç dolgusunun kaynağı yalnızca iyi görülmüş, tenden en az 1 cm uzak yoğun saçtır (saç çizgisinin kahverengi, deriyle karışık pikselleri alında düz bir leke yapıyordu). Neredeyse yandan görülen saç dolguya yumuşakça karışır ve dolgu, kenarda komşu fotoğraf saçının yerel tonuna eşitlenir. 255, dik ve keskin görülmüş, düzeltme gerektirmemiş demektir.
7. **Malzeme.** GLB'de dikişsiz yumuşak köşe normalleri vardır (aynı FLAME köşesinin UV kopyaları aynı normali alır). Malzeme PBR'dir: metalik 0, bölgeye göre pürüzlülük haritası (ten 0,55, T bölgesi 0,45, dudak 0,40, göz 0,08, saç 0,75). Normal haritası **üretilmez**: fotoğraflardan gerçek mikro-geometri çıkmaz, dokudan türetilmiş bir normal haritası uydurma ayrıntı olurdu. Specular, glTF varsayılanında kalır (F0 = 0,04, tene yakın).
   - Pürüzlülük haritası `roughness.png` olarak da yazılır ve görüntüleyicide `roughnessMap` olarak kullanılır. Daha önce tek bir pürüzlülük değeri vardı. Harita yalnızca UV adaları içinde bulanıklaştırılır, böylece göz küresinin parlaklığı boşluğa ve komşu adalara sızmaz.
   - **Göz ayrı malzemedir.** GLB'de göz küreleri ayrı bir primitive'dir (`eyes`, pürüzlülük 0,06). Görüntüleyicide aynı dokuyla clearcoat'lu, IOR 1,376 (kornea) malzeme kullanılır. Göz rengi yine fotoğraftan gelir, iris ya da yansıma çizilmez. Düzenlenmiş GLB dışa aktarımı da iki malzemeyi korur.
8. **4096 seçeneği** (`tex_res=4096` ya da `NOSESIM_TEX_RES=4096`). Her dokusel yine doğrudan fotoğraftan örneklenir; büyütme yapılmaz. Ancak fotoğraflar sınırlıdır. Bu çekimde (1080×1920 fotoğraflar) 2048 dokuda yüz için dokusel başına 0,5–0,7 fotoğraf pikseli düşüyor (`viewer.json → texture.photo_px_per_texel`); doku zaten fotoğraftan daha yoğun. 4096 bu sayıyı yarıya indirir (yüz 0,26): dosya 4 kat büyür, süre ~160 s olur (1 dakika sınırını aşar), **gerçek ayrıntı artmaz**. Daha fazla ayrıntı için yüz kadrajı doldurmalı ya da daha yüksek çözünürlüklü/yakın çekim yapılmalıdır.
9. **Hata ayıklama çıktıları** (`debug=true` ya da `NOSESIM_DEBUG=1`), `data/runs/<id>/debug/` altına yazılır:
   - orijinal ve ön işlenmiş fotoğraflar;
   - landmark kaplaması (algılanan yeşil, model kırmızı);
   - kamera yeniden izdüşümü (fotoğraf | render | anahat);
   - fotoğraf başına UV izdüşümü, görünürlük maskesi ve örtme kenarları;
   - seçilen fotoğraf haritası;
   - birleştirme öncesi (kontrolsüz ortalama, karşılaştırma için) ve sonrası doku;
   - güven haritası, son doku, dokusuz ağ (`mesh_untextured.glb`);
   - `report.json`: K, R, t, kamera merkezi, yaw/pitch/roll, odak uzaklığının kaynağı, bölge başına landmark hatası, hizalama, fotoğraf payları, süreler.

   Bunlar kişisel veridir: işi bitince klasörle birlikte silinmelidir.

#### Ölçüm (aynı 5 fotoğraf, `tests/texture_eval.py --loo`)
Doku, GLB'deki yoğun ağ üzerinde her fotoğrafın kamerasından render edilir ve fotoğrafla karşılaştırılır. "Bırak-birini" testinde karşılaştırılan fotoğraf dokuya katılmaz. Geometri iki yöntemde bit bit aynıdır.

| Ölçü (ortalama) | Önce | Sonra |
|---|---|---|
| Doku–geometri tutarlılığı, dudak (render üzerindeki MediaPipe noktaları ↔ modelin noktaları, % göz arası; bırak-birini) | 3,72 | **2,80** |
| aynı, burun (bırak-birini) | 2,93 | **2,30** |
| aynı, göz (tüm fotoğraflarla / bırak-birini) | 2,75 / 2,59 | **2,31** / 2,73 |
| Renk farkı ΔE, yüz (bırak-birini) | 10,52 | 10,58 (aynı) |
| Doku süresi / toplam süre | 35,6 s / 45,8 s | **29 s / 39 s** |

- Gözle görülen düzelmeler:
  - burun deliği yansıma hatası (parlak kenar, sütunda çizgi) yok;
  - göz kapağındaki leke ve yana bakan iris yok;
  - dudak çizgisinde kırık yok;
  - alındaki parçalı yamalar yok;
  - kulakta çift kenar yok.
- Dürüst sınırlar:
  - Kulağın iç kıvrımları biraz daha yumuşak (gradyan enerjisi 0,92 → 0,64).
  - Burun altındaki (kolumella) küçük bölge hiçbir fotoğrafta iyi görünmediği için doldurulur.
  - Yakanın alt boyunda ince koyu izleri kalabilir.
  - "Ezik göz" izleniminin kaynağı fotoğraflar arasındaki ifade farkıydı. Ön fotoğrafta gözler çaprazlardakinden ~%18 daha kısıktı ve tek geometri ikisinin arasında kalıyordu. Göz şekli artık ön fotoğrafa göre oturtuluyor: ön fotoğrafta göz noktası hatası %2,33'ten %2,04'e indi; kaş, dudak, çene ve burun değişmedi. Çapraz fotoğraflarda göz hatası buna karşılık %2,3–2,5'ten %2,9–3,4'e çıkar, çünkü oradaki gözler gerçekten daha açık. Uygulama bu durumda fotoğrafları aynı rahat bakışla yeniden çekmeyi önerir.

#### Ölçüm: yüz ayrıştırma + kulak kuralları (`experimental/face-quality`, `main`'deki doku koduna karşı, bırak-birini)
| Ölçü | main | bu dal |
|---|---|---|
| Renk farkı ΔE, yüz | 10,52 | 10,49 (aynı) |
| ΔE, sağ kulak / sol kulak | 14,13 / 11,80 | **12,45** / 12,41 |
| Doku–geometri tutarlılığı, göz / kaş (% göz arası) | 2,73 / 2,09 | **2,53 / 1,88** |
| aynı, dudak / burun | 2,73 / 2,14 | 2,68 / 2,16 (aynı) |
| Kulak keskinliği (gradyan enerjisi, sol / sağ) | 0,76 / 1,31 | 0,60 / 0,85 (daha yumuşak) |

Not: test bölgesi `left_ear`/`right_ear`, FLAME'in kafa derisi parçasını da içeren eski kulak maskesidir. Kulak oturtması (geometri) bu teste girmez, iki yöntemde geometri aynıdır. Kulak oturtması profil fotoğraflarında kulağın dış hat hatasını sol için 5,2 mm'den, sağ için 4,7 mm'den 0,1 mm altına indirir (ölçek 1,07 / 1,09, kayma ≤ 3 mm).

Yakın çekimlerde (`experiments/closeups.py`) görülen farklar:
- kulak kepçesinin arkasındaki ten rengi "yelpaze" ve koyu çift kenar yok;
- alındaki saç dolgusu artık kahverengi değil, koyu ve kenarı yumuşak;
- başın arkasındaki yatay bant yok.

#### Ölçüm: alın yaması, materyaller ve dikiş payı (`experimental/face-quality`, 2026-12-06, bırak-birini)
Değişiklikler:
- **Kafa derisi kuralı:** parsing'in ten dediği, iyi görülmüş dokuseller artık eğik bakış kuralıyla atılmıyor. Alnın üstündeki koyu yamanın nedeni buydu.
- **Saç/dolgu geçişi:** yüz, göz ve kulak dışında 4 mm'lik yumuşak geçiş var.
- **UV adası payı:** adalar 8 dokusel kendi kenar rengiyle genişletiliyor. Ada sınırındaki zikzak koyu noktalar komşu adanın renginden geliyordu.
- **Malzemeler:** pürüzlülük haritası ve ayrı göz malzemesi (yukarıda).

| Ölçü (bırak-birini) | önce | sonra |
|---|---|---|
| ΔE yüz / burun / dudak | 10,48 / 10,54 / 12,53 | 10,49 / 10,54 / 12,53 (aynı) |
| ΔE alın | 12,70 | **12,56** |
| ΔE sol / sağ kulak | 12,41 / 12,45 | 12,42 / 12,43 (aynı) |
| Saç sınırında fotoğraf/dolgu kenarı (dokusel) / renk basamağı | 13 931 / 5,5 | **9 203 / 3,8** |
| Doku–geometri tutarlılığı göz / burun (% göz arası) | 2,56 / 2,24 | 2,67 / 2,12 (MediaPipe gürültüsü düzeyinde; göz dokuselleri değişmedi) |

Denenip geri alınanlar:
- **Seçilmemiş yüzlerde dokusel bazında yedek fotoğraf.** Yalnızca 264 dokusel ekledi ve sol göz ΔE'sini 13,88'den 14,08'e çıkardı, bu yüzden kapalı.
- **Kulakta yumuşak geçiş.** Kulak keskinliğini 0,60'tan 0,46'ya düşürdü; kulak artık hariç.

**4K doku:** varsayılan değil, seçenek olarak kalıyor (bkz. madde 8). Yüzde 2048 doku zaten ~4,9 dokusel/mm veriyor; fotoğrafta yüz ~2,5–3 px/mm.

**Sınırlar, veri eksikliği:**
- Bu çekimde boyun balıkçı yaka kazakla kapalı. Başın arkası ve tepesi hiçbir fotoğrafta yok.
- Bu bölgeler düz dolgudur ve `confidence.png`'de 0'dır. Fotoğrafta olmayan ten ya da saç dokusu bilerek **üretilmiyor**: başkasının dokusu ya da GAN tamamlaması kullanılmaz.
- Daha iyisi için açık yakayla ve baş üstü/arkadan ek fotoğraf çekilmelidir.

#### Ölçüm: kulak arkası ve ayrı göz dokusu (2026-12-06, bırak-birini, önceki commit'e karşı)
- **Kulak arkası:**
  - Yüz, göz ve kulak kepçesi dışında, fotoğraflanmış alan UV'de morfolojik açmadan geçirilir (UV ada kenarları nötr sayılır). Kulak altındaki saç kırıntıları ve testere uçları dolguya döner; bu çekimde 2 686 dokusel.
  - Kulağın görünmeyen arkası artık kenardan görülen kırmızı jantın düz kopyası değildir. Kenarda 4 mm boyunca oradaki renk kullanılır, sonra kulağın kendi medyan ten rengi.
  - Ölçüm: kulak keskinliği 0,59 / 0,84'ten 0,65 / 0,94'e çıktı; kulak ΔE 12,43 / 12,43'ten 12,50 / 12,41'e (sol / sağ). Yüz, burun, dudak ve göz değişmedi.
- **Ayrı göz dokusu (`eye.png`, `EYE_TEX_RES`):**
  - FLAME'in iki göz küresi küçük bir UV adasını paylaşır. Gözün görünen kısmı dokuda ~25 dokusel genişliğindeydi, fotoğrafta ise ~80 px; göz gri bir bant gibi görünüyordu.
  - Artık her göz küresinin kendi eşit alanlı (Lambert azimutal) diski vardır (1024×512). Disk, ön fotoğraftan aynı landmark hizalaması ve derinlik testiyle doğrudan örneklenir. İris, sklera ve kirpik çizgisi fotoğraftan gelir; görünmeyen kısım yalnızca kenardan uzatılır, hiçbir şey çizilmez.
  - GLB'de göz primitive'i bu dokuyu kullanır. Görüntüleyici göz köşelerinin UV'sini değiştirir. OBJ dışa aktarımı ana dokudaki eski gözleri kullanmaya devam eder.

| Göz küresi (sol / sağ) | önce | sonra |
|---|---|---|
| Keskinlik (render / fotoğraf gradyan enerjisi), tüm fotoğraflar | 0,17 / 0,91 | **1,26** / 3,09 |
| Kenar örtüşmesi, tüm fotoğraflar | 0,13 / 0,11 | **0,18 / 0,21** |
| Kenar örtüşmesi, bırak-birini | 0,10 / 0,06 | 0,04 / **0,21** |
| Renk farkı ΔE, tüm fotoğraflar | 10,2 / 9,8 | 11,5 / 13,3 (kötü) |

Dürüst yorum:
- Göz artık fotoğraftaki göze benziyor (iris, sklera, ışık yansıması).
- ΔE kötüleşti, çünkü keskin ve yüksek kontrastlı iris/kirpik kenarı birkaç piksel kaydığında bulanık bir ortalamadan daha çok ceza alır.
- Bilinen kusur: göz şekli ön fotoğrafa göre oturtulduğu için 3D göz küresi üst kapağın içinden yer yer taşıyor. Orada kapak derisi rengi noktalar halinde görünüyor; eskiden aynı yerde koyu gri bir bant vardı.
- Ayrıştırıcının "göz" sınıfıyla sınırlamak denendi. Fotoğraflanmış göz dokuselleri 82k'dan 12k'ya düştü ve iris rengi kapaklara yayıldı, bu yüzden kullanılmadı.

#### Ölçüm: saç dolgusu, ense rengi ve göz kapağı (2026-12-06)
Bu üç bölge (tepe ve ense) fotoğraflarda görünmez; yalnızca kişinin kendi fotoğraflanmış renklerinden doldurulur, güven haritasında 0'dır ve gerçek anatomi olarak sunulmaz.
- **Saç dolgusu (`HAIR_FILL_POOL_M` = 12 mm):**
  - Önce her doldurulan dokusel, en yakın 24 fotoğraflanmış saç dokuselinden birini kopyalıyordu. Fotoğraf kenarından uzaklaştıkça bu 24 komşu hep aynı kenar dokuselleri oluyor, kenar deseni tepe boyunca paralel çizgiler halinde uzuyordu.
  - Artık kenardan 5–12 mm sonra renk, tüm fotoğraflanmış yoğun saç kaynağından rastgele bir dokusele yumuşakça geçer: kişinin kendi saç tanesi, yönsüz.
  - Ölçüm: tepedeki çizgiler kayboldu (görsel karşılaştırma). Saç sınırındaki renk adımı 3,6'dan 4,9'a çıktı (biraz kötü, BGR birimi), yüz, burun ve dudakta bırak-birini ΔE değişmedi (±0,02).
- **Ense rengi (`SKIN_FILL_FAR_CAP` 0,9 → 1,0):**
  - Fotoğraflanmış tenden uzak dolgu %90 kişinin medyan ten rengi, %10 en yakın tarafın rengiydi. Ensenin ortasında en yakın taraf soldan sağa geçtiği için dikey bir renk dikişi vardı.
  - Artık uzak dolgu tamamen medyan tendir; dikiş kayboldu (arka ve 140° görünümler). Değişiklik yalnızca fotoğraflanmış tenden 4,2 cm'den uzak dokuselleri etkiler (yüz etkilenmez).
- **Göz kapağı (`EYE_LID_MATCH`):**
  - 3D kapak gerçeğinden biraz derinde olduğu için göz küresi yer yer kapağın içinden çıkıyor ve iki yüzey aynı pikseller için çekişiyordu: renkleri farklı olduğundan kapakta turuncu benekler.
  - Fotoğrafta kapak altında kalan göz küresi dokuselleri artık o noktadaki ten dokusunun rengini alır. Ayrıştırıcının "göz" dediği piksele 2 px'e kadar fotoğraf rengi, 8 px'ten sonra ten rengi, arada yumuşak geçiş (sert sınır göz açıklığında leke bırakıyordu).
  - Ölçüm (bırak-birini): göz küresi ΔE sol 15,28 → 15,02, sağ 13,29 → 14,11 (kötü); sağ kenar örtüşmesi 0,21 → 0,06 (kötü), çünkü kapak altında fotoğraftaki kirpik/kıvrım detayı yerine ten dokusunun daha yumuşak rengi var. Diğer bölgeler aynı. Sayısal sonuç karışık; görsel kusur (yandan bakışta kapakta turuncu benekler) belirgin biçimde kalktığı için tutuldu. `EYE_LID_MATCH = False` eski davranışa döner.
  - Göz küresini küçültmek de denendi (%1,5 ve %3): benekleri azaltıyor ama gidermiyor ve göz köşelerinde boşluk açıyor; kullanılmadı.
- **Bulanıklık: dikişte ince detay geçişi (`SEAM_FINE_SIGMA_M`) denendi, değiştirilmedi:**

  | bırak-birini | 2,5 mm (mevcut) | 1,2 mm |
  |---|---|---|
  | Keskinlik yüz / burun / sağ göz | 2,19 / 0,79 / 1,84 | 2,27 / 0,84 / 2,10 |
  | Kenar örtüşmesi sol / sağ göz | **0,195 / 0,098** | 0,183 / 0,079 |
  | ΔE burun / yüz | **10,54 / 10,49** | 10,65 / 10,52 |
  | Dudak konum tutarlılığı (% göz arası) | **2,65** | 2,91 |

  Daha dar geçiş biraz daha keskin görünüyor ama iki fotoğraf arasındaki birkaç piksellik kayma çizgileri kırıyor (kenar örtüşmesi ve konum kötüleşiyor). Ölçülebilir kazanç olmadığı için 2,5 mm kaldı. Potts düzgünlüğü `MRF_LAMBDA` 0,8 → 2,0 de sonucu değiştirmedi.
  Kalan bulanıklığın asıl kaynağı çözünürlük: yüzde fotoğraf ~2,5–3 px/mm, doku 2048'de ~4,9 dokusel/mm. Fotoğrafta olmayan detay eklenmiyor.

#### Malzeme ve görüntüleme (2026-12-06)
- **Görüntü tabanlı ışık (IBL):**
  - Görüntüleyici, kendi yazdığımız küçük bir stüdyo ortamını (gri oda, solda üstte yumuşak kutu, sağda şerit, üst ve arka ışık) three.js'in `PMREMGenerator`'ı ile bir kez önceden süzer.
  - Ten bu ortamı düşük şiddetle alır (0,35), çünkü fotoğraflar kendi gölgelerini zaten taşır. Kornea tam şiddetle alır.
  - Sonuç: gözdeki sert beyaz parlama noktalarının yerini yumuşak pencere yansıması alır. Ten parlaklığı yönle değişir, tek ve sert bir "plastik" parlama oluşmaz.
- **Göz malzeme haritası (`eye_mat.png`):**
  - G kanalı = pürüzlülük, R kanalı = ıslaklık (clearcoat).
  - Yüz ayrıştırıcının "göz" dediği pikseller ıslak kornea olur (pürüzlülük 0,08 + clearcoat). Göz küresinin fotoğrafta kapak derisi gösteren kısmı (3D kapak gerçeğinden yüksekte kaldığı yerler, bu çekimde fotoğraflanmış göz dokusellerinin %86'sı) ten gibi mat kalır (0,55).
  - Önce bu bölgeler ıslak malzemeyle parlayıp kapakta beyaz noktalar yapıyordu. Renk değişmez, yalnızca malzeme değişir.
  - GLB'de göz primitive'i aynı haritayı `metallicRoughnessTexture` olarak taşır.
- **Normal haritası yine üretilmez:** fotoğraftan gerçek mikro geometri çıkmaz.

#### Neden yoğun fotoğraf hizalaması kapalı? (`USE_PHOTO_ALIGN`)
Yöntem: her fotoğraf, öne daha yakın komşusuyla hizalanır (90° → 45° → ön). Komşu fotoğraf, oturtulmuş yüzey üzerinden bu fotoğrafın kamerasına taşınır. Aradaki kayma DIS optik akışıyla ölçülür, ileri-geri kontrol edilir, ~6 mm ölçeğinde yumuşatılır ve 8 px ile sınırlanır.
- **Ölçüm (bırak-birini, aynı 5 fotoğraf):**
  - kenar örtüşmesi arttı (burunda 0,12 → 0,19);
  - gizli fotoğraftaki renk hatası kötüleşti (yüz ΔE 10,48 → 10,78), temkinli ayarda alın 12,7 → 14,6;
  - göz doku-geometri tutarlılığı kötüleşti (%2,56 → %2,78).

  Yani doku daha "keskin" ama yanlış yere keskin.
- **Nedenleri (kod ve ara çıktılarla):**
  1. **Kanıt az, düzeltme çok.** Güvenilir akış pikselleri ortak bölgenin yalnızca ~%20'si (`evidence ≈ 0,2`). Geri kalan %80'deki düzeltme, birkaç mm ötedeki noktalardan yumuşatılarak tahmin ediliyor. p95 düzeltme 8 px sınırına dayanıyor: sınır, gerçek kaymayı değil aykırı değerleri kesiyor.
  2. **Ten dokusuz, gölge hareketli.** Yanaklarda ve alında güvenilir doku deseni yok; en güçlü kenarlar gölge ve örtme kenarları (burun yanı, çene hattı). Bunlar bakış açısıyla yer değiştirir, yüzeye bağlı değildir. Akış bu kenarları çakıştırınca yüzey noktaları yanlış yere çekiliyor.
  3. **Zincir hatası.** 90° fotoğraf, kendisi düzeltilmiş 45° fotoğrafa hizalanıyor. 45°'nin hatası 90°'ye aynen geçiyor ve iki çapraz arasında tutarlılık zorlanmıyor (ortak bir hedef yok).
  4. **Landmark alanıyla çatışma.** Göz ve dudakta landmark alanı örnekleme noktasını zaten düzeltiyor. Akış bunun üzerine ikinci bir düzeltme ekliyor ve göz kapağı çizgisi landmark'ların gösterdiği yerden kayıyor (göz tutarlılığındaki kötüleşme bu).
  5. **Geometri hatası paralaks yapar.** Komşu fotoğraf yanlış yüzey üzerinden taşındığında kendisi de bozuluyor. Akış "fotoğraf kayması + yüzey hatası" toplamını ölçüyor, düzeltme ise yalnızca örnekleme konumuna uygulanıyor.
- **Karar:** ölçülebilir iyileşme olmadığı için kapalı kalıyor. Yeniden denenecekse beklenen önkoşullar şunlardır:
  - ortak hedefe karşı (tüm fotoğrafların ortalaması) zincirsiz hizalama;
  - gölgeden etkilenmeyen öznitelikler (ör. yalnızca kaş, sakal ve gözenek dokusu olan bölgeler);
  - landmark bölgelerinde akışın kapatılması;
  - yine bırak-birini ΔE ölçüsüyle doğrulama.

Hâlâ kalanlar:
- alnın üstündeki ön saç bölgesi hiçbir fotoğrafta düzgün görünmüyor, bu yüzden tahmini doldurulur ve düz görünür;
- kulak önündeki küçük bir bölge pürüzsüz ten dolgusu alır;
- saç hacmi yoktur.

### Burnun kişiye özgü olmasını nasıl sağlıyoruz?
1. Tek bir fotoğraf yerine **üç görüş birlikte** kullanılır. Çapraz görüşler burun sırtını ve ucunu profile yakın gösterdiği için derinlik bilgisi gelir.
2. Burun noktaları kayıp fonksiyonunda **3 kat**, ince ayar aşamasında **6 kat** ağırlıklıdır.
3. FLAME'in istatistiksel uzayı yetmediğinde, **burun bölgesindeki köşeler serbestçe ötelenir** (Laplace düzgünlüğüyle). Böylece model, şablonun ortalama burnunda kalmaz.
4. Sentetik test (`tests/synthetic_fit.py`): burun yüzeyi hatası ortalama şablonda 2–4 mm, oturtmadan sonra **0,4–0,7 mm**.

### Kaydırıcıdaki mm değerinin modelde doğru uygulandığını nasıl kontrol ediyoruz?
`node tests/verify_tools.mjs data/runs/<id>/viewer.json` her aracı en düşük ve en yüksek değerine getirir. Değişikliği aracın kontrol noktasında ölçer (örneğin kemer için rhinion'un sırt normali yönündeki yer değiştirmesi, uç dönüşü için pivot etrafındaki açı). Ayrıca simetriyi ve UV dikişlerinde açılma olmadığını kontrol eder.

Son sonuç: 12 aracın hepsi, ±0,01 mm / ±0,01° içinde.

`node tests/verify_deform.mjs data/runs/<id>/viewer.json` tarayıcıdaki yoğun ağ üzerinde şunları sınar:
- burun maskesi dışındaki köşeler tüm araçlar uçtayken hiç hareket etmez (tolerans 1e-9 m; float32 kopya olduğu için sonuç tam 0);
- sıfırlama sonucu baseline ile bit bit aynıdır;
- 200 rastgele kaydırıcı hareketinden sonra aynı değerlere dönünce birikimli kayma 0'dır (değerler her zaman orijinal geometriye uygulanır);
- köşe / UV / indeks sayıları değişmez;
- tüm araçlar en düşük / en yüksek değerdeyken ve tek tek uç değerlerde ters dönen ya da çöken üçgen yoktur.

Model FLAME'in metrik ölçeğindedir (metre); kaydırıcılar mm cinsinden bu ölçeğe uygulanır.

### Hazır burun şablonları (gösterim amaçlı)
- Düzenleme ekranında üç kart var: düz, kalkık, küçük ve ince burun. Her kartın önden ve profilden önizleme görseli `frontend/img/nose/` klasöründedir.
- Görseller kişiye ait değildir: FLAME'in ortalama kafasında yalnızca burun bölgesi sabit düzenlemelerle bir kez biçimlendirilip gri render alınmıştır (`experiments/nose_template_previews.py`; burun bölgesi dışında hiçbir köşe hareket etmez).
- Kartlar şimdilik yalnızca önizlemedir: tıklanınca model değişmez, bir bildirim bunu söyler. Ameliyat sonucu garantisi değildir.

### Araç davranışı
- Her araç kendi bölgesinde tam etkiyle çalışır, sonra kosinüs eğrisiyle yumuşakça sıfıra iner. Burun maskesinin dışına geodezik mesafeyle 10 mm'lik yumuşak bir geçiş vardır. Bu yüzden basamak, yırtılma ya da delik oluşmaz.
- Genişlik araçları (uç, kanat tabanı, sırt, kanat açıklığı) iki tarafı eşit etkiler: her taraf s/2 kadar hareket eder. Eğrilik düzeltme bu kuralın dışındadır.
- Uç kalkıklığı aracı, uç bölgesini subnasale'nin arkasındaki enine bir eksen etrafında gerçekten döndürür. Burun–dudak açısı bu dönüşle değişir.
- Normaller FLAME topolojisi üzerinde hesaplandığı için UV dikişlerinde gölge kırığı görünmez.

## Kullanılan modeller ve lisanslar

| Bileşen | Kullanım | Lisans |
|---|---|---|
| FLAME 2023 Open (`flame2023_Open.pkl`) | kafa şablonu, şekil ve ifade uzayı | **CC-BY-4.0** (ticari kullanım serbest, atıf gerekli) |
| MediaPipe Face Landmarker (`face_landmarker.task`) | 478 yüz noktası | Apache-2.0 |
| MediaPipe standart yüz ağı | MediaPipe ↔ FLAME eşlemesi için | Apache-2.0 |
| PyTorch (CPU), NumPy, SciPy, OpenCV, trimesh, FastAPI, Pillow | hesaplama ve sunucu | BSD / MIT / Apache-2.0 |
| Three.js r170 | 3D görüntüleme ve GLB dışa aktarma | MIT |
| Göz kapağı şekilleri (`data/eyelids/*.npy`, STFR deposundan) | isteğe bağlı: kapak kapanıklığı | **© MPG, yalnızca ticari olmayan araştırma** (`data/eyelids/KAYNAK.txt`) |
| face-parsing.PyTorch (BiSeNet; `backend/parsing/`, ağırlık `models/face_parsing_bisenet_79999.pth`) | isteğe bağlı: yüz ayrıştırma (doku sınıf kuralları, kulak oturtma) | kod **MIT**; ağırlıklar CelebAMask-HQ ile eğitilmiş, veri seti **yalnızca ticari olmayan araştırma** |

**Göz kapağı şekilleri ve yüz ayrıştırma ağırlıkları dışında ticari kullanıma izin vermeyen bileşen kullanılmamıştır.**
İkisi de isteğe bağlıdır: `data/eyelids/` klasörü ya da `models/face_parsing_bisenet_79999.pth` silinirse uygulama
onlarsız çalışır (gözler biraz daha açık görünür; doku eski renk kurallarına döner, kulak oturtma atlanır). Ticari
kullanımdan önce bu dosyalar kaldırılmalı ya da ticari lisanslı bir ayrıştırma modeliyle değiştirilmelidir. Ağırlık
dosyaları depoya eklenmez (`.gitignore`).
- FLAME 2020/2023 (ticari olmayan sürümler), FLAME'in hazır doku verisi (CC BY-NC-SA), DECA ve MICA ağırlıkları **kullanılmaz**.
- Doku tamamen kişinin kendi fotoğraflarından gelir.

### Yeniden üretilebilir varlıklar (`data/`)
`mediapipe_embedding_open.npz`, `region_masks_open.npz` ve `uv_layout_open.npz` dosyaları yalnızca FLAME 2023 Open geometrisi ve MediaPipe standart yüz ağından üretilir. Bunun için açık kaynak *Humanoid-Face-3D* projesindeki `build_clean_assets.py` ve `build_clean_uv.py` çevrimdışı araç olarak kullanılmıştır (NumPy 2 için küçük bir düzeltmeyle). Bu araçlar MediaPipe'ı FLAME'e kaydeder ve LSCM ile UV açar.

Uygulamanın çekirdek akışı (oturtma, burun ince ayarı, doku, araçlar, arayüz) bu yarışma süresince yazılmıştır.

## Deneysel: alternatif rekonstrüksiyon modelleri (`experiments/`)
Çalışan sistem değiştirilmeden, aynı fotoğraflarla karşılaştırma için. Bu klasördeki hiçbir şey uygulamanın akışında değildir.

| Sistem | Girdi / çıktı | Gereksinim | Lisans | Durum |
|---|---|---|---|---|
| VGGTFace | çok görüş → yalnız yüz, FLAME-UV ağ (~1,4k köşe, bir kez inceltilmiş) | CUDA GPU, ~5 GB ağırlık | kod MIT; **VGGT-1B ve Pixel3DMM ağırlıkları CC-BY-NC-4.0** | Colab not defteri |
| UVFaceFusion | çok görüş → yalnız yüz, FLAME-UV ağ (6986 köşe) + UV doku | CUDA GPU, nvdiffrast | **GPL-3** (+ VGGT NC) | Colab not defteri |
| STFR | akıllı telefon **videosu** → COLMAP + 2DGS | Linux, CUDA, tinycudann, **ücretli Wrap** | GPL-3 | çalıştırılamaz (video + ücretli araç) |

İki model de yüz merkezli kare kırpımlar ve ~16 görüşle eğitilmiştir; 90° profiller dağılım dışıdır. Çıktıları yalnızca yüzü kapsar (kulak, saç, kafa arkası yok), bu yüzden doğrudan nosesim'in yerine geçemez; kazanç varsa yüz bölgesinin geometrisinde aranır.

- `experiments/colab/alt_models_colab.ipynb` (`make_notebook.py` ile üretilir): VGGTFace ve UVFaceFusion'ı Colab GPU'da kurar ve çalıştırır. **Gizlilik:** not defterinde fotoğraf yoktur. Fotoğrafları kullanıcı yükler; bu, fotoğrafların Google sunucularına gitmesi demektir ve karar kullanıcınındır. Son hücre fotoğrafları ve kırpımları siler. İndirilen zip yalnızca ağları, kırpma bilgisini ve maskeleri içerir.
- `python experiments/compare_external.py <fotoğraf klasörü> <colab zip'i>`: dış modelin ağını UV üzerinden FLAME'e eşler, kararlı bölgelerde benzerlik + kırpılmış ICP ile hizalar. Bölge başına (burun, dudak, göz, alın) sapmayı mm olarak ve 90° profil fotoğraflarındaki siluet hatasını raporlar.
  Her model kendi gördüğü fotoğraflardaki landmark'lara göre kendi en iyi konumuna yerleştirilir (benzerlik dönüşümü). Böylece nosesim yüzeyine hizalamanın getirdiği avantaj ortadan kalkar. Raporlananlar: profil silueti hatası (alın, burun, dudak ve çene bölümleri, mm), bölge başına landmark hatası (göz, kaş, burun, dudak, mm) ve nosesim'e göre fark. 3 fotoğraflı çalıştırmada 90° profiller modelin görmediği **gizli test** fotoğraflarıdır; adil karşılaştırma budur. `--own-texture` ile gri ve kaplamalı karşılaştırma sayfaları üretir: her model aynı projeksiyonla kaplanır, nosesim ayrıca kendi dokusuyla gösterilir.
- `experiments/colab/colab_compat.py` (not defterine gömülüdür): Colab'daki Python 3.13 için uyumluluk düzeltmeleri. pycolmap ≥ 3.12'nin rig/frame API'si için yama yapılır (pycolmap 4.2.1 ile sentetik bundle adjustment üzerinde sınandı), open3d wheel'i yoksa trimesh tabanlı yerine geçen modül kullanılır, checkpoint'ler `weights_only=False` ile yüklenir ve FACER uzun çalıştırmadan önce sınanır.

### Sonuç (Colab, T4, aynı 5 fotoğraf; 2026-12-06)
Kaynak: `data/compare_colab/report.json`. Bu klasör fotoğraf içerdiği için git'e girmez. Değerler mm; ne kadar düşükse fotoğrafa o kadar yakın.

| 3 fotoğraf (profiller gizli test) | alın profili | burun profili | göz lmk | kaş lmk | burun lmk | dudak lmk |
|---|---|---|---|---|---|---|
| **nosesim** | **0,96** | 2,17 | **3,53** | **2,33** | 2,33 | 4,79 |
| UVFaceFusion | 2,63 | **2,13** | 4,05 | 5,36 | **2,02** | **4,32** |
| VGGTFace | 2,11 | 3,15 | 8,64 | 4,52 | 3,60 | 12,63 |

- 5 fotoğrafta nosesim tüm ölçülerde önde: burun profili 2,31, UVFaceFusion 2,83. Landmark ölçüsü nosesim'in kendi hedefi olduğu için 5 fotoğraflı durumda nosesim lehine yanlıdır; gizli test bu yüzden ayrı raporlanır. Dudak ve çene profili bıyık ve sakal nedeniyle geometri ölçüsü olarak kullanılmadı.
- **VGGTFace** bu fotoğraflarda çalışmadı: 5 fotoğrafta mesh çöküyor, 3 fotoğrafta ağız bozuk çıkıyor.
- **UVFaceFusion** düzgün bir yüz veriyor. Burun profilinde nosesim'le başa baş, alında yaklaşık 6 mm geride kalıyor (profil fotoğrafı nosesim'i doğruluyor), göz ve kaşta daha kötü. Ayrıca yalnızca yüzü kapsıyor (kulak, saç, boyun yok), GPU istiyor ve lisansı GPL-3 + NC. **Karar: entegre edilmedi.** Belirgin bir kazanç yok.
- Burun araçları FLAME topolojisine bağlıdır (`noseWeight`, anatomi indeksleri). UVFaceFusion ağı ancak FLAME'e geometri aktarımıyla kullanılabilirdi; kazanç olmadığı için yapılmadı.
- **Yoğun fotoğraf hizalaması** (`texture.USE_PHOTO_ALIGN`, varsayılan kapalı): her fotoğraf, öne daha yakın komşusuyla DIS optik akışıyla hizalanır. Leave-one-out testinde netlik ve kenar örtüşmesi arttı (burunda kenar korelasyonu 0,12'den 0,19'a), ama gizli fotoğraftaki renk hatası çoğu bölgede kötüleşti (yüz ΔE 10,48'den 10,78'e). Temkinli ayarda da alın kötüleşti. Bu yüzden açılmadı. Yan maliyeti yok, ileride başka ayarlarla denenebilir.
- Pixel3DMM'nin UV tahminleriyle bağımsız projeksiyon ölçümü de denendi. Pixel3DMM→FLAME UV dönüşümü şablon üzerinde bile yaklaşık 3,5 mm belirsizlik taşıdığı için karar ölçütü yapılmadı.
- `experiments/tex_ab.py`: aynı geometride doku ayarlarının A/B'si. `experiments/closeups.py`: alın, iki kulak, kafa arkası, boyun ve göz yakın çekimleri. `experiments/turntable.py`: 8 açı.
- KeenFace örnek GLB'si yalnızca görsel karşılaştırma içindir; kodu ya da modeli kullanılmaz.

## Kişisel verilerin korunması
- Fotoğraflar yalnızca yerel sunucuda, bellekte işlenir; diske ve internete yazılmaz. Video geçici klasörde tutulur ve işlem bitince silinir.
- Diskte yalnızca üretilen model (`data/runs/<id>/`) kalır. `DELETE /api/models/<id>` ya da klasörü silmek yeterlidir; etkinlik sonunda `data/runs` tamamen silinir.
- Dış servis, bulut ya da ücretli API kullanılmaz.
- **Bilinen istisna:** MediaPipe Tasks (0.10.35, `libmediapipe.dll`), Google'ın kullanım günlüğü uç noktasına (`play.googleapis.com/log`, "clearcut") kendi kullanım ölçümlerini göndermeye çalışır. Gönderilen içerik doğrulanmadı. Kütüphanedeki adlara göre bunlar hangi görevin çalıştığı ve süreler gibi kullanım ölçümleri olmalıdır, fotoğraf değil. Testlerde bu istek reddedildi ("Not valid for uploading until…"). Kesin "hiçbir bağlantı yok" garantisi için sunucu makinesinde Python'un dışarı bağlantısı güvenlik duvarıyla kapatılmalıdır.

## Sınırlar
- Mutlak ölçek, FLAME'in istatistiksel kafa boyutundan gelir; kişinin gerçek ölçüsüne kalibre edilmez. İris çapı (yaklaşık 11,7 mm) ile kalibrasyon ileri çalışmadır.
- Saç dokuda korunur ama FLAME'in saç hacmi yoktur: saç kafa yüzeyine boyanmış gibi görünür. Başın tepesi ve arkası fotoğraflarda görünmediği için saç rengiyle tahmini doldurulur.
- Önce ve sonra aynı doku ve aynı yüz geometrisini kullanır; yalnızca burun maskesi içindeki köşeler hareket eder (`verify_deform.mjs`).
- Işık temizleme yapılmaz: ten rengi ve gölgeler fotoğraftaki gibidir (keskin düşen gölgeler, ör. burun altı, dokuda kalır).
- Doku ayrıntısı fotoğrafların çözünürlüğüyle sınırlıdır (bkz. "4096 seçeneği").
- Bu çekimde kişi siyah balıkçı yaka giydiği için boyun derisi fotoğraflanmamıştır; boyun, ense, başın tepesi ve kulak arkası kişinin kendi fotoğraflanmış renklerinden doldurulur, güven haritasında 0'dır ve gerçek anatomi değildir.
- Bilinen kalan kusurlar: 3D üst kapak gerçeğinden biraz derinde, göz küresi yer yer içinden çıkıyor (renk eşleştirmesiyle büyük ölçüde gizlendi, sol gözde birkaç benek kalıyor); kulak önünde (tragus) açık renkli köşeli bir yama; saç kafa yüzeyine boyalıdır, hacmi yoktur.
- Bu bir görselleştirmedir; tıbbi tanı ya da ameliyat sonucu garantisi değildir.

## API
| Yol | Açıklama |
|---|---|
| `POST /api/check` | tek fotoğraf kontrolü (slot + dosya) → hata, uyarı, yaw |
| `POST /api/reconstruct` | `front`, `right45`, `left45` (+ `right90`, `left90`, `video`; isteğe bağlı `tex_res`=2048/4096, `debug`=true) → iş kimliği |
| `GET /api/jobs/<id>` | ilerleme, adım, geçen süre, sonuç |
| `GET /api/models/<id>/model.glb` · `model_obj.zip` · `texture.png` · `confidence.png` · `viewer.json` | çıktılar |

## Komut satırından
```powershell
.\.venv\Scripts\python tests\run_pipeline.py on.jpg sag45.jpg sol45.jpg --video video.mp4
node tests\verify_tools.mjs data\runs\<id>\viewer.json
node tests\verify_deform.mjs data\runs\<id>\viewer.json
.\.venv\Scripts\python tests\synthetic_fit.py 0
```
