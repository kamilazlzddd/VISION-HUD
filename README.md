# VISION HUD — Real-Time Computer Vision Analytics System (Professional Edition)

Windows 10 və Windows 11 sistemləri üçün hazırlanmış, real vaxt rejimində ekran görüntüsünü analiz edən, şəxsləri aşkarlayıb sessiya daxilində izləyən və şəffaf taktiki HUD interfeysi göstərən peşəkar Python masaüstü proqramı.

---

## 1. Vision HUD nədir?
**Vision HUD**, kompüterinizin ekranında (və ya seçilmiş bir sahədə) baş verən görüntünü real vaxtda analiz edərək insanları aşkar edən və onların ətrafında müasir, klikləməyə mane olmayan (click-through) şəffaf analitik çərçivələr göstərən masaüstü proqramıdır. Bütün emal prosesləri **100% lokal** olaraq öz kompüterinizdə icra olunur.

## 2. Proqramın əsas imkanları
- **Real-Time Human Detection:** Ultralytics YOLO (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt` və s.) ilə yalnız insan (`Class ID 0`) aşkarlanması.
- **Session-Scoped ByteTrack Tracking:** Hər şəxsə cari sessiya üçün müvəqqəti `PERSON #001` formatında ID verilməsi və qısa izləmə (trail) xətti.
- **Asinxron Atribut Analizi:** Ayrı worker thread üzərində üst və alt geyim rənginin (19 rəng kateqoriyası, AZ/EN), üz görünmə statusunun (`VISIBLE` / `NOT VISIBLE` / `UNCERTAIN`), nisbi ekran ölçüsünün (`CLOSE` / `MEDIUM` / `FAR`, `Screen Scale %`) və hərəkət statusunun (`STANDING`, `WALKING`, `MOVING`, `STATIONARY`) hesablanması.
- **Şəffaf Taktiki HUD Overlay:** `PyQt5` ilə frameless, always-on-top, mouse-transparent (`WA_TransparentForMouseEvents`), 5 vizual tema (`Tactical`, `Minimal`, `Cyberpunk`, `Professional`, `Clean Analytics`), anti-overlap ağıllı kart yerləşdirmə və hamar animasiya.
- **Məcburi Game & Anti-Cheat Safety Guard:** Aktiv oyun və ya anti-cheat prosesi aşkarlandıqda analizi dərhal dayandırır (`GAME DETECTED — ANALYTICS PAUSED`).
- **Windows Global Hotkeys:** Proqram pəncərəsi gizli olduqda belə işləyən qlobal qısa yollar (`F8`, `F9`, `F10`, `F11`, `Ctrl+Shift+H`, `Ctrl+Shift+P`).
- **Real Sistem Monitorinqi & Diaqnostika:** `psutil`, `torch.cuda` və `pynvml` vasitəsilə real CPU, RAM, GPU və gecikmə göstəriciləri.
- **Anonim CSV İxracı:** Şəkil və ya şəxsi məlumat olmadan yalnız ümumi sessiya statistikasını CSV-yə ixrac edir.

## 3. Sistem tələbləri
- **Əməliyyat sistemi:** Windows 10 (2004 və ya yeni) / Windows 11 (64-bit)
- **Python:** Python 3.11 (64-bit)
- **RAM:** Minimum 8 GB (16 GB tövsiyə olunur)
- **CPU:** 4+ nüvəli müasir prosessor (CPU rejimində işləyir)
- **GPU (İstəyə bağlı):** NVIDIA CUDA dəstəkli videokart (yüksək FPS və FP16 üçün)

## 4. Python quraşdırılması
1. [python.org](https://www.python.org/downloads/windows/) saytından **Python 3.11 (64-bit)** endirin.
2. Quraşdırıcıda mütləq **"Add Python 3.11 to PATH"** seçimini işarələyin.
3. PowerShell-də yoxlayın:
   ```powershell
   python --version
   ```

## 5. Layihənin qovluq strukturu
```text
VISION-HUD/
├── main.py                # Əsas idarəetmə paneli (GUI), Setup Wizard, Global Hotkeys, Pipeline
├── capture.py             # MSS ekran çəkilişi, Latest-Frame Queue, ROI, DisplayAffinity
├── detector.py            # Ultralytics YOLO insan aşkarlama mühərriki (CUDA/CPU)
├── tracker.py             # ByteTrack əsaslı sessiya izləyicisi və hərəkət/ölçü analizi
├── attributes.py          # Asinxron geyim rəngi (AZ/EN) və üz görünmə worker modulu
├── overlay_ui.py          # Şəffaf taktiki PyQt5 HUD overlay və anti-overlap kartlar
├── window_guard.py        # Qorunan oyun/anti-cheat proses monitorinqi (Windows API)
├── system_monitor.py      # Real CPU, RAM, GPU (pynvml/torch) telemetriyası
├── config.py              # Mərkəzləşdirilmiş JSON konfiqurasiya, temalar və profillər
├── utils.py               # Riyazi köməkçilər, rəng xəritəsi, loglama və CSV ixracı
├── requirements.txt       # CPU asılılıqları (dəqiq versiyalar)
├── requirements-gpu.txt   # NVIDIA CUDA PyTorch və NVML asılılıqları
├── install.ps1            # Avtomatik PowerShell quraşdırma skripti
├── run.bat                # Tətbiqi virtual mühitlə işə salan fayl
├── models/model_info.txt  # Dəstəklənən YOLO modelləri haqqında məlumat
├── assets/                # Vektor SVG ikonlar və şrift qeydləri
├── config/settings.json   # İstifadəçi parametrləri (avtomatik yenilənir)
├── logs/                  # Proqram logları (şəkil saxlanılmır)
└── tests/                 # Sintetik unit testlər
```

## 6. Quraşdırma addımları
PowerShell-i `VISION-HUD` qovluğunda açın və icra edin:
```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```
Skript avtomatik olaraq:
1. Python versiyasını yoxlayır.
2. `.venv` virtual mühiti yaradır.
3. NVIDIA GPU olub-olmadığını yoxlayıb CPU və ya CUDA GPU paketlərini quraşdırır.
4. İlkin `yolov8n.pt` modelini yoxlayır/endirməyə hazırlaşdırır.

Testləri yoxlamaq üçün:
```powershell
python -m unittest discover -s tests -v
# və ya pytest quraşdırılıbsa:
pytest tests -v
```

## 7. GPU və CPU rejiminin fərqi
- **CPU rejimi:** NVIDIA videokartı olmadıqda avtomatik işə düşür. `LOW` və ya `BALANCED` profili ilə (320px–640px, 8–15 FPS) stabil işləyir.
- **CUDA GPU rejimi:** NVIDIA videokartı olduqda `torch.cuda.is_available()` avtomatik aktivləşir, inference sürəti 3–10x artır və `FP16` (half precision) dəstəyi açıla bilir.

## 8. Modelin necə yükləndiyi
İlk dəfə `Start Analysis` basıldıqda `detector.py` seçilmiş modeli (`yolov8n.pt` və s.) bir dəfə yaddaşa yükləyir və isti (warm-up) inference icra edir. Model lokal faylda yoxdursa, Ultralytics internet bağlantısı vasitəsilə rəsmi çəkini endirir. Fayl tapılmazsa proqram çökmür, aydın xəbərdarlıq göstərir.

## 9. Proqramın necə başladıldığı
Sadəcə `run.bat` faylını iki dəfə klikləyin və ya terminalda işə salın:
```bat
run.bat
```
İlk açılışda 8 mərhələli **Setup Wizard** sizə aparat göstəricilərini, modeli, monitoru və HUD görünüşünü seçməyə kömək edəcək.

## 10. HUD necə göstərilir?
Əsas idarəetmə panelində **Start Analysis** düyməsini sıxdıqda şəffaf HUD avtomatik açılır.
- **F8:** HUD-u dərhal göstər / gizlət (pəncərə arxa planda olsa belə işləyir).
- **F11:** 5 hazır HUD görünüşü (`Tactical`, `Minimal`, `Cyberpunk`, `Professional`, `Clean Analytics`) arasında keçid et.

## 11. Monitor necə dəyişdirilir?
**SETTINGS -> SCREEN CAPTURE & REGION OF INTEREST** bölməsindən `Capture Monitor` siyahısından istənilən monitoru (Monitor 1, Monitor 2 və ya All Monitors) seçib **Save & Apply Settings** basın.

## 12. Capture sahəsi (ROI) necə seçilir?
Bütün ekran əvəzinə yalnız müəyyən düzbucaqlı sahəni analiz etmək üçün **SETTINGS -> Enable Custom Capture Region (ROI)** seçimini aktivləşdirin və `X`, `Y`, `W` (eni), `H` (hündürlüyü) piksel olaraq təyin edin.

## 13. Detection confidence nədir?
Modelin "bu obyekt insandır" deməsi üçün tələb olunan minimum əminlik faizidir (defolt: `0.45` = 45%).
- Yüksəltsəniz (`0.65+`): səhv aşkarlamalar azalır.
- Azaltsanız (`0.30`): uzaqdakı və ya qismən görünən şəxslər daha tez aşkarlanır.

## 14. Tracking ID nə deməkdir?
`PERSON #001`, `PERSON #002` kimi nömrələr yalnız cari sessiya ərzində eyni şəxsi kadrdan-kadra izləmək üçün verilən müvəqqəti nömrələrdir. Sessiya dayandırıldıqda (`Stop Analysis` / `Clear Session Tracks`) bütün ID-lər yaddaşdan silinir.

## 15. Geyim rəngi necə hesablanır?
`attributes.py` hər 15 kadrda bir şəxsin mərkəzi hissəsini (üst geyim: `20%–55%`, alt geyim: `55%–90%`) kənar fonu çıxararaq (`central_crop`) kəsir, HSV rəng fəzasına çevirir və median rəng dəyərinə görə Azərbaycan/İngilis dilində rəng adını təyin edir. İşıq zəifdirsə və ya əminlik aşağıdırsa `Naməlum` / `Unknown` göstərir.

## 16. FPS necə tənzimlənir?
**SETTINGS** bölməsindən:
- **Performance Profile:** `LOW`, `BALANCED`, `HIGH` və ya `CUSTOM` seçin.
- **Capture FPS Limit** və **Detection FPS Limit** dəyərlərini əl ilə tənzimləyin.
- **Adaptive Auto-Throttle** açıq olduqda sistem yüklənməsi artarsa detection FPS özünü qorumaq üçün avtomatik azaldılır.

## 17. Oyun aşkarlandıqda nə baş verir?
`window_guard.py` Windows masaüstü API-ləri (`GetForegroundWindow`, `psutil`) ilə aktiv pəncərəni və işləyən prosesləri yoxlayır. Qorunan oyun (məs. CS2, Valorant, PUBG, Apex, Fortnite və s.) və ya anti-cheat prosesi tapıldıqda:
1. YOLO inference və attribute analizi dərhal dayanır.
2. Mövcud HUD qutuları təmizlənir və ekranda **`GAME DETECTED — ANALYTICS PAUSED`** xəbərdarlığı göstərilir.
3. Oyun prosesinə, yaddaşına və ya DirectX-ə heç bir müdaxilə edilmir.
4. Oyun bağlandıqdan sonra analiz təhlükəsiz şəkildə bərpa oluna bilər.

## 18. Ən çox rast gəlinən problemlər
- **HUD ekran görüntüsündə təkrar aşkarlanır:** Windows 10 2004+ versiyasında `SetWindowDisplayAffinity` bunu avtomatik bloklayır; köhnə Windows quruluşlarında **Settings -> Show Info Cards** və ya **Capture Region (ROI)** istifadə edərək kontrol paneli sahəsini kənarda saxlayın.
- **GPU görünmür (`GPU DATA UNAVAILABLE`):** CUDA uyğun PyTorch quraşdırılmayıb. `install.ps1`-i GPU seçimi ilə yenidən işə salın və ya `nvidia-smi` sürücüsünü yoxlayın.
- **Global Hotkey Conflict xəbərdarlığı:** Başqa proqram (məs. ekran yazıcı) F8/F9 düyməsini artıq tutur. Proqram pəncərəsi fokusda olduqda yenə işləyəcək.
- **Model endirilə bilmədi:** İnternet bağlantısını yoxlayın və ya `.pt` faylını `models/` qovluğuna yerləşdirin.

## 19. Proqram necə bağlanır?
- **F9** düyməsini basın (qlobal qısa yol), və ya
- Əsas pəncərədə **Exit (F9)** düyməsini klikləyin, və ya
- Sistem tray ikonundan **Exit Vision HUD (F9)** seçin.
Bütün worker thread-lər, GPU keşi, qlobal qısa yollar və şəffaf overlay təhlükəsiz şəkildə bağlanır.

## 20. Məxfilik və məlumatların saxlanması qaydası
- Heç bir kadr, video və ya üz görüntüsü internetə göndərilmir və diskə yazılmır.
- Üz tanıma, şəxsiyyət müəyyənləşdirmə, yaş və ya cins təxmini **aparılmır**.
- Track ID-lər yalnız RAM-da, cari sessiya boyunca saxlanılır və çıxışda silinir.
- Log fayllarında (`logs/vision_hud.log`) yalnız texniki sistem hadisələri qeyd olunur.
