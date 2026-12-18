<div align="center">

# Edge-Benchmark zur Personenerkennung: YOLOv5n–YOLO11n & SSD-MobileNetV2 für Echtzeit-Überwachungssysteme

[![English](https://img.shields.io/badge/Language-English-1F4E78?style=for-the-badge)](README.md)
[![Deutsch](https://img.shields.io/badge/Sprache-Deutsch-2F855A?style=for-the-badge)](README.de.md)
[![Persisch](https://img.shields.io/badge/Sprache-Persisch%20(Farsi)-C53030?style=for-the-badge)](README.fa.md)

[![Lizenz: GPL v3](https://img.shields.io/badge/Lizenz-GPLv3-blue.svg)](LICENSE)
[![Modelle](https://img.shields.io/badge/Modelle-6%20Architekturen%20(12%20Checkpoints)-orange.svg)](#4-modellarchitekturen--trainingskonfiguration)
[![Datensatz](https://img.shields.io/badge/Datensatz-19.488%20Bilder%20%7C%201%20Klasse%20(person)-brightgreen.svg)](#3-überwachungsdatensatz-zur-personenerkennung)
[![Edge-Hardware](https://img.shields.io/badge/Edge--Hardware-Jetson%20Nano%202GB%20%7C%20Raspberry%20Pi%204B-purple.svg)](#8-inferenzgeschwindigkeit-auf-edge-hardware)

</div>

---

## 1. Überblick & Motivation

Herkömmliche Videoüberwachungssysteme (CCTV) zeichnen Videodaten meist lediglich zur nachträglichen Auswertung auf und bieten keine autonome Echtzeit-Alarmierung. Die direkte Ausführung von Deep-Learning-Detektoren auf kostengünstiger Edge-Hardware schützt die Privatsphäre, vermeidet die kontinuierliche Übertragung von Rohvideodaten und verkürzt Reaktionszeiten drastisch – stellt jedoch strenge Anforderungen an Rechenleistung, Arbeitsspeicher und Software-Kompatibilität.

Dieses Repository stellt die vollständig reproduzierbare Benchmark-Suite, feinabgestimmte Einklassen-Gewichte (`person`), vortrainierte COCO-Basismodelle, den vollständigen Überwachungsdatensatz (über GitHub Releases), umfassende Excel- und CSV-Auswertungen, Python-Skripte zur Evaluation und Visualisierung sowie druckfertige Abbildungen (300 DPI) bereit. Verglichen werden **fünf aufeinanderfolgende kompakte YOLO-Generationen** (`YOLOv5n`, `YOLOv8n`, `YOLOv9t`, `YOLOv10n`, `YOLO11n`) und **`SSD-MobileNetV2`** in **10 Deployment-Formaten** auf **NVIDIA Jetson Nano 2GB** und **Raspberry Pi 4B (4GB)**.

<p align="center">
  <img src="figures/fig_retrofit_arch_en.png" alt="Konzeptionelle Edge-AI-Nachrüstarchitektur für bestehende CCTV-Systeme" width="94%"/>
</p>

### Autoren
* **Saeed Rezaei Nour**: M.Sc.-Student für Künstliche Intelligenz, Fakultät für Informatik, Universität Teheran
* **Amirhossein Eslami**: B.Sc. in Informatik, Technische und Ingenieurwissenschaftliche Fakultät Miyaneh, Universität Täbris
* **Reza Afrouzian**: Professor, Fakultät für Elektrotechnik und Informatik, Universität Täbris

### Zentrale Ergebnisse
* **Deutlicher Genauigkeitsgewinn durch Domänen-Retraining:** Durch das Nachtrainieren auf dem 19.488 Bilder umfassenden Einklassen-Überwachungsdatensatz steigt der `mAP@0.50` bei den YOLO-Modellen um **+18,4 % bis +35,0 %** (von `0,468–0,597` auf `0,631–0,721`) und bei `SSD-MobileNetV2` um **+102,1 % (`2,02×`)** (von `0,275` auf `0,556`). Alle Zuwächse sind statistisch hochsignifikant (`p < 0,001`, 1.000 gepaarte Bootstrap-Stichproben).
* **Dramatische Verbesserung bei Weitwinkel-Innenraum- und Nachtaufnahmen:** Im anspruchsvollen Innenraum-Datensatz `CAVIAR (384×288)` brechen vortrainierte COCO-Modelle stark ein (`0,015–0,248` `mAP@0.50`). Durch das Retraining steigern sich die YOLO-Modelle um das **2,25- bis 4,15-Fache** (`0,494–0,567`) und `SSD-MobileNetV2` um das **28,6-Fache** (`0,015 → 0,441`).
* **Höchste Erkennungsgenauigkeit (`YOLOv9t`):** `YOLOv9t` erzielt den höchsten `mAP@0.50` (**`0,721`**, 95%-KI `[0,696; 0,744]`), den höchsten `mAP@0.50:0.95` (**`0,428`**) sowie den höchsten optimalen `F1-Score` (**`0,719`**) und übertrifft alle anderen Architekturen auch nach Bonferroni-Korrektur signifikant (`p < 0,001`).
* **Zweite Leistungsstufe (`YOLOv8n` & `YOLOv10n`):** `YOLOv8n` (`0,690` `mAP@0.50`, `0,397` `mAP@0.50:0.95`) und `YOLOv10n` (`0,686` `mAP@0.50`, `0,405` `mAP@0.50:0.95`) liegen statistisch gleichauf (`p = 0,400`) und schlagen beide `YOLO11n` (`0,664`), `YOLOv5n` (`0,631`) und `SSD-MobileNetV2` (`0,556`) signifikant.
* **Pareto-optimale Empfehlungen für den Praxiseinsatz:**
  * **NVIDIA Jetson Nano 2GB (TensorRT FP16):** `YOLOv9t` (**`0,721` bei `12,78 FPS`**) für maximale Genauigkeit; `YOLOv8n` (**`0,690` bei `14,11 FPS`**) als ausgewogenste Option (Pareto-dominant gegenüber `YOLO11n` mit `0,664` / `13,97 FPS`).
  * **Raspberry Pi 4B 4GB (reine CPU):** `OpenVINO` liefert die beste YOLO-Geschwindigkeit (`2,47–3,18 FPS`). `YOLOv9t` (`2,47 FPS`), `YOLOv8n` (`3,16 FPS`), `YOLOv10n` (`3,18 FPS`) und `SSD-MobileNetV2` GraphDef (`3,77 FPS`) bilden die Pareto-Front; kein Modell erreicht auf reiner CPU 4 FPS.

---

## 2. Verzeichnisstruktur

```text
edge-human-detection-benchmark/
├── README.md                              # Vollständige Dokumentation (Englisch)
├── README.de.md                           # Vollständige Dokumentation (Deutsch)
├── README.fa.md                           # Vollständige Dokumentation (Persisch)
├── LICENSE                                # GNU GPLv3-Lizenz
├── requirements.txt                       # Python-Abhängigkeiten
├── dataset/
│   ├── data.yaml                          # Einklassen-YOLO-Konfiguration (nc=1, person)
│   ├── gt_test.coco.json                  # Ground-Truth-Annotationen im COCO-Format (482 Bilder)
│   └── (images/ & labels/)                # Download über GitHub Releases v1.0.0 (1,74 GiB ZIP)
├── weights/
│   ├── pretrained/                        # Vortrainierte COCO-80-Klassen-Checkpoints
│   └── retrained/                         # Feinabgestimmte Einklassen-Checkpoints (person)
├── results/
│   ├── benchmark_results_complete.xlsx    # Formatierte Excel-Arbeitsmappe mit 12 Tabellenblättern
│   ├── accuracy_metrics.csv               # Vollständige Genauigkeitsmetriken (13 Checkpoints)
│   ├── summary_comparison.csv             # Vergleich Vortrainiert vs. Retrained + beste FPS
│   ├── resolution_breakdown.csv           # Aufschlüsselung nach Teilmengen (CCTV, LLVIP, CAVIAR)
│   ├── detection_outcomes.csv             # TP / FP / FN bei τ=0,25, τ* und τ=0,50
│   ├── fp_error_analysis.csv              # FP-Fehlertaxonomie (A1, A2, B, C)
│   ├── bootstrap_pairwise.csv             # Gepaarte Bootstrap-Tests (1.000 Iterationen, Bonferroni)
│   ├── model_specs.csv                    # Parameteranzahl, GFLOPs, Dateigrößen, Hyperparameter
│   ├── dataset_statistics.csv             # Split-, Teilmengen- und Skalenstatistiken
│   ├── speed_benchmarks.csv               # Vollständige FPS-Messwerte in 10 Formaten
│   ├── pr_curves_data.csv                 # 101-Punkt-Precision-Recall-Kurven
│   ├── threshold_sweep_f1.csv             # Konfidenzschwellen-Analyse (0,01–0,95)
│   ├── per_image_metrics.csv              # Einzelbild-Metriken für alle 482 Testbilder
│   └── predictions/                       # Gespeicherte Rohvorhersagen im COCO-JSON-Format
├── scripts/                               # Python-Skripte für Evaluation, Benchmark & Diagramme
├── figures/                               # Alle Publikationsgrafiken (300 DPI PDF & PNG)
├── samples/                               # Qualitative Vergleiche & FP-Visuelle Audits
├── deploy/                                # Praxisfertiger Edge-Guard-Dienst, CLI-Menü & Installer
│   ├── install.sh                         # Ein-Klick-Installer (Ubuntu / Debian / RPi OS / Jetson)
│   ├── edge-guard                         # Interaktives Terminal-Verwaltungsmenü
│   ├── edge-guard.service                 # Systemd-Dienst für automatischen Neustart nach Stromausfall
│   ├── config.yaml                        # Modulare Konfiguration mit Schaltern für jede Funktion
│   ├── service.py                         # Hauptdienst für RTSP-/USB-Inferenz & Ereignissteuerung
│   ├── detectors.py                       # Multi-Format-Backend (.pt, .engine, OpenVINO, ONNX, TFLite, NCNN)
│   ├── recorder.py                        # Ereignis- (Vor-/Nachlaufpuffer) & Daueraufnahme + Speicherlimit
│   ├── notifier.py                        # Asynchrone Alarme (Telegram, Webhook, MQTT, GPIO, CSV/SQLite)
│   ├── web_ui.py                          # Optionales lokales LAN-Web-Dashboard ohne Cloud
│   └── requirements-deploy.txt            # Schlanke Deployment-Abhängigkeiten
└── docs/                                  # Technische Praxishandbücher in 3 Sprachen (PDF & Word)
    ├── Edge_Guard_Technician_Manual_DE.pdf / .docx
    ├── Edge_Guard_Technician_Manual_EN.pdf / .docx
    └── Edge_Guard_Technician_Manual_FA.pdf / .docx
```

---

## 3. Überwachungsdatensatz zur Personenerkennung

Der bereinigte Einklassen-Datensatz (`0: person`) vereint praxisnahe Überwachungs- und Personenquellen – **CCTV Curation**, **COCO Limited (nur Personen)**, **Human Dataset v2**, **LLVIP** (Nachtaufnahmen im sichtbaren Spektrum) und **CAVIAR** (Innenraum-Weitwinkelkameras) – ergänzt um gezielt annotierte schwierige Trainingsbeispiele sowie manuelle Bereinigung und Box-Korrektur.

> **Vollständigen Datensatz herunterladen (19.488 Bilder + YOLO-Labels):**  
> Laden Sie `surveillance_human_detection_dataset.zip` (~1,74 GiB / 1,87 GB) unter [**Releases (`v1.0.0`)**](https://github.com/bruh-404/edge-human-detection-benchmark/releases/tag/v1.0.0) herunter und entpacken Sie das Archiv in das Verzeichnis `dataset/`.

### Statistik der Splits & Test-Teilmengen

| Split / Test-Teilmenge | Bilder | Bilder mit Person (%) | Gültige Personen-Boxen | Ø Personen/Bild | Max. Anzahl | Klein (`<32²`) | Mittel (`32²–96²`) | Groß (`≥96²`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Training (Train)** | 15.402 | 15.402 (100 %) | 50.806 | 3,30 | 66 | 7.923 (15,6 %) | 19.387 (38,2 %) | 23.496 (46,3 %) |
| **Validierung (Valid)** | 3.604 | 3.604 (100 %) | 14.362 | 3,99 | 74 | 2.247 (15,7 %) | 6.251 (43,5 %) | 5.864 (40,8 %) |
| **Test (Gesamt)** | **482** | **482 (100 %)** | **2.517** | **5,22** | **23** | **379 (15,1 %)** | **1.209 (48,0 %)** | **929 (36,9 %)** |
|: Überwachung `640×640` | 204 | 204 (100 %) | 1.878 | 9,21 | 23 | 271 (14,4 %) | 1.043 (55,5 %) | 564 (30,0 %) |
|: LLVIP Nacht `1280×1024` | 140 | 140 (100 %) | 342 | 2,44 | 8 | 0 (0,0 %) | 20 (5,8 %) | 322 (94,2 %) |
|: CAVIAR Innen `384×288` | 100 | 100 (100 %) | 186 | 1,86 | 4 | 107 (57,5 %) | 79 (42,5 %) | 0 (0,0 %) |
|: Weitere Auflösungen | 38 | 38 (100 %) | 111 | 2,92 | 14 | 1 (0,9 %) | 67 (60,4 %) | 43 (38,7 %) |
| **Gesamt** | **19.488** | **19.488 (100 %)** | **67.685** | **3,47** | **74** | **10.549 (15,6 %)** | **26.847 (39,7 %)** | **30.289 (44,8 %)** |

<p align="center">
  <img src="figures/fig1_dataset_stats.png" width="90%" alt="Datensatzstatistik">
</p>

---

## 4. Modellarchitekturen & Trainingskonfiguration

Alle feinabgestimmten Modelle sind Einklassen-Detektoren (`nc = 1`), die ausgehend von offiziellen COCO-Gewichten nachtrainiert wurden. Parameterzahlen und GFLOPs entsprechen den fusionierten Inferenzgraphen (`Dateigröße` in dezimalen MB).

| Modellarchitektur | Eingangsgröße | Max. Det. | Parameter (M) | GFLOPs | Dateigröße (MB) | Batch Size | Epochen (Beste) | Optimierer (LR) | Mosaic |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SSD-MobileNetV2** | `416×416` | 100 | 4,59 | 2,34 | 18,49 | 32 | 109 (-) | Momentum (0,07) |: |
| **YOLOv5n** | `640×640` | 300 | 1,76 | 4,13 | 3,91 | 30 | 60 (-) | SGD (0,01) | 1,0 |
| **YOLOv8n** | `640×640` | 300 | 3,01 | 8,08 | 6,25 | 7 | 60 (60) | Auto (0,01) |: |
| **YOLOv9t** | `640×640` | 300 | 1,97 | 7,60 | 4,65 | 192 | 117 (97) | SGD (0,01) | 1,0 |
| **YOLOv10n** | `640×640` | 300 | 2,27 | 6,59 | 5,77 | 192 | 159 (139) | SGD (0,01) | 1,0 |
| **YOLO11n** | `640×640` | 300 | 2,58 | 6,37 | 5,49 | 192 | 182 (142) | Auto (0,01) | 1,0 |

---

## 5. Ergebnisse der Erkennungsgenauigkeit (482 Testbilder)

Einheitliche Auswertung mittels `pycocotools` (`conf ≥ 0,001`, YOLO-NMS `IoU = 0,70`, `SSD` RGB-Normalisierung `[-1, 1]`). `Precision`, `Recall` und `F1-Score` sind am modellspezifischen optimalen Konfidenzschwellenwert `τ*` angegeben.

| Modell | Zustand | `mAP@0.50` [95%-KI] | `mAP@0.50:0.95` | `AP_S` | `AP_M` | `AP_L` | Precision | Recall | F1-Score | Optimal `τ*` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv5n** | Vortrainiert | 0,468 [0,442; 0,493] | 0,235 | 0,034 | 0,195 | 0,370 | 0,615 | 0,423 | 0,501 | 0,141 |
| **YOLOv5n** | Retrained | 0,631 [0,607; 0,657] | 0,327 | 0,081 | 0,296 | 0,466 | 0,765 | 0,536 | 0,630 | 0,197 |
| **YOLOv8n** | Vortrainiert | 0,537 [0,509; 0,565] | 0,301 | 0,046 | 0,259 | 0,456 | 0,677 | 0,465 | 0,552 | 0,118 |
| **YOLOv8n** | Retrained | 0,690 [0,667; 0,714] | 0,397 | 0,109 | 0,373 | 0,536 | 0,836 | 0,584 | 0,687 | 0,182 |
| **YOLOv9t** | Vortrainiert | 0,597 [0,571; 0,622] | 0,346 | 0,057 | 0,298 | 0,516 | 0,700 | 0,523 | 0,599 | 0,104 |
| **YOLOv9t** | **Retrained** | **0,721 [0,696; 0,744]** | **0,428** | 0,111 | **0,410** | **0,567** | 0,812 | **0,645** | **0,719** | **0,162** |
| **YOLOv10n** | Vortrainiert | 0,578 [0,548; 0,607] | 0,328 | 0,050 | 0,285 | 0,491 | 0,740 | 0,485 | 0,586 | 0,121 |
| **YOLOv10n** | Retrained | 0,686 [0,661; 0,712] | 0,405 | **0,127** | 0,370 | 0,557 | **0,836** | 0,588 | 0,690 | 0,199 |
| **YOLO11n** | Vortrainiert | 0,561 [0,530; 0,590] | 0,320 | 0,047 | 0,261 | 0,493 | 0,703 | 0,482 | 0,571 | 0,151 |
| **YOLO11n** | Retrained | 0,664 [0,638; 0,692] | 0,374 | 0,087 | 0,358 | 0,510 | 0,827 | 0,575 | 0,679 | 0,184 |
| **SSD-MNv2** | Vortrainiert | 0,275 [0,250; 0,298] | 0,110 | 0,005 | 0,051 | 0,225 | 0,508 | 0,322 | 0,394 | 0,417 |
| **SSD-MNv2** | Retrained | 0,556 [0,528; 0,587] | 0,242 | 0,032 | 0,184 | 0,395 | 0,751 | 0,489 | 0,592 | 0,466 |

### Leistung nach Test-Teilmengen (`mAP@0.50`: Vortrainiert → Retrained)

| Modell | Gesamt (482 Bilder) | CCTV `640×640` (204) | LLVIP Nacht `1280×1024` (140) | CAVIAR Innen `384×288` (100) | Weitere (38) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLOv5n** | 0,468 → **0,631** (+35,0 %) | 0,479 → 0,622 | 0,517 → 0,701 | 0,119 → **0,494** (4,15×) | 0,802 → 0,827 |
| **YOLOv8n** | 0,537 → **0,690** (+28,5 %) | 0,555 → 0,691 | 0,581 → 0,728 | 0,183 → **0,550** (3,00×) | 0,814 → 0,794 |
| **YOLOv9t** | 0,597 → **0,721** (+20,7 %) | 0,612 → **0,735** | 0,642 → 0,710 | 0,233 → **0,525** (2,25×) | 0,845 → 0,861 |
| **YOLOv10n** | 0,578 → **0,686** (+18,7 %) | 0,592 → 0,679 | 0,680 → **0,737** | 0,248 → **0,567** (2,29×) | 0,829 → **0,869** |
| **YOLO11n** | 0,561 → **0,664** (+18,4 %) | 0,581 → 0,674 | 0,670 → 0,673 | 0,124 → **0,508** (4,10×) | 0,867 → 0,822 |
| **SSD-MNv2** | 0,275 → **0,556** (+102,1 %) | 0,274 → 0,542 | 0,392 → 0,662 | 0,015 → **0,441** (28,6×) | 0,534 → 0,746 |

<p align="center">
  <img src="figures/fig2_pr_curves.png" width="49%" alt="Precision-Recall-Kurven">
  <img src="figures/fig3_pretrained_vs_retrained.png" width="49%" alt="Vortrainiert vs Retrained">
</p>

---

## 6. Statistische Signifikanz (Gepaarter Bootstrap-Test)

Mithilfe von 1.000 gepaarten Bootstrap-Stichproben über die 482 Testbilder und Bonferroni-Korrektur (`α/10 = 0,005` für alle 10 YOLO-Paarvergleiche):

* **`YOLOv9t` belegt signifikant Platz 1** vor allen anderen Modellen: gegenüber `YOLOv8n` (`Δ = +0,0306`, 95%-KI `[+0,0188; +0,0422]`, `p < 0,001`), `YOLOv10n` (`Δ = +0,0352`, `p < 0,001`), `YOLO11n` (`Δ = +0,0571`, `p < 0,001`), `YOLOv5n` (`Δ = +0,0895`, `p < 0,001`) und `SSD-MobileNetV2` (`Δ = +0,1647`, `p < 0,001`).
* **`YOLOv8n` vs. `YOLOv10n`** weist weder bei `mAP@0.50` (`Δ = +0,0046`, `p = 0,400`) noch bei `mAP@0.50:0.95` (`Δ = -0,0082`, `p = 0,092`) einen statistisch signifikanten Unterschied auf.
* **Alle übrigen Paarvergleiche** sowie sämtliche 6 **Retrained-gegen-Vortrainiert-Verbesserungen** sind auch nach Bonferroni-Korrektur hochsignifikant (`p < 0,001`).

---

## 7. Analyse der Falsch-Positiven (`A1 / A2 / B / C`)

Falsch-Positive mit hoher Konfidenz (`τ ≥ 0,50`) werden in vier Fehlerkategorien eingeteilt:
* **A1 (Mehrfacherkennung):** Doppelte Box auf einer bereits erkannten Person (`IoU ≥ 0,50`).
* **A2 (Lokalisierungsabweichung):** Box auf einer realen Person mit `0,30 ≤ IoU < 0,50` (z. B. Ganzkörper- statt Oberkörper-Box).
* **B (Umschließungsfehler):** `IoU < 0,30`, aber ≥ 50 % Überdeckung der kleineren Box.
* **C (Hintergrund / Nicht annotierte Person):** Keine nennenswerte Überlappung mit einer annotierten Person.

| Modell (Retrained) | FP gesamt (`τ≥0,50`) | A1 Duplikat | A2 Lokalisierung | B Umschließung | C Hintergrund | C-Anteil (%) | Median-Flächenverhältnis (A2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv5n** | 41 | 9 | 19 | 3 | 10 | 24,4 % | 2,20 |
| **YOLOv8n** | **39** | 6 | 25 | 1 | 7 | 18,0 % | 1,60 |
| **YOLOv9t** | 54 | 5 | 32 | 5 | 12 | 22,2 % | 2,18 |
| **YOLOv10n** | 54 | 16 | 27 | 5 | **6** | **11,1 %** | 1,94 |
| **YOLO11n** | 66 | 6 | 35 | 4 | 21 | 31,8 % | 2,18 |
| **SSD-MobileNetV2** | 282 | 27 | 158 | 44 | 53 | 18,8 % | 1,20 |

Die visuelle Prüfung aller Kategorie-C-Fälle (`samples/error_analysis/`) zeigt, dass diese wenigen Fehlalarme hauptsächlich auf (1) nicht annotierte bzw. am Bildrand angeschnittene reale Personen und (2) wiederkehrende statische Hintergrundobjekte in festen Kameraperspektiven zurückzuführen sind.

<p align="center">
  <img src="figures/fig4_f1_confidence.png" width="49%" alt="F1-Konfidenz-Kurve">
  <img src="figures/fig5_fp_analysis.png" width="49%" alt="FP-Analyse">
</p>

---

## 8. Inferenzgeschwindigkeit auf Edge-Hardware

Gemessen wurde der vollständige Durchsatz pro Einzelbild (**Vorverarbeitung + Modellinferenz + NMS**, `batch_size = 1`, ohne die ersten 10 Warm-up-Frames) auf einem einminütigen Überwachungsvideo in 10 Formaten (`*` = GPU-Ausführung auf Jetson Nano, übrige Werte = CPU).

| Hardware | Modell (Retrained) | PT | ONNX | OpenVINO | TensorRT | NCNN | MNN | SavedModel | GraphDef | TorchScript | TFLite |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Jetson Nano 2GB** | SSD-MNv2 |: | 1,43 | 1,66 |: |: |: |: | 2,97 |: | 2,87 |
| **Jetson Nano 2GB** | YOLOv5n | 9,30* | 10,10* | 3,30 | **14,20*** |: |: | 2,70 |: | 8,30* | 1,60 |
| **Jetson Nano 2GB** | YOLOv8n | 5,68* | 6,79* | 2,57 | 14,11* | 3,71 | 1,72 | 1,53 | 1,51 | 4,76* | 0,96 |
| **Jetson Nano 2GB** | YOLOv9t | 4,42* | 6,29* | 1,69 | 12,78* | 2,83 | 1,58 | 1,28 | 1,28 | 3,47* | 0,92 |
| **Jetson Nano 2GB** | YOLOv10n | 6,84* | 2,14 | 3,18 | Fehlgeschl. | Fehlgeschl. | 1,89 | 1,53 | 1,54 | 5,46* | 1,03 |
| **Jetson Nano 2GB** | YOLO11n | 6,96* | 6,29* | 1,90 | 13,97* | 3,24 | 1,70 | 1,56 | 1,56 | 5,71* | 1,08 |
| **Raspberry Pi 4B** | SSD-MNv2 |: | 1,61 | 1,72 |: |: |: |: | **3,77** |: | 3,47 |
| **Raspberry Pi 4B** | YOLOv5n | 1,66 | 1,92 | 2,34 |: |: |: | 2,80 |: | 2,00 | 1,80 |
| **Raspberry Pi 4B** | YOLOv8n | 1,83 | 2,16 | 3,16 |: | 2,77 | 2,09 | 1,78 | 1,78 | 1,39 | 1,06 |
| **Raspberry Pi 4B** | YOLOv9t | 1,27 | 1,89 | 2,47 |: | 2,29 | 2,08 | 1,38 | 1,43 | 1,05 | 1,06 |
| **Raspberry Pi 4B** | YOLOv10n | 1,61 | 2,17 | **3,18** |: | Fehlgeschl. | 2,17 | 1,63 | 1,69 | 1,28 | 1,14 |
| **Raspberry Pi 4B** | YOLO11n | 1,56 | 2,23 | 3,05 |: | 2,69 | 2,15 | 1,72 | 1,74 | 1,24 | 1,21 |

<p align="center">
  <img src="figures/fig7_speed_accuracy_pareto.png" width="49%" alt="Pareto-Front">
  <img src="figures/fig8_fps_heatmap.png" width="49%" alt="FPS-Heatmap">
</p>

---

## 9. Qualitative Vergleiche & Excel-Gesamtauswertung

<p align="center">
  <img src="figures/fig9_qualitative_comparison.png" width="95%" alt="Qualitativer Vergleich">
</p>

Die Excel-Arbeitsmappe `results/benchmark_results_complete.xlsx` enthält **12 strukturierte Tabellenblätter** (`Summary_Overview`, `Accuracy_Metrics`, `Resolution_Breakdown`, `Detection_Outcomes`, `FP_Error_Taxonomy`, `Bootstrap_Tests`, `Model_Specs`, `Dataset_Statistics`, `Speed_Benchmarks`, `Threshold_Sweep_F1`, `Top16_FP_Audit`, `Per_Image_Summary`).

---

## 10. Schritt-für-Schritt-Reproduktion

```bash
git clone https://github.com/bruh-404/edge-human-detection-benchmark.git
cd edge-human-detection-benchmark
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

1. **Datensatz herunterladen & entpacken:** Laden Sie `surveillance_human_detection_dataset.zip` unter [Releases `v1.0.0`](https://github.com/bruh-404/edge-human-detection-benchmark/releases/tag/v1.0.0) herunter und entpacken Sie ihn nach `dataset/`.
2. **Vollständige Evaluation & Excel-Erstellung ausführen:**
   ```bash
   python scripts/evaluate_all_models.py
   ```
   *(Mit `--reuse-predictions` werden alle Tabellen und Excel-Blätter sofort aus den gespeicherten JSON-Vorhersagen neu berechnet.)*
3. **Alle Abbildungen (300 DPI PDF & PNG) neu erzeugen:**
   ```bash
   python scripts/run_all_plots.py
   ```
4. **Geschwindigkeits-Benchmark auf Edge-Hardware starten:**
   ```bash
   python scripts/benchmark_inference_speed.py --mode benchmark --weight weights/retrained/yolov9t_retrained.pt --source /pfad/zum/video.mp4 --device 0
   ```

---

## 11. Produktiver Edge-Deployment-Dienst (`edge-guard`)

Für den direkten Praxiseinsatz an bestehenden CCTV-/DVR-Anlagen enthält das Verzeichnis **`deploy/`** einen modularen, stromausfallsicheren Edge-Dienst für **Ubuntu, Debian, Raspberry Pi OS und NVIDIA Jetson Linux**.

* **Jede Funktion einzeln schaltbar:** Umschaltung zwischen ereignisgesteuerter Aufnahme (`event_only` mit Vor-/Nachlaufpuffer im RAM) und regulärer Daueraufnahme (`continuous`), automatischer Speicherbereinigung, Mehrfach-Frame-Bestätigung, Motion Gate, ROI-Zone, Zeitplan, Privatsphäre-Masken, Telegram-/Webhook-/MQTT-/GPIO-Alarmen sowie optionalem LAN-Web-Dashboard.
* **Eigene & künftige Modellgewichte:** Unterstützt `.pt`, `.engine` (TensorRT FP16), `OpenVINO` (`*_openvino_model` / `.xml`), `.onnx`, `.tflite`, `.torchscript` und `NCNN` mit automatischer Backend-Erkennung (`backend: auto`).
* **Stromausfall-Sicherheit:** Automatischer Neustart per `systemd` (`Restart=always`) inkl. selbstständiger RTSP-Wiederverbindung.

### Ein-Klick-Installation (Ubuntu / Debian / Raspberry Pi OS / Jetson)

```bash
sudo bash -c "$(curl -Ls https://raw.githubusercontent.com/bruh-404/edge-human-detection-benchmark/main/deploy/install.sh)"
```

Nach der Installation öffnet der folgende Befehl das interaktive Steuerungsmenü:

```bash
sudo edge-guard
```

### Kurzübersicht manuelle Installation

```bash
sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip git curl ffmpeg libglib2.0-0 libgl1
git clone https://github.com/bruh-404/edge-human-detection-benchmark.git && cd edge-human-detection-benchmark/deploy
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-deploy.txt
python3 service.py --config config.yaml
```

### Vollständige technische Handbücher (3 Sprachen, PDF & Word)

Ausführliche Schritt-für-Schritt-Anleitungen zu Hardware-Verkabelung, DVR/NVR-RTSP-Adressen, GPIO-Relais, manueller Einrichtung, TensorRT-/OpenVINO-Export, `config.yaml`-Referenz und Fehlerbehebung:

* **Deutsch:** [PDF-Handbuch (DE)](docs/Edge_Guard_Technician_Manual_DE.pdf) | [Word DOCX (DE)](docs/Edge_Guard_Technician_Manual_DE.docx)
* **English:** [PDF Manual (EN)](docs/Edge_Guard_Technician_Manual_EN.pdf) | [Word DOCX (EN)](docs/Edge_Guard_Technician_Manual_EN.docx)
* **Persisch (فارسی):** [PDF-Handbuch (FA)](docs/Edge_Guard_Technician_Manual_FA.pdf) | [Word DOCX (FA)](docs/Edge_Guard_Technician_Manual_FA.docx)

---

## 12. Zitierung & Lizenz

```bibtex
@misc{rezaeinour2026edgehumandetection,
  author       = {Saeed Rezaei Nour and Amirhossein Eslami and Reza Afrouzian},
  title        = {Comparative Performance Evaluation of YOLOv5--v11 and SSD-MobileNetV2 Architectures on Edge Hardware for Real-Time Human Detection in Smart Surveillance Systems},
  year         = {2026},
  howpublished = {\url{https://github.com/bruh-404/edge-human-detection-benchmark}}
}
```

Veröffentlicht unter der [GNU General Public License v3.0](LICENSE).
