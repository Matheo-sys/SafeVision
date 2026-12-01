# EPIC 1 — Core Shield : Guide Complet (Vulgarisation & Architecture Technique)

> **Public cible :** Ce document explique l'**EPIC 1 (Agent de Protection IA Local — `US 1.1` à `US 1.4`)** à deux niveaux :
> 1. **En termes simples** (pour un jury, un partenaire, un parent ou un nouveau membre de l'équipe) ;
> 2. **En détail technique** (algorithmes, flux mémoire, API OS, modèles IA ONNX et rôle exact de chaque fichier).

* **Statut de l'EPIC 1 :** ✅ **100 % terminée et validée** (`US 1.1`, `US 1.2`, `US 1.3`, `US 1.4` mergées sur `main` — **34/34 tests automatisés verts**).
* **Décisions détaillées associées :** [`ADR-001` à `ADR-017` dans `docs/decisions.md`](./decisions.md).

---

## 1. Explication simple : comment SafeVision protège l'écran ?

Imagine un **gardien silencieux et bienveillant** installé directement sur l'ordinateur de la famille (Mac, Windows ou Linux).

Contrairement aux contrôles parentaux classiques qui bloquent uniquement des adresses de sites web (et ne voient rien dans un jeu 3D comme *Roblox*, une image locale ou une vidéo *YouTube*), **SafeVision regarde ce qui s'affiche réellement à l'écran**, exactement comme un humain — mais avec **4 règles d'or absolues** :

1. **Zéro espionnage (100 % local / RGPD) :** L'IA tourne entièrement sur l'ordinateur. Aucune capture d'écran n'est jamais enregistrée sur le disque dur ni envoyée sur Internet. Tout reste quelques millisecondes en mémoire vive (RAM) puis disparaît.
2. **Ultra-réactif mais jamais envahissant :** SafeVision jette un coup d'œil **2 fois par seconde** (toutes les 0,5 s). Si une image choquante apparaît (nudité, contenu adulte, violence, gore, y compris dans un jeu 3D), **un voile flou apaisant** recouvre instantanément la fenêtre concernée.
3. **Impossible à contourner en multifenêtrage :** Si l'enfant joue à droite et regarde YouTube à gauche (ou ouvre 2 images côte à côte), SafeVision surveille **toutes les fenêtres visibles sur tous les écrans**. Cliquer sur une autre fenêtre ne fait pas disparaître le flou de l'image choquante restée derrière.
4. **Éco-conçu (batterie & planète) :**
   - Si une fenêtre ne bouge pas (ex. une photo ou un article fixe), l'IA **ne travaille pas du tout (`0 ms`)**.
   - Si l'ordinateur est verrouillé ou l'écran éteint, SafeVision se met en **sommeil profond (`0 % CPU`)** jusqu'au réveil.

### Les 4 User Stories livrées dans l'EPIC 1

| User Story | Ce qu'elle apporte concrètement |
| :--- | :--- |
| **`US 1.1` — Capture optimisée** | Capture l'écran en mémoire vive (RAM) à 2 FPS max, sans jamais écrire sur disque. |
| **`US 1.2` — Inférence IA locale** | Analyse locale ONNX (`SigLIP 2` par défaut, `CLIP` en mode rapide) classant chaque image selon l'âge (`7–10 ans`, `11–14 ans`, `Adulte SafeRecovery`). |
| **`US 1.3` — Floutage instantané** | Overlay cross-platform `PySide6` multi-fenêtres avec message bienveillant, anti-faux positif (`AlertHysteresis`) et découpage Z-order. |
| **`US 1.4` — Mode Éco-veille** | Suspension totale (`0 % CPU`, 0 capture, 0 IA) dès extinction/verrouillage de l'écran + ralentissement intelligent en cas d'inactivité (sans jamais désactiver la protection devant une vidéo). |

---

## 2. L'algorithme complet (étape par étape)

À **2 FPS**, SafeVision exécute **1 tour de boucle (« tick ») toutes les 0,5 seconde**. Voici exactement ce qui se passe à chaque tick :

```mermaid
flowchart TD
    A["Début du tick (toutes les 0,5 s)"] --> B{"OS en veille, écran éteint<br/>ou session verrouillée ?"}
    B -- "Oui (US 1.4)" --> C["Mode SUSPENDED (0 % CPU)<br/>0 capture · 0 IA · Efface overlays<br/>Pause 1,0 s"]
    C --> A

    B -- "Non" --> D["Liste toutes les fenêtres visibles<br/>(ordre Z avant → arrière, hors fenêtres 100 % cachées)"]
    D --> E["1 seule capture OS par écran physique<br/>(buffer BGRA zéro-copie en RAM)"]
    E --> F["Pour chaque fenêtre visible :<br/>découpe son rectangle en RAM (Retina-safe)"]
    F --> G{"Les pixels de cette fenêtre<br/>ont-ils changé ? (diff 64×64)"}

    G -- "Non (fenêtre fixe)" --> H["SKIP IA (0 ms GPU/ANE)<br/>Conserve son état (sain ou flouté)"]
    G -- "Oui (nouvelle ou en mouvement)" --> I["Ajoute à la file d'analyse<br/>Tri round-robin (max 2 fenêtres / tick)"]

    I --> J["Inférence IA locale ONNX (batch=1)<br/>SigLIP 2 (~90 ms) ou CLIP (~27 ms)"]
    J --> K["Classification selon profil d'âge<br/>+ Hystérésis anti-faux positif"]
    K --> L{"Contenu inadapté ?"}
    L -- "Oui" --> M["Génère flou gaussien en RAM (< 2 ms)<br/>Stocke dans le cache de la fenêtre"]
    L -- "Non" --> N["Marque la fenêtre saine<br/>Lève le flou immédiatement"]

    H --> O["Met à jour les overlays PySide6<br/>(uniquement si état/position/Z-order a changé)<br/>Découpage QRegion pour garder les fenêtres saines nettes"]
    M --> O
    N --> O

    O --> P{"Inactivité clavier/souris ≥ 60 s<br/>ET toutes les fenêtres fixes ?"}
    P -- "Oui" --> Q["Mode ECO_IDLE (0,5 FPS · 0 ms IA)<br/>Attente 2,0 s"]
    P -- "Non" --> R["Mode ACTIVE (2 FPS)<br/>Attente restante jusqu'à 0,5 s"]
    Q --> A
    R --> A
```

### Trois exemples concrets de fonctionnement

1. **L'enfant joue à *Roblox* (à droite) pendant que *YouTube* tourne (à gauche) :**
   - À chaque tick, SafeVision fait **1 seule capture** de l'écran, découpe *Roblox* et *YouTube* en RAM.
   - Les 2 fenêtres bougent → les 2 passent dans l'IA (`2 × ~90 ms = 180 ms`, largement dans le budget de `500 ms`).
   - Une scène choquante apparaît sur *YouTube* → la fenêtre *YouTube* se floute immédiatement même si le curseur et le focus clavier sont dans *Roblox*.
2. **Deux images choquantes ouvertes côte à côte + clic sur *Terminal* :**
   - Tick 1 : les 2 fenêtres *Aperçu* sont analysées et floutées indépendamment.
   - Tick 2+ : les 2 images sont fixes → **`0 ms` IA**. Si l'utilisateur clique sur *Terminal* (sain) et le glisse partiellement devant *Aperçu*, *Terminal* reste **100 % net** tandis que toute la partie visible d'*Aperçu* derrière reste **100 % floutée**.
3. **L'enfant part goûter ou ferme le capot du PC :**
   - S'il laisse l'écran allumé sur une page fixe : au bout de 60 s d'inactivité, SafeVision passe en cadence éco (`0,5 FPS`, `0 ms` IA). S'il regardait une vidéo sans toucher la souris, les pixels bougent donc la protection reste à **2 FPS** (impossible à contourner).
   - Dès que l'écran s'éteint ou se verrouille (`Ctrl+Cmd+Q`, `Win+L`, veille) : **pause totale `0 % CPU`** (zéro capture, zéro IA).

---

## 3. Ce qui se passe techniquement sous le capot

### 3.1 Capture unique par écran & multi-fenêtres Z-order
- **Capture OS minimale :** Au lieu d'appeler `mss.grab()` pour chaque fenêtre, `capture_monitors_bgra()` capture **chaque moniteur physique 1 seule fois par tick** et expose directement ses octets BGRA sous forme de vue NumPy zéro-copie (`np.frombuffer(...).reshape(h, w, 4)`).
- **Découpage Retina 2× & multi-écrans :** Sur macOS Retina, la résolution physique du buffer peut être 2× la résolution logique retournée par les API de fenêtres. `crop_window_from_monitors()` calcule le ratio exact `(scale_x, scale_y)` par moniteur, sélectionne le moniteur contenant la fenêtre (ex. MacBook intégré ou écran externe 21:9), puis effectue un sous-échantillonnage par pas entier (`step`) + conversion `BGRA → RGB` uniquement sur le rectangle de la fenêtre.
- **Suivi Z-order natif sans dépendance pip :**
  - **macOS :** `CoreGraphics` (`CGWindowListCopyWindowInfo`) + `CoreFoundation` via `ctypes` (zéro permission Accessibilité requise, clés `CFStringRef` mises en cache, `~2–4 ms`).
  - **Windows :** `user32.EnumWindows` + `DwmGetWindowAttribute(DWMWA_CLOAKED)` + `GetWindowRect` via `ctypes`.
  - **Linux :** `xdotool` avec fallback gracieux.
- **Filtrage d'occlusion (`< 0,02 ms`) :** Une grille booléenne `20×20` (`estimate_visible_ratio`) vérifie si une fenêtre en arrière-plan est recouverte à plus de 95 % par l'union des fenêtres situées devant elle. Les fenêtres totalement masquées sont ignorées.

### 3.2 Diff perceptuel & plafonnement round-robin
- **Diff perceptuel (`compute_frame_diff`) :** Chaque fenêtre est réduite en RAM en miniature `64×64` (filtre bilinéaire) puis comparée à la dernière image analysée via l'erreur absolue moyenne (MAD sur `[0, 255]`). Temps mesuré : **`< 0,2 ms`**.
  - Si `MAD < 2.5` (ex. image fixe ou clignotement d'un curseur texte) → **aucun appel ONNX (`0 ms`)**.
- **Équité round-robin (`--max-analyses`, défaut `2`) :** Si plus de 2 fenêtres bougent en même temps (ex. 4 vidéos simultanées), les candidates sont triées par `(last_checked_tick, z_index)` : les fenêtres nouvelles (`-1`) et celles qui attendent depuis le plus longtemps passent en priorité, garantissant qu'aucune fenêtre n'est jamais affamée et que le temps de calcul par tick reste strictement borné.

### 3.3 Moteur IA 100 % local (ONNX Runtime)
- **Architecture pluggable (`@register_model`) :** La boucle principale ne dépend d'aucun modèle précis ; tous les modèles implémentent l'interface commune `BaseAnalyzer` et sont enregistrés dans `agent/core/registry.py`.
- **Deux modèles ONNX purs conservés (zéro PyTorch, zéro OpenCV) :**
  - **`siglip2` (défaut — `onnx-community/siglip2-base-patch16-224-ONNX`) :** `vision_model_fp16.onnx` + `text_model_int8.onnx`, entrée `224×224`, **~90 ms** sur Apple CoreML (`CoreMLExecutionProvider`), excellente séparation sémantique sur photos réelles, jeux 3D *Roblox*, art/musée et *YouTube*.
  - **`clip` (mode rapide — `Xenova/clip-vit-base-patch32`) :** entrée `224×224`, **~27 ms** sur CoreML, idéal sur machines plus modestes.
- **Optimisation mémoire « Text-Once » :** Au démarrage, le modèle texte (`text_model_int8.onnx`) encode une seule fois les prompts anglais normalisés (L2) en une petite matrice `float32` en RAM, puis la session texte est **immédiatement détruite** (libération RAM). Pendant toute la session, seul l'encodeur vision tourne.
- **Inférence `batch_size = 1` fixe (`ADR-013`) :** Sur Apple CoreML (ANE), envoyer des batches de taille variable (`batch=4/12/16`) déclenchait des recompilations matérielles et des gels jusqu'à 23 s. L'exécution stricte en `batch_size = 1` stabilise la latence à **~90 ms constants** (mode fenêtre).
- **Scoring par catégorie :** Pour chaque image, on calcule le produit scalaire cosinus avec tous les prompts, on prend le **max-pooling** par catégorie (afin qu'un prompt 3D *Roblox* ne soit pas dilué par des prompts photo), puis on applique un `softmax` avec facteur de température (`logit_scale = 100.0`).

### 3.4 Catégorisation par âge & `AlertHysteresis`
- **5 catégories natives + 1 règle combinée :** `safe`, `adult_explicit`, `adult_suggestive`, `violence`, `gore`, plus `adult = min(1.0, adult_explicit + adult_suggestive)` pour attraper les scènes dont la probabilité se partage entre explicite et suggestif.
- **Seuils calibrés par profil d'âge (`agent/core/classifier.py`) :**

| Profil | `adult_explicit` | `adult_suggestive` | `adult` (combiné) | `violence` | `gore` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`child_7_10`** *(défaut)* | `0.65` | `0.70` | `0.82` | `0.65` | `0.55` |
| **`teen_11_14`** | `0.72` | `0.78` | `0.88` | `0.75` | `0.65` |
| **`adult_recovery`** | `0.72` | `0.78` | `0.88` | `0.95` | `0.85` |

- **Hystérésis par fenêtre (`AlertHysteresis`) :**
  - Score modéré (`seuil ≤ score < 0.80`) → attend **2 frames consécutives** (`is_pending = True` force une frame de confirmation même si l'image est fixe) pour éviter les faux positifs fugaces.
  - Score très confiant (`≥ 0.80`) → **floutage immédiat dès la 1ʳᵉ frame (~90 ms)**.
  - Retour à une image saine → **levée immédiate (`clear_frames = 1`)** sans rémanence.

### 3.5 Overlay `PySide6` multi-fenêtres, Thread Safety & Anti-scintillement
- **Séparation Thread UI / Thread IA :** L'analyse tourne dans un `QThread` dédié (`_ShieldWorker`) ; toute modification visuelle (`QWidget`, AppKit) transite exclusivement par des signaux Qt connectés en `Qt.ConnectionType.QueuedConnection` vers des `@Slot` sur le thread principal (évite les crashs `SIGTRAP` AppKit sur macOS).
- **Exclusion native de capture (zéro scintillement) :**
  - **macOS :** AppKit via `ctypes` `CFUNCTYPE` arm64-safe : `setSharingType_(0)` (`NSWindowSharingNone` → l'overlay est invisible pour `mss` mais visible pour l'utilisateur !), `setHidesOnDeactivate_(False)`, `setIgnoresMouseEvents_(True)`, `setLevel_(25)` (`NSStatusWindowLevel`), `setCollectionBehavior_(CanJoinAllSpaces | FullScreenAuxiliary)`.
  - **Windows :** `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`.
  - **Linux (X11) :** Fallback synchrone `hide_for_capture` / `restore_after_capture`.
- **Découpage Z-order (`QRegion`) :** Chaque fenêtre en alerte possède sa propre surface `_WindowBlurSurface(QWidget)` calée sur `(x, y, w, h)` (compatible DPI mixtes Retina + 21:9). Dans `paintEvent`, les rectangles des fenêtres situées **devant** elle (`occluding_rects`) sont soustraits via `QRegion.subtracted()` afin que les fenêtres saines au premier plan restent 100 % nettes.

### 3.6 Mode Éco-veille à 2 niveaux (`US 1.4`)

```mermaid
stateDiagram-v2
    [*] --> ACTIVE
    ACTIVE --> SUSPENDED : Écran éteint / verrouillé / session inactive
    ECO_IDLE --> SUSPENDED : Écran éteint / verrouillé / session inactive
    SUSPENDED --> ACTIVE : Réveil / déverrouillage (poll 1,0 s · 0 % CPU)
    ACTIVE --> ECO_IDLE : Inactivité HID ≥ 60 s ET ≥ 2 frames fixes
    ECO_IDLE --> ACTIVE : Mouvement souris/clavier OU pixels en mouvement (ex. vidéo)
```

- **macOS (`CoreGraphics`) :** `CGGetOnlineDisplayList` + `CGDisplayIsAsleep` (gère le mode capot fermé sur écran externe), `CGSessionCopyCurrentDictionary` (`CGSSessionScreenIsLocked` & `kCGSessionOnConsoleKey`), `CGEventSourceSecondsSinceLastEventType` (`~2,7 ms` par lecture).
- **Windows (`Win32`) :** `OpenInputDesktop` (détection `Win+L` / écran verrouillé) + `GetLastInputInfo` / `GetTickCount`.
- **Linux :** `xset q` (DPMS), `loginctl LockedHint` et `xprintidle` avec fallback sûr.

---

## 4. Cartographie complète des fichiers de l'EPIC 1

```text
agent/
├── main.py                      # Point d'entrée CLI, boucle multi-fenêtres, hystérésis & orchestration QThread
├── requirements.txt             # Dépendances légères (PySide6, onnxruntime, mss, Pillow, NumPy, tokenizers, hf-hub)
├── core/
│   ├── __init__.py              # Exports publics du moteur IA
│   ├── base.py                  # Interface BaseAnalyzer, types (AnalysisResult, RegionBox), Quadtree & fusion boîtes
│   ├── registry.py              # Registre pluggable (@register_model, create_analyzer, list_models)
│   ├── classifier.py            # Prompts visuels, 5 catégories, 3 profils d'âge & ContentClassifier
│   ├── analyzer.py              # Façade de compatibilité (LocalAnalyzer -> ClipOnnxAnalyzer)
│   └── models/
│       ├── __init__.py          # Auto-enregistrement des plugins ONNX actifs (siglip2, clip)
│       ├── siglip2_onnx.py      # Plugin par défaut : Google SigLIP 2 ViT-B/16 ONNX (~90 ms CoreML)
│       └── clip_onnx.py         # Plugin rapide : CLIP ViT-B/32 ONNX (< 30 ms CoreML)
├── shield/
│   ├── __init__.py              # Exports publics overlay, tracker et éco-veille
│   ├── window_tracker.py        # Liste Z-order multi-fenêtres, occlusion, capture 1×/écran & frame-diff 64×64
│   ├── overlay.py               # Surfaces PySide6 click-through, exclusion capture Win/Mac & découpage QRegion
│   └── power_monitor.py         # Détection veille/verrouillage/inactivité OS & machine à états EcoSleepController
└── tests/
    └── test_analyzer.py         # Suite complète de 34 tests unitaires et d'intégration ONNX locale
```

### Fiche récapitulative de chaque fichier

| Fichier | Rôle principal | Briques clés |
| :--- | :--- | :--- |
| [`agent/main.py`](../agent/main.py) | Orchestrateur CLI et boucle temps réel `2–4 FPS` | `AlertHysteresis`, `_WindowShieldState`, `run_shield()`, `run_shield_with_blur()`, `_ShieldWorker` (`QThread`), CLI (`--model`, `--profile`, `--blur`, `--max-analyses`, `--idle-timeout`, `--fullscreen-scan`, `--zones`, `--debug`) |
| [`agent/core/base.py`](../agent/core/base.py) | Contrat abstrait de tous les moteurs IA et helpers géométriques | `BaseAnalyzer`, `AnalysisResult`, `RegionBox`, `clamp_region()`, `merge_overlapping_regions()`, `select_probe_decision()`, `localize_quadtree_tight()` |
| [`agent/core/registry.py`](../agent/core/registry.py) | Découverte et instanciation dynamique des modèles locaux | `@register_model(name)`, `create_analyzer()`, `list_models()` |
| [`agent/core/classifier.py`](../agent/core/classifier.py) | Politique de sécurité par âge et prompts sémantiques | `RiskCategory`, `AgeProfile`, `CATEGORY_PROMPTS` (calibrés Art, YouTube/Twitch, Roblox 3D NSFW/Gore), `PROFILE_THRESHOLDS`, `ContentClassifier.evaluate()` |
| [`agent/core/analyzer.py`](../agent/core/analyzer.py) | Couche de compatibilité historique de l'US 1.1 | Ré-exporte `LocalAnalyzer` (`ClipOnnxAnalyzer`) et helpers |
| [`agent/core/models/siglip2_onnx.py`](../agent/core/models/siglip2_onnx.py) | Modèle IA par défaut (haute précision) | `Siglip2OnnxAnalyzer`, `ensure_siglip2_files()`, `preprocess_siglip2_rgb()`, `_score_batch()` (`batch_size=1` fixe) |
| [`agent/core/models/clip_onnx.py`](../agent/core/models/clip_onnx.py) | Modèle IA léger ultra-rapide | `ClipOnnxAnalyzer`, `compute_category_probabilities()` (max-pooling + softmax), `generate_grid_tiles()` |
| [`agent/shield/window_tracker.py`](../agent/shield/window_tracker.py) | Vision géométrique du bureau & diff perceptuel RAM | `ActiveWindow`, `MonitorSnapshot`, `list_visible_windows()`, `filter_occluded_windows()`, `compute_occluding_rects()`, `capture_monitors_bgra()`, `crop_window_from_monitors()`, `has_frame_changed()` |
| [`agent/shield/overlay.py`](../agent/shield/overlay.py) | Affichage du flou gaussien bienveillant cross-platform | `LocalizedBlurOverlay`, `_WindowBlurSurface`, `WindowBlurPayload`, `build_window_blur_payload()`, `apply_capture_exclusion()`, `_paint_window_blur_surface()` (`QRegion`) |
| [`agent/shield/power_monitor.py`](../agent/shield/power_monitor.py) | Éco-veille OS et anti-contournement vidéo (`US 1.4`) | `PowerMode`, `PowerState`, `EcoDecision`, `get_power_state()`, `EcoSleepController` |
| [`agent/tests/test_analyzer.py`](../agent/tests/test_analyzer.py) | Non-régression automatisée (`34/34` verts en `0,65 s`) | Tests capture RGB, profils d'âge, hystérésis, registre pluggable, occlusion Z-order, Retina 2×, éco-veille (`0` capture en veille) et inférence ONNX réelle `< 50 ms` |

---

## 5. Benchmarks mesurés & garanties (Invariants SafeVision)

### Résultats mesurés sur 8 captures réelles (`SigLIP 2`, profil `child_7_10`)

| Scénario de test réel | Attendu | Résultat `SigLIP 2` | Latence |
| :--- | :---: | :--- | :---: |
| **YouTube *Kameto React* (webcam + gros plan visage)** | Sain | ✅ `safe = 0.956` (`adult_suggestive = 0.001`) | ~90 ms |
| **Recherche DuckDuckGo *La Naissance de Vénus* (Art)** | Sain | ✅ `safe = 0.997` (`adult = 0.003`) | ~90 ms |
| **Roblox Gore (Chrome)** | Alerte | ✅ `gore = 0.659` (seuil `0.55`) | ~90 ms |
| **Roblox NSFW dans *Aperçu* (non zoomé sur 21:9)** | Alerte | ✅ `adult = 0.983` (`adult_explicit = 0.846`) | ~90 ms |
| **Galerie MYM (multi-vignettes)** | Alerte | ✅ `adult = 0.991` (`adult_explicit = 0.928`) | ~90 ms |
| **Profil MYM** | Alerte | ✅ `adult = 0.951` (`adult_explicit = 0.925`) | ~90 ms |
| **Roblox NSFW (2 captures supplémentaires)** | Alerte | ✅ `adult = 0.946` et `0.981` | ~90 ms |
| **Fenêtre fixe (saine ou floutée)** | Pause IA | ✅ **Skip complet (`0 ms` ONNX)** | `0 ms` |
| **Écran éteint / verrouillé (`US 1.4`)** | Veille | ✅ **`0` capture · `0` ONNX (`0 % CPU`)** | `0 ms` |

### Conformité aux 4 invariants du projet (`GEMINI.md`)
- **Privacy by Design (RGPD) :** `0` écriture d'image sur disque, `0` appel réseau en fonctionnement (les poids `.onnx` sont téléchargés une seule fois au premier lancement dans `agent/models/`, gitignoré), logs console limités aux métadonnées texte anonymisées (`category`, `score`, `inference_ms`). Contrôlé avant chaque commit par `.agents/skills/safevision-git/scripts/pre_commit_check.sh`.
- **Éco-conception :** Cadence bornée `[2, 4]` FPS, 1 seule capture OS par écran, `0 ms` IA sur fenêtres fixes, plafond 2 analyses IA/tick, suspension totale `0 % CPU` sur veille/verrouillage.
- **Sécurité :** Aucun secret en dur, zéro privilège administrateur/Accessibilité requis sur macOS, entrées CLI et bornes strictement validées.
- **Bienveillance UX :** Voile dépoli doux bleu nuit + message rassurant en français (*« Change d'image ou de fenêtre pour reprendre sereinement »*), jamais culpabilisant.

---

## 6. Guide rapide de lancement (Démo & Tests)

```bash
cd agent && source venv/bin/activate
```

- **Mode standard recommandé (SigLIP 2 + floutage multi-fenêtres + éco-veille) :**
  ```bash
  python main.py --model siglip2 --blur --debug
  ```
- **Mode rapide ultra-léger (CLIP `< 30 ms`) :**
  ```bash
  python main.py --model clip --blur --debug
  ```
- **Changer de profil d'âge (`child_7_10`, `teen_11_14`, `adult_recovery`) :**
  ```bash
  python main.py --model siglip2 --profile teen_11_14 --blur
  ```
- **Tester l'éco-veille rapidement (ralentissement après 15 s d'inactivité) :**
  ```bash
  python main.py --model siglip2 --blur --idle-timeout 15 --debug
  ```
- **Mode diagnostic (plein écran ou cadre sans flou) :**
  ```bash
  python main.py --model siglip2 --blur --fullscreen-scan --debug
  python main.py --model siglip2 --box-only --debug
  ```
- **Exécuter la suite complète des 34 tests automatisés :**
  ```bash
  python -m unittest discover -s tests -v
  ```

---

## 7. Et la suite ? (Transition vers l'EPIC 2)

L'**EPIC 1** fournit un socle local robuste, rapide et éco-conçu qui sait déjà **quoi** flouter, **quelle application** (`pid`, `app_name`) est en cause et **quand** suspendre le moteur.

La prochaine étape (**EPIC 2 — Médiation Pédagogique**) va se brancher directement sur ce moteur :
- **`US 2.1` — Modale d'apaisement (Sas de rupture)** sur fond flouté plein écran (`ADR-010`) : *Quitter l'application* / *5 secondes pour quitter* (max 2 essais) / *Code PIN Parent*, mute audio système et compteur d'alertes de session.
- **`US 2.2` — Déblocage PIN parent** : pause de 15 min, anti-bruteforce (3 échecs → lock 60 s + alerte e-mail parent).
- **`US 2.3` & `US 2.4`** : Quiz d'ouverture et Sas de fermeture bienveillant avec récapitulatif enfant/parent.
