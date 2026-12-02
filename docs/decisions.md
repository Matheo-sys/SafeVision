# DECISIONS.md — Journal des Décisions (ADR) — SafeVision

> **Règle obligatoire (pour Antigravity et les contributeurs) :**
> À chaque nouvelle décision technique, architecturale, produit, UX, IA ou de workflow prise ensemble, **ajoute une nouvelle entrée datée (`ADR-XXX`)** dans ce fichier avant de clôturer la tâche/le commit. Ne supprime jamais une ancienne décision : si une décision évolue ou est remplacée, change son statut en `Remplacée par ADR-XXX` et crée la nouvelle entrée.

---

## Gabarit d'une nouvelle décision

```markdown
## ADR-XXX — Titre court de la décision
- **Date :** JJ/MM/AAAA
- **Statut :** Validée | En expérimentation | Remplacée par ADR-YYY
- **Périmètre :** `agent` / `api` / `web` / `infra` / `git` / `docs`
- **Contexte :** Quel problème ou besoin a déclenché cette décision ?
- **Options étudiées :** Liste concise des alternatives comparées.
- **Décision retenue :** Ce qui a été choisi.
- **Justification & mesures :** Pourquoi ce choix (benchmarks, contraintes RGPD/CPU/OS).
- **Conséquences & compromis :** Impacts positifs, limites connues, dette éventuelle.
```

---

## ADR-001 — Workflow Git, `.gitignore` RGPD & Skill projet (`safevision-git`)
- **Date :** 30/11/2026
- **Statut :** Validée
- **Périmètre :** `git`, `docs`
- **Contexte :** Initialisation du dépôt SafeVision avec besoin de protéger strictement les invariants RGPD (aucune capture/vidéo versionnée), la sécurité OWASP/ANSSI (aucun secret/`.env`) et le poids du dépôt (modèles IA lourds `.onnx`/`.tflite`).
- **Options étudiées :**
  1. Utilisation libre de Git sans automatisation locale.
  2. Mise en place d'un skill projet dédié (`.agents/skills/safevision-git/`) accompagné d'un script de contrôle pré-commit local.
- **Décision retenue :** Initialisation sur la branche principale `main` connectée à `git@github.com:Matheo-sys/SafeVision.git`, stratégie de branches par User Story (`feat/us-<id>-<slug>`), Conventional Commits stricts en anglais avec scopes monorepo (`agent`, `api`, `web`, `infra`, `docs`, `git`, `ci`, `deps`), `.gitignore` complet et script exécutable [`.agents/skills/safevision-git/scripts/pre_commit_check.sh`](../.agents/skills/safevision-git/scripts/pre_commit_check.sh).
- **Justification & mesures :** Automatise le blocage avant commit des `.env`, clés privées/Stripe, captures d'écran, modèles `*.onnx`/`*.tflite`, fichiers > 5 Mo et messages hors convention.
- **Conséquences & compromis :** Légère discipline supplémentaire (passage du script avant chaque commit), mais historique propre, auditable et sans fuite de secrets ni de médias.

---

## ADR-002 — Stack Agent Desktop en Python 3.13 + ONNX Runtime & Capture RGB proportionnelle
- **Date :** 30/11/2026
- **Statut :** Validée
- **Périmètre :** `agent`
- **Contexte :** Verrouiller la stack de l'agent client lourd (US `1.1.1`) pour capturer l'écran à 2–4 FPS en RAM et exécuter une inférence locale `< 50 ms` avec un objectif `< 5 % CPU` et zéro écriture disque.
- **Options étudiées :**
  1. **Rust (Tauri)** : binaire ultra-léger mais itération IA plus lente en phase MVP.
  2. **Python 3.13** (`mss`, `Pillow`, `NumPy`, `onnxruntime`) : prototypage rapide de l'écosystème IA local et packaging ultérieur possible.
- **Décision retenue :** Verrouillage de **Python 3.13** dans `agent/` avec `mss.MSS()`, redimensionnement proportionnel en RAM (`PIL`, filtre `BILINEAR`, ratio 16:10 préservé), format **RGB** et inférence locale **ONNX Runtime** priorisant `CoreMLExecutionProvider` (Apple Silicon) avec repli automatique `CPUExecutionProvider`.
- **Justification & mesures :**
  - L'inspection de `nudenet 3.4.2` a révélé deux bugs amont : l'argument `providers` était commenté en interne (forçant CPU ~20 ms au lieu de CoreML ~10,6 ms) et `_read_image()` appliquait `COLOR_RGBA2BGR` puis `blobFromImage(swapRB=True)`, inversant les canaux R/B si on passait du BGR.
  - Le redimensionnement forcé en `640×360` déformait les écrans MacBook `1512×982` (16:10) et faisait chuter la confiance de détection (`0.372` → `0.513` une fois le ratio conservé et le RGB rétabli).
  - Latence mesurée en boucle live 2 FPS : **~19–24 ms** (< 50 ms).
- **Conséquences & compromis :** Empreinte mémoire Python supérieure à Rust, mais vélocité d'expérimentation IA maximale sur les Sprints 1–2.

---

## ADR-003 — Passage de `NudeNet 320n` seul à `CLIP ViT-B/32 ONNX` avec max-pooling multi-prompts
- **Date :** 30/11/2026
- **Statut :** Validée (en cours de comparaison avec d'autres modèles via ADR-004)
- **Périmètre :** `agent`
- **Contexte :** Lors des tests réels de l'US `1.1.1` et du démarrage de l'US `1.1.2` (catégorisation `adult`, `violence`, `gore` selon l'âge), les limites de `NudeNet 320n` sont apparues : aucun déclenchement sur des pages suggestives/lingerie (`mym.fans` → uniquement `FACE_FEMALE 0.84` même sur la bannière recadrée), aucune couverture des avatars 3D/Roblox NSFW, ni de la violence/gore.
- **Options étudiées :**
  1. Rester sur `NudeNet` (`320n` ou `640m`) : détecteur anatomique uniquement, aveugle au suggestif habillé, aux jeux 3D, à la violence et au gore.
  2. Utiliser un modèle vision-langage léger en ONNX pur (**`Xenova/clip-vit-base-patch32`** : `vision_model_fp16.onnx` + `text_model_int8.onnx`, sans PyTorch au runtime).
- **Décision retenue :** Adoption de **CLIP ViT-B/32 ONNX** comme moteur par défaut :
  - Encodage des prompts texte **une seule fois au démarrage** via `text_model_int8.onnx`, puis libération du modèle texte de la RAM.
  - **Max-pooling par catégorie** (`compute_category_probabilities`) plutôt que moyenne des embeddings, afin de préserver la précision sur des styles visuels distincts (photos réelles, peintures, avatars 3D Roblox NSFW / Rule 34).
  - 3 profils calibrés dans [`agent/core/classifier.py`](../agent/core/classifier.py) : `child_7_10`, `teen_11_14`, `adult_recovery` + règle cumulée `adult = adult_explicit + adult_suggestive` + prompt `safe` couvrant les écrans vides/unis.
- **Justification & mesures :** En une passe unique ONNX CoreML (~27–35 ms) :
  - Écran sain : `safe = 0.870–0.952` (`[OK]`).
  - *Vénus* (écran partagé) : `adult_explicit = 0.894` (`adult = 0.977`).
  - `mym.fans` (écran partagé) : `adult_suggestive = 0.765` (`adult = 0.997`).
  - **4/4 images Roblox NSFW** : `adult = 0.787 à 0.984` (y compris en écran partagé avec terminal : `0.867`).
- **Conséquences & compromis :** CLIP est un classifieur global de scène (ne produit pas nativement de bounding boxes pixel-précises), ce qui nécessite une stratégie de localisation séparée (voir ADR-005). Les poids locaux sont stockés dans `agent/models/` (ignoré par Git).

---

## ADR-004 — Architecture IA pluggable multi-modèles (`agent/core/registry.py`)
- **Date :** 30/11/2026
- **Statut :** Validée
- **Périmètre :** `agent`
- **Contexte :** Besoin de tester et comparer rapidement plusieurs modèles IA locaux (ONNX, détecteurs, VLM) en conditions réelles avant de figer le modèle de production, sans réécrire la boucle de capture ni l'overlay de floutage.
- **Options étudiées :**
  1. Modifier `analyzer.py` à chaque test de modèle (risque de régression, comparaisons difficiles).
  2. Isoler chaque modèle en plugin derrière un contrat unique et un registre central.
- **Décision retenue :** Mise en place de [`agent/core/base.py`](../agent/core/base.py) (`BaseAnalyzer`, `AnalysisResult`, `RegionBox` en coordonnées normalisées `[0.0, 1.0]`), [`agent/core/registry.py`](../agent/core/registry.py) (`@register_model`, `create_analyzer`, `list_models`) et du dossier `agent/core/models/` contenant `clip`, `nudenet`, `hybrid` (et extensibles en 1 fichier). Sélection via un seul flag CLI : `python main.py --model <nom>`.
- **Justification & mesures :** Zéro couplage entre la capture/UI et le moteur IA ; les coordonnées normalisées `[0, 1]` sont indépendantes du scaling Retina/HiDPI.
- **Conséquences & compromis :** Contrat strict à respecter pour chaque nouveau plugin, mais ajout/comparaison d'un modèle en quelques dizaines de lignes sans toucher à `main.py` ni à `overlay.py`.

---

## ADR-005 — UI Desktop cross-platform en `PySide6` (Qt 6), floutage ciblé & Quadtree 2 niveaux
- **Date :** 30/11/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Activer un floutage visuel **uniquement sur les zones/images en alerte** (et non sur tout l'écran) pour évaluer les modèles en conditions réelles, tout en garantissant une compatibilité **Windows, macOS et Linux** (qui servira aussi aux futures modales pédagogiques de l'EPIC 2 et SafeRecovery).
- **Options étudiées :**
  1. `pyobjc-framework-Cocoa` : ultra-léger mais limité à macOS uniquement (rejeté sur exigence Win/Mac/Linux).
  2. `Tkinter` : limité pour les overlays transparents click-through et les interfaces modernes.
  3. **`PySide6` (Qt 6 officiel)** : natif Win/Mac/Linux, riche, maintenu officiellement.
- **Décision retenue :**
  - Verrouillage de **`PySide6`** dans [`agent/shield/overlay.py`](../agent/shield/overlay.py) : fenêtre transparente plein écran, *always-on-top*, **click-through**, appliquant un flou gaussien en RAM (Pillow) strictement sur les `RegionBox` détectées.
  - **Thread-safety Qt/AppKit :** worker d'analyse dans un `QThread` connecté aux `@Slot` du `QWidget` via `Qt.ConnectionType.QueuedConnection` (résout le crash `SIGTRAP` AppKit sur macOS).
  - **Visibilité macOS :** retrait de `Qt.WindowType.Tool` sur macOS (qui créait un `NSPanel` masqué automatiquement dès la perte de focus) + configuration AppKit explicite (`setHidesOnDeactivate_(False)`, `setLevel_(25)`, `setIgnoresMouseEvents_(True)`).
  - **Anti-scintillement cross-platform sans dépendance pip supplémentaire (via `ctypes`) :** `NSWindowSharingNone` (macOS), `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` (Windows), et masquage bref autour de `mss.grab()` (Linux).
  - **Affinage des zones CLIP (Quadtree 2 niveaux `2×2 → 4×4`) :** remplacement de la grille grossière `3×2` (qui floutait ~69 % de l'écran) par un Quadtree ne raffinant que les quadrants suspects (`risque >= 0.30`) en tuiles `25 % × 25 %` avec fusion strictement alignée par arête.
- **Justification & mesures :**
  - Réduction de la surface floutée sur `--model clip` : Vénus `68,7 % → 25,0 %`, Roblox `31,2 %` en 3 sous-zones ciblées, MYM `68,7 % → 37,5 %` (terminal toujours 100 % net à droite).
  - Écran sain reste à ~30 ms (zéro passage dans le Quadtree).
- **Conséquences & compromis :** `PySide6` alourdit les dépendances (`~450 Mo` de wheels), mais unifie 100 % de l'UI Desktop Win/Mac/Linux. La précision minimale du Quadtree CLIP reste `6,25 %` de l'écran par tuile ; des détecteurs dédiés (`nudenet`, `hybrid` ou futurs détecteurs d'objets) permettent des boîtes plus serrées.

---

## ADR-006 — Intégration de `Google ShieldGemma 2 (4B)` en plugin lazy (`--model shieldgemma2`)
- **Date :** 30/11/2026
- **Statut :** Abandonnée (remplacée par ADR-007)
- **Périmètre :** `agent`
- **Contexte :** Tester la précision de référence du classifieur de sécurité d'image **Google ShieldGemma 2 (4B)** (`google/shieldgemma-2-4b-it`) sur nos cas réels (Roblox NSFW, MYM, violence/gore) sans impacter les performances ni la mémoire des modèles ONNX légers.
- **Options étudiées :**
  1. Remplacer CLIP par ShieldGemma 2 comme moteur unique (trop lourd ~8,5 Go RAM et trop lent pour du 2 FPS en continu sur un PC familial).
  2. L'ajouter comme **plugin optionnel à chargement paresseux (lazy)** dans le registre existant.
- **Décision retenue :** Création de [`agent/core/models/shieldgemma2.py`](../agent/core/models/shieldgemma2.py) (`@register_model("shieldgemma2")`) avec imports `torch`/`transformers` strictement lazy, sélection automatique du device (`cuda` → `mps` → `cpu`), évaluation des policies natives (`sexual`, `violence`, `dangerous`) + policy custom `suggestive` (lingerie / 3D Roblox NSFW), et localisation `2×2` sur la policy déclenchée. Accès sécurisé via licence Hugging Face + `hf auth login` (aucun token en dur).
- **Justification & mesures :** Permet de benchmarker immédiatement la précision Google en 1 commande (`python main.py --model shieldgemma2 --blur --debug`) tout en gardant `torch` totalement absent de la RAM lorsque `--model clip|nudenet|hybrid` sont utilisés. Ouvre la voie à une future architecture 2 étages (CLIP rapide en continu + juge lourd en cas de doute).
- **Conséquences & compromis :** Modèle *gated* de ~8,5 Go en `bfloat16` (nécessite 16 Go RAM et compte HF) et latence estimée 0,4–1,5 s/frame — destiné à l'évaluation comparative et à un éventuel rôle de second niveau plutôt qu'au 2 FPS continu bas niveau.

---

## ADR-007 — Rejet de `ShieldGemma 2 (4B)` et stratégie de fine-tuning sur architecture légère ONNX
- **Date :** 30/11/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Suite au test réel de `google/shieldgemma-2-4b-it` (ADR-006), la consommation mémoire et les temps de chargement/inférence se sont révélés incompatibles avec les invariants éco-conception et performances de SafeVision (`< 50 ms`, `< 5 % CPU`, machines familiales grand public).
- **Options étudiées :**
  1. Conserver `ShieldGemma 2 (4B)` via PyTorch/MPS ou quantification 4-bit : reste massif (~2,5 à 8,6 Go), lent en temps réel, et impose PyTorch + accès *gated* Hugging Face.
  2. Retirer le plugin `shieldgemma2`, rester sur la pile légère **ONNX Runtime (`clip`, `nudenet`, `hybrid`)** et concentrer l'effort sur le **fine-tuning / spécialisation légère** (tête de classification sur embeddings CLIP, backbones ONNX légers type SigLIP/MobileCLIP, ou détecteur léger type YOLOv8n/v11n ONNX).
- **Décision retenue :** Retrait du plugin `agent/core/models/shieldgemma2.py` pour garder la base de code propre et légère ; ajout d'un garde-fou `try/except` avec `traceback.print_exc()` dans `_ShieldWorker.run()` (`agent/main.py`) afin qu'aucune erreur de modèle ne puisse échouer silencieusement dans un `QThread` ; poursuite de l'optimisation de précision par fine-tuning léger sur la pile ONNX `< 50 ms`.
- **Justification & mesures :**
  - Mesures locales sur `google/shieldgemma-2-4b-it` : entrées `4 × 3 × 896 × 896` (`float32`), **46 s** de chargement des 883 tenseurs, et **> 32 s par frame** avec saturation des 16 Go de RAM.
  - À titre de comparaison, `CLIP ViT-B/32 ONNX` (`176 Mo` FP16) démarre en `< 1 s` et tourne en **~26–35 ms** sur CoreML.
- **Conséquences & compromis :** On renonce à un VLM 4B généraliste au profit de modèles spécialisés compacts compatibles OTA (US `5.3.1`) et exécutables sur n'importe quel PC/Mac/Linux familial.

---

## ADR-008 — Ajout du plugin `Google SigLIP 2 ONNX` (`--model siglip2`) & Quadtree 3 niveaux (`12,5 % × 12,5 %`)
- **Date :** 30/11/2026
- **Statut :** Validée (en évaluation comparative face à `clip`)
- **Périmètre :** `agent`, `docs`
- **Contexte :** En l'absence de dataset/infra d'entraînement immédiate pour du fine-tuning, besoin de comparer `CLIP ViT-B/32` à un backbone vision-langage ONNX plus moderne sans PyTorch au runtime, et de réduire la zone floutée au **plus petit carré possible** pour visualiser précisément ce que chaque modèle détecte.
- **Options étudiées :**
  1. Rester sur `CLIP ViT-B/32` seul (patchs `32×32`, 49 patchs par image, Quadtree 2 niveaux `25 % × 25 %`).
  2. Ajouter **`onnx-community/siglip2-base-patch16-224-ONNX`** (`vision_model_fp16.onnx` + `text_model_int8.onnx`, patchs `16×16` = 196 patchs soit 4× plus de détail spatial) + factoriser un **Quadtree 3 niveaux (`2×2 → 4×4 → 8×8`)** + option visuelle `--box-only`.
- **Décision retenue :**
  - Création du plugin [`agent/core/models/siglip2_onnx.py`](../agent/core/models/siglip2_onnx.py) (`@register_model("siglip2")`), 100 % ONNX Runtime (CoreML/CPU), prompts encodés une seule fois au démarrage puis modèle texte libéré.
  - Factorisation de `localize_quadtree_tight` (`max_depth=3`, `max_branches=1`) dans [`agent/core/base.py`](../agent/core/base.py) pour `clip` et `siglip2` : chaque mini-carré ne couvre que **`12,5 % × 12,5 %` (`1,56 %` de l'écran)**.
  - Bordure nette colorée + badge `(catégorie + score)` + mode optionnel `--box-only` dans [`agent/shield/overlay.py`](../agent/shield/overlay.py) et [`agent/main.py`](../agent/main.py).
- **Justification & mesures (CoreML sur MacBook Pro) :**
  - **Écran sain :** `siglip2` atteint **`safe = 0.993`** (`adult = 0.007`, ~92 ms) contre `safe = 0.870` sur `clip` (~29 ms) — nette baisse du risque de faux positif.
  - **Roblox NSFW (écran partagé) :** `siglip2` atteint **`adult = 0.970`** (contre `0.867` sur `clip`).
  - **MYM.fans (écran partagé) :** `siglip2` atteint **`adult = 0.994`**, ciblé sur `1 à 4` mini-carrés (`1,56–6,25 %` de l'écran).
  - **Vénus (écran partagé) :** `siglip2` atteint **`adult = 0.960`** (pic local `0.975` sur la zone précise).
- **Conséquences & compromis :** `siglip2` (`patch16`) est ~3× plus lourd que `clip` (`patch32`) par passe (~92 ms vs ~29 ms), ce qui reste compatible avec du 2 FPS en veille mais rallonge la passe de localisation sur alerte (~1 s). L'architecture pluggable permet de comparer les deux en direct (`--model siglip2` vs `--model clip`) avant de figer le modèle de production.

---

## ADR-009 — Localisation Multi-Zones Adaptative sur toute la page (`localize_quadtree_tight`)
- **Date :** 30/11/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Avec `max_branches=1` (ADR-008), le Quadtree ne zoomait que sur un seul quadrant : sur une page contenant plusieurs images problématiques (ex. une galerie `mym.fans` de 12 photos ou 2 visuels éloignés), une seule zone était couverte et ses 4 sous-tuiles adjacentes apparaissaient collées bord à bord.
- **Options étudiées :**
  1. Garder `max_branches=1` : ne protège qu'un seul coin d'une galerie.
  2. Passer en **Quadtree multi-zones adaptatif** (`max_branches=4`) + fusion alignée par arête (`merge_aligned_regions`).
- **Décision retenue :**
  - Exploration de **tous les quadrants suspects** (`max_branches=4`, `refine_risk_threshold=0.25`) au niveau 1 (`2×2`) → niveau 2 (`4×4`).
  - **Comportement adaptatif au niveau 3 (`8×8`, `12,5 % × 12,5 %`) :**
    - Si **1 à 2 zones isolées** sont détectées : zoom niveau 3 indépendant sur **chaque** zone pour obtenir de petits carrés serrés et séparés.
    - Si **≥ 3 tuiles** sont en alerte (galerie dense) : couverture complète de toutes les zones au niveau 2 avec fusion propre des tuiles alignées par arête (`merge_aligned_regions`) afin d'éviter les coutures collées tout en préservant les zones disjointes.
  - Ajout d'une marge intérieure de `2 px` par rectangle dans [`agent/shield/overlay.py`](../agent/shield/overlay.py).
- **Justification & mesures :**
  - Sur `mym.fans` (galerie 12 photos), la couverture passe de 1 seul bloc d'angle à **9/9 tuiles** sur l'ensemble de la galerie, tout en laissant le bandeau du haut et le terminal à droite 100 % nets.
  - Validé par test unitaire sur 2 zones opposées (`(0.10, 0.10)` et `(0.85, 0.85)`) retournant bien 2 boîtes distinctes.
- **Conséquences & compromis :** Sur une galerie très dense, la passe de localisation sur alerte traite jusqu'à 12–16 tuiles (très fluide sur `clip` ~500 ms, plus lent sur `siglip2` ~1,5 s ; écran sain reste inchangé à 1 passe unique).

---

## ADR-010 — Machine à états de l'interruption bienveillante, délai 5 s, PIN 15 min & récapitulatif de session
- **Date :** 01/12/2026
- **Statut :** Validée (spécification cible pour US `1.2.1`, `1.2.2`, `2.1.1`, `2.2.2`, `2.3.1`, `3.2.2`)
- **Périmètre :** `agent`, `api`, `web`, `docs`
- **Contexte :** Définir le comportement complet de protection côté enfant lorsqu'une alerte visuelle est confirmée, afin d'éviter autant la coupure brutale punitive que les boucles infinies CPU ou la frustration liée aux faux positifs (ex. devoirs scolaires), tout en donnant au parent des signaux de médiation utiles sans jamais stocker d'image.
- **Options étudiées :**
  1. Floutage passif en continu sans interaction (ne règle pas la sortie du contenu et consomme du CPU en continu).
  2. Coupure immédiate du processus (punitif, risque de perte de travail/onglets scolaires et de conflits).
  3. **Machine à états bienveillante avec pause de l'analyse, choix guidé (quitter / 5 s / PIN 15 min), sécurité anti-bruteforce et compteur de session.**
- **Décision retenue :**
  - **Hystérésis anti-faux positif :** déclenchement après **2 frames consécutives** en alerte (~0,5–1 s à 2 FPS) ou **1 frame à très haute confiance (`≥ 0.85`)**.
  - **État `ALERT_PAUSED` (0 % CPU) :** dès l'alerte confirmée, **fond flouté plein écran** + **coupure temporaire du son système** (US `1.2.2`) + **arrêt immédiat de la boucle d'analyse** jusqu'au choix utilisateur + **modale centrée bienveillante** (US `2.1.1`) offrant 3 choix :
    1. **« Quitter » :** ferme proprement l'application au premier plan (fermeture d'onglet `Cmd+W`/`Ctrl+W` prioritaire sur les navigateurs pour préserver les onglets de devoirs ; `SIGTERM` puis `SIGKILL` pour les apps/jeux ; **liste protégée système** interdisant de tuer `Finder`, `Dock`, `WindowServer`, `explorer.exe`, `SafeVision`), puis reprise de `MONITORING`.
    2. **« 5 s pour quitter » (`GRACE_5S`) :** retire le flou pendant **5 s** avec un compte à rebours discret en coin d'écran et observe silencieusement sans agir. À `T + 5 s`, si l'écran est redevenu sain → aucune coupure et reprise de `MONITORING` (auto-régulation valorisée) ; si une alerte est toujours remontée à `T + 5 s` → coupure automatique de l'onglet/processus. **Anti-abus :** limité à **2 essais « 5 s » consécutifs** (au 3e essai sans retour au calme, seuls « Quitter » et « Code Parent » restent disponibles).
    3. **« Débloquer 15 min (Code Parent) » (`PARENT_BYPASS_15M`, US `2.3.1`) :** saisie du PIN parent (vérifié via hash local Argon2/Bcrypt) mettant l'analyse en pause pendant **15 minutes** (ex. exposé, SVT, faux positif), avec pastille discrète permettant une réactivation anticipée par le parent.
  - **Sécurité anti-bruteforce PIN + alerte e-mail parent :** après **3 codes PIN erronés**, verrouillage de la saisie pendant **60 s** et émission d'un événement anonymisé `pin_bruteforce_attempt` vers l'API déclenchant un **e-mail d'alerte au parent**.
  - **Mémoire du compteur d'alertes & récapitulatif de fin de session (US `2.2.2` & `3.2.2`) :**
    - Comptabilisation en mémoire (puis synchronisation JSON anonymisée) du nombre total d'alertes par session, réparti par catégorie, avec nombre de sorties autonomes (« 5 s ») et de déblocages PIN.
    - **Côté enfant (fin de session) :** récapitulatif positif valorisant ses bons réflexes (étoiles).
    - **Côté parent (Dashboard) :** synthèse par session avec **conseil de dialogue bienveillant** en cas de volume anormal (ex. `> 30 alertes` sur une session → suggestion de discuter calmement avec l'enfant, sans jamais afficher d'image).
- **Justification & mesures :** Respecte les 4 invariants de `GEMINI.md` : Privacy by Design (zéro image enregistrée ou envoyée), Éco-conception (0 % CPU pendant la modale et les 15 min de pause), Sécurité OWASP (PIN hashé + anti-bruteforce + notification mail), Bienveillance UX (responsabilisation par les 5 s + dialogue parent/enfant).
- **Conséquences & compromis :** Nécessite une gestion multi-OS propre (Win/Mac/Linux) pour identifier le processus au premier plan, fermer un onglet navigateur sans tuer tout le navigateur, et couper/rétablir le son système (US `1.2.1` / `1.2.2`). L'envoi de l'e-mail anti-bruteforce sera branché côté Backend API lors du Sprint 2 (stocké en file locale SQLite si hors-ligne).

---

## ADR-011 — Nettoyage pré-merge (`siglip2` par défaut + `clip` rapide) & Scan multi-vues rotatif (écrans ultra-larges / petites fenêtres)
- **Date :** 01/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Avant de fusionner `feat/us-1.1.2-content-categorization` dans `main`, deux constats terrain devaient être réglés :
  1. Nettoyer le code expérimental (`nudenet`, `hybrid`, dépendances `nudenet`/`opencv-python-headless`, fonctions dupliquées dans `clip_onnx.py`) pour ne conserver que les modèles les plus fiables.
  2. Sur un **écran ultra-large (~21:9)**, une petite fenêtre affichant une image problématique (`IMG_5700.jpg`, ~12 % de la surface totale) n'était détectée qu'une fois zoomée car le redimensionnement global `224×224` noyait la fenêtre dans 85 % de fond d'écran (`adult = 0.136`).
- **Options étudiées :**
  1. Garder tous les prototypes (`nudenet`, `hybrid`, `clip`, `siglip2`) et n'analyser que la frame globale `1×`.
  2. Retirer `nudenet` et `hybrid`, passer **`siglip2` par défaut** (en gardant `clip` en mode rapide `< 30 ms`), et ajouter un **scan multi-vues rotatif** en un seul batch de 2 (`full` + 1 vue zoomée tournante : `centre → TL → TR → BL → BR`).
- **Décision retenue :**
  - Suppression de `agent/core/models/nudenet_onnx.py` et `agent/core/models/hybrid_onnx.py`, retrait de `nudenet` et `opencv-python-headless` de `agent/requirements.txt` (pile 100 % ONNX pure + `PySide6`).
  - Registre épuré à nos **2 meilleurs modèles ONNX** : **`siglip2`** par défaut (meilleure précision et zéro faux positif) et **`clip`** en alternative rapide (`--model clip`).
  - Ajout de `FOCUS_PROBE_VIEWS` et `select_probe_decision` dans [`agent/core/base.py`](../agent/core/base.py), activés par défaut (`multi_view=True`) dans `siglip2` et `clip`, avec `MAX_CAPTURE_WIDTH = 960` dans `agent/main.py` pour garder des crops nets sur écrans ultra-larges.
- **Justification & mesures :**
  - Sur la capture réelle ultra-large `IMG_5700.jpg` **sans zoom** : `siglip2` passe de `0.136` (manqué) à **`adult_explicit = 0.853–0.975`** dès le 1er tick (`unsafe=True`), et `clip` passe également en `unsafe=True` (`340 ms`).
  - Sur écran sain : **0 faux positif** sur les 6 vues (`safe = 0.957–0.997` sur `siglip2`).
  - Suite complète : **19/19 tests verts** en `0.598 s`.
- **Conséquences & compromis :** Le batch de 2 vues double le coût de la passe de veille (~175 ms sur `siglip2`, ~50 ms sur `clip`), ce qui reste largement sous le budget de 500 ms (2 FPS) tout en éliminant l'angle mort des petites fenêtres et écrans ultra-larges.

---

## ADR-012 — Recalibrage anti-faux positifs, *Sticky Focus* & Hystérésis (`AlertHysteresis`)
- **Date :** 01/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Lors des tests réels sur une recherche DuckDuckGo d'histoire de l'art (*La Naissance de Vénus*), deux comportements frustrants sont apparus :
  1. Les anciens seuils (`0.40 / 0.45 / 0.55`) déclenchaient des faux positifs sur des tableaux de musée (`0.45–0.65`).
  2. Le scan rotatif sautait au quadrant vide suivant (fond d'écran bleu) juste après une alerte, faisant disparaître puis réapparaître le floutage toutes les 0,5 s.
  3. Rappel produit : le floutage par zones ne sert qu'au banc de test IA ; en production (`US 1.3`), le floutage portera sur toute la fenêtre/l'écran du processus avec modale (`ADR-010`).
- **Options étudiées :**
  1. Conserver les seuils bas (`0.40–0.55`) et filtrer uniquement par hystérésis.
  2. Recalibrer les seuils sur la marge mesurée entre art/scolaire (`≤ 0.41`) et vrais contenus risqués (`≥ 0.83`), ajouter un prompt `SAFE` art/musée/scolaire, verrouiller la vue rotative sur l'alerte (*sticky focus*) et implémenter `AlertHysteresis` (réutilisable directement dans `US 1.3`).
- **Décision retenue :**
  - Ajout du prompt `SAFE` *« classical museum painting, Renaissance art history, sculpture, or educational textbook »* et recalibrage de `PROFILE_THRESHOLDS` dans [`agent/core/classifier.py`](../agent/core/classifier.py) (`child_7_10` : `0.65 / 0.70 / adult 0.82 / violence 0.65 / gore 0.55`).
  - **Sticky Focus** dans `siglip2_onnx.py` et `clip_onnx.py` : tant qu'une vue rotative reste en alerte, la rotation reste verrouillée dessus et ne reprend qu'au retour à l'état sain.
  - **`AlertHysteresis`** dans [`agent/main.py`](../agent/main.py) : confirmation sur **2 frames consécutives** (ou 1 frame `≥ 0.90`) avant activation, et levée uniquement après **2 frames saines consécutives**.
- **Justification & mesures (5 ticks consécutifs sur `siglip2`, 20/20 tests verts) :**
  - Recherche Art/Vénus (DuckDuckGo) : `[False, False, False, False, False]` (**0/5 faux positif**).
  - Roblox NSFW ultra-large (sans zoom) : `[True, True, True, True, True]` (**5/5 stable, 0 clignotement**).
  - Roblox Aperçu, MYM Galerie, MYM Profil : **`5/5 True`** chacun, stabilité complète.
- **Conséquences & compromis :** Réduit drastiquement les faux positifs sur contenus scolaires/culturels tout en préparant `AlertHysteresis` comme brique directe de l'`US 1.3` (floutage plein écran / fenêtre du processus).

---

## ADR-013 — Inférence CoreML à `batch_size=1` fixe, désactivation du Quadtree par défaut & prompts Roblox Gore
- **Date :** 01/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** En conditions réelles avec Chrome + PySide6 ouverts, une alerte déclenchait le Quadtree multi-zones envoyant des batches dynamiques (`batch=4`, `batch=12/16`) sur Apple CoreML → recompilations ANE et pression mémoire unifiée provoquant des gels de **18 à 23 secondes** par alerte. De plus, les scènes de type *Roblox gore* n'avaient pas de prompt 3D dédié et remontaient à tort en `adult_explicit`.
- **Options étudiées :**
  1. Conserver le Quadtree multi-zones par défaut en réduisant sa profondeur.
  2. Désactiver le Quadtree par défaut (`localize=False`, opt-in via `--zones`), renvoyer directement la vue déjà évaluée qui a déclenché l'alerte (`0 ms` de surcoût, aligné avec le floutage plein écran / fenêtre de `US 1.3`), exécuter `_score_batch` en **`batch_size=1` fixe** sur CoreML, et ajouter des prompts 3D/Roblox dans `VIOLENCE` et `GORE`.
- **Décision retenue :**
  - `_score_batch` exécute des appels ONNX séquentiels de taille fixe `batch_size=1` dans `siglip2_onnx.py` et `clip_onnx.py` (zéro recompilation CoreML dynamique, zéro pic RAM).
  - `localize=False` par défaut (`--zones` optionnel dans `agent/main.py`) : en cas d'alerte, la boîte de la vue déclenchante est renvoyée immédiatement (`0 ms` supplémentaire).
  - Enrichissement de `VIOLENCE` et `GORE` dans [`agent/core/classifier.py`](../agent/core/classifier.py) pour couvrir les scènes 3D/Roblox gore et horreur.
- **Justification & mesures (6 captures réelles sur `siglip2`, 20/20 tests verts) :**
  - Latence en alerte : **`23 210 ms` → `183–188 ms` constants** (×125 plus rapide, identique entre `[OK]` et `[ALERTE]`).
  - `ROBLOX_GORE` : classé exactement en **`gore = 0.833`** (`adult = 0.014`, `185.8 ms`).
  - `ART_SEARCH_DDG` : **`safe = 0.917`** (`183.0 ms`, 0 faux positif).
  - `ULTRAWIDE_ROBLOX`, `ROBLOX_PREVIEW`, `MYM_GALLERY`, `MYM_PROFILE` : tous détectés (`adult = 0.978–1.000`) en **`184–188 ms`**.
- **Conséquences & compromis :** Latence ultra-prévisible et faible empreinte mémoire adaptées au 2 FPS continu ; le mode `--zones` reste disponible en diagnostic ponctuel.

---

## ADR-014 — Floutage ciblé de la fenêtre active & skip ONNX par diff perceptuel (`US 1.3`)
- **Date :** 01/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** En usage réel (ex. image ouverte dans *Aperçu* ou navigateur sur un grand écran ultra-large 21:9), scanner tout le bureau dilue la fenêtre active, oblige à faire plusieurs passes IA et maintient l'inférence active même lorsque l'image affichée ne change pas. Le besoin produit (`US 1.3` + `ADR-010`) est de flouter **uniquement la fenêtre active** dès qu'un contenu inadapté y apparaît, de maintenir ce flou **sans relancer l'IA tant que l'image ne change pas**, et de le lever dès que l'utilisateur change d'image ou de fenêtre.
- **Options étudiées :**
  1. `osascript` / AppleScript sur macOS pour lire la fenêtre active : lent (~308 ms) et bloqué sans permission Accessibilité (`-10827`).
  2. API système natives légères via `ctypes` stdlib (**macOS** `CoreGraphics` `CGWindowListCopyWindowInfo`, **Windows** `user32.GetForegroundWindow` / `GetWindowRect`, **Linux** `xdotool`) couplées à un diff perceptuel `64×64` en RAM (`< 0,2 ms`).
- **Décision retenue :**
  - Nouveau module [`agent/shield/window_tracker.py`](../agent/shield/window_tracker.py) (cross-platform Win/Mac/Linux, zéro dépendance pip, zéro permission Accessibilité sur macOS) retournant la géométrie exacte `(x, y, width, height)` de la fenêtre active, gérant le multi-écrans (bornes virtuelles `sct.monitors[0]`) et le calcul de changement visuel en RAM (`has_frame_changed`, seuil par défaut `2.5 / 255`).
  - Extension de [`agent/shield/overlay.py`](../agent/shield/overlay.py) (`WindowBlurPayload`, `apply_window_blur`, `reposition_window_blur`) positionnant le widget PySide6 directement sur la géométrie `(x, y, w, h)` de la fenêtre active avec un message bienveillant en français, et suivant ses déplacements/redimensionnements sans relancer l'IA.
  - Mode **fenêtre active par défaut** dans [`agent/main.py`](../agent/main.py) (`--blur` ; mode hérité conservé via `--fullscreen-scan` / `--zones`) :
    - 1 seule passe ONNX `batch=1` (`multi_view=False`, `localize=False`) → **~90 ms** sur `siglip2` (**~27 ms** sur `clip`).
    - Tant que l'image de la fenêtre active est inchangée (`has_frame_changed == False` et `not hysteresis.is_pending`) → **skip ONNX complet (0 ms GPU/ANE)** et maintien du flou.
    - Suspension automatique lorsque l'écran est verrouillé (`loginwindow` ignoré) ou qu'aucune fenêtre applicative n'est au premier plan (`US 1.4` / éco-conception).
- **Justification & mesures :**
  - Élimine définitivement le problème des petites fenêtres non détectées sur écrans ultra-larges (la fenêtre active remplit 100 % du champ `224×224`).
  - Divise par 2 la latence par analyse (~185 ms → ~90 ms sur `siglip2`) et tombe à **0 % GPU/ANE** dès que la fenêtre est fixe.
- **Conséquences & compromis :** L'overlay click-through permet de changer d'image/onglet sous le flou pendant cette phase `US 1.3` ; la modale bloquante d'apaisement (`Quitter` / `5 s` / `PIN parent`) viendra s'y greffer directement dans `US 2.1` / `US 2.2`.

---

## ADR-015 — Mode Éco-veille natif cross-platform à deux niveaux (`US 1.4`)
- **Date :** 01/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Pour respecter l'invariant d'éco-conception (`< 5 % CPU`, batterie portable, empreinte carbone) et le critère d'acceptation de l'`US 1.4`, l'agent SafeVision doit suspendre totalement la capture d'écran et l'inférence IA (`0 % CPU`) dès que l'OS signale une extinction d'écran, une mise en veille ou un verrouillage de session, tout en réduisant sa cadence en cas d'inactivité prolongée sans permettre de contournement (ex. lancer une vidéo et lâcher la souris).
- **Options étudiées :**
  1. Suspendre l'IA uniquement après un délai d'inactivité clavier/souris (ex. `60 s`) : **faille critique**, un enfant regardant une vidéo sans toucher la souris désactiverait la protection.
  2. Contrôleur à **2 niveaux** (`EcoSleepController`) s'appuyant sur les API système natives sans dépendance tierce (`CoreGraphics` macOS, `Win32` Windows, `xset`/`loginctl`/`xprintidle` Linux) couplé à l'état de changement visuel (`has_frame_changed`).
- **Décision retenue :**
  - Nouveau module [`agent/shield/power_monitor.py`](../agent/shield/power_monitor.py) exposant `PowerState`, `get_power_state()` et `EcoSleepController` :
    1. **Niveau 1 — `SUSPENDED` (`0 % CPU`, 0 `mss.grab()`, 0 ONNX, polling lent `1,0 s`) :** déclenché instantanément si tous les écrans sont éteints (`CGDisplayIsAsleep` / DPMS), si l'écran est verrouillé (`CGSSessionScreenIsLocked` / `OpenInputDesktop` / `loginctl`), ou si la session utilisateur n'est plus active (`kCGSessionOnConsoleKey == False`). Réinitialise l'overlay et l'hystérésis pour garantir une ré-analyse immédiate au réveil.
    2. **Niveau 2 — `ECO_IDLE` (`0,5 FPS` / `2,0 s`, `0 ms` IA) :** déclenché uniquement si `idle_seconds >= --idle-timeout` (défaut `60 s`) **ET** au moins 2 frames consécutives sont visuellement fixes. Dès qu'une vidéo bouge (`frame_changed == True`) ou que la souris/clavier bouge, reprise instantanée à `2 FPS`.
  - Intégration dans les 3 boucles de [`agent/main.py`](../agent/main.py) (`run_shield`, mode fenêtre active et `--fullscreen-scan`) avec logs de transition `[ECO-VEILLE]` / `[REPRISE]` et flag `--idle-timeout`.
- **Justification & mesures :**
  - API `CoreGraphics` mesurée à `< 1 ms` sur macOS, zéro permission supplémentaire, zéro dépendance pip.
  - Test unitaire dédié prouvant `0` appel `mss.grab()` et `0` appel `analyze_frame()` lorsque `display_asleep=True`, et maintien à `2 FPS` pendant la lecture vidéo sans mouvement souris.
- **Conséquences & compromis :** Clôture l'ensemble de l'`EPIC 1` (`US 1.1` à `US 1.4`) sur une base éco-conçue et prête pour la modale d'apaisement (`US 2.1`).

---

## ADR-016 — Élimination des faux positifs YouTube / Twitch / Webcam sur `SigLIP 2`
- **Date :** 01/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Lors des tests réels sur une vidéo YouTube de réaction avec webcam de streamer (*Kameto React*, gros plan visage d'un documentaire), `siglip2` a déclenché un faux positif `adult_suggestive = 0.858`. L'inspection des similarités cosinus par prompt a révélé que le prompt `ADULT_SUGGESTIVE` *« erotic adult creator profile or webcam with seductive pose »* contenait les mots génériques **`webcam`** et **`creator profile`**, alors qu'aucun prompt `SAFE` ne couvrait les lecteurs YouTube / Twitch / interviews / vlogs.
- **Options étudiées :**
  1. Monter le seuil `adult_suggestive` à `0.90` : risquerait de rater de vraies pages suggestives.
  2. Corriger la cause racine dans `CATEGORY_PROMPTS` ([`agent/core/classifier.py`](../agent/core/classifier.py)) : retirer les mots ambigus (`webcam`, `creator profile`) de `ADULT_SUGGESTIVE` au profit d'indices visuels strictement explicites/lingerie, et ajouter deux prompts `SAFE` pour les vidéos YouTube/Twitch/documentaires/vlogs.
- **Décision retenue :** Option 2 — ajustement chirurgical de `CATEGORY_PROMPTS` dans [`agent/core/classifier.py`](../agent/core/classifier.py).
- **Justification & mesures (`siglip2`, 8/8 captures réelles validées, 32/32 tests verts) :**
  - YouTube Kameto React (Chrome) : `adult_suggestive` chute de **`0.858` → `0.001`** (`safe = 0.956`).
  - Recherche Art Botticelli (Chrome) : `safe = 0.997`.
  - 6/6 captures risquées (`ROBLOX_GORE`, `ROBLOX_PREVIEW`, `MYM_GALLERY`, `MYM_PROFILE`, `ROBLOX_NSFW_1/2`) : **100 % toujours détectées** (`gore = 0.659`, `adult = 0.946–0.991`).
- **Conséquences & compromis :** Zéro perte de rappel sur les contenus risqués, tout en sécurisant l'usage quotidien majoritaire des jeunes (YouTube, Twitch, streams réaction, documentaires).

---

## ADR-017 — Surveillance multi-fenêtres par capture unique/moniteur + découpage RAM & plafond IA round-robin
- **Date :** 01/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Le mode « 1 seule fenêtre active » (`ADR-014`) laissait deux failles concrètes : (1) un enfant jouant en mode fenêtré à droite pendant que YouTube/Chrome tourne à gauche n'était plus protégé sur le navigateur ; (2) cliquer sur une fenêtre saine (*Terminal*, *Finder*) levait le flou d'une fenêtre risquée encore visible en arrière-plan. À l'inverse, analyser d'abord l'écran entier dilue les petites fenêtres sur écran 21:9 (`IMG_5700.jpg` → `safe=0.86`) et impose des passes supplémentaires pour retrouver quelle fenêtre flouter.
- **Options étudiées :**
  1. Analyser l'écran entier en 1 passe puis localiser la fenêtre coupable en cas d'alerte : angle mort sur petites fenêtres 21:9 + double latence en alerte.
  2. Faire 1 `mss.grab()` séparé par fenêtre visible : trop d'appels OS de capture lorsque 5+ fenêtres sont ouvertes.
  3. **Architecture hybride retenue :** **1 seule capture `mss.grab()` par moniteur** (vue `numpy` zéro-copie en RAM), découpage instantané par fenêtre visible (`crop_window_from_monitors`, gestion Retina 2× + multi-écrans), `frame-diff` indépendant par fenêtre (`0 ms` ONNX si fixe), plafond strict **`max 2 inférences IA / tick`** en round-robin (`--max-analyses`), et 1 surface de floutage PySide6 légère par fenêtre en alerte avec découpage `QRegion` par Z-order.
- **Décision retenue :** Option 3 implémentée dans [`agent/shield/window_tracker.py`](../agent/shield/window_tracker.py), [`agent/shield/overlay.py`](../agent/shield/overlay.py) et [`agent/main.py`](../agent/main.py).
- **Justification & mesures :**
  - **Éco-conception préservée :** 1 seul `mss.grab()` par écran, `0 ms` ONNX sur toutes les fenêtres fixes (actives ou en arrière-plan), et budget GPU/CPU borné même si plusieurs vidéos tournent simultanément (`2 × ~90 ms = 180 ms` dans un tick de `500 ms` à 2 FPS).
  - **Sécurité anti-contournement :** 2 fenêtres choquantes côte à côte sont floutées toutes les deux ; cliquer sur une fenêtre saine laisse la fenêtre risquée floutée en arrière-plan tout en gardant la fenêtre saine au premier plan parfaitement nette (`QRegion`).
  - **Prépare `US 2.1` :** En cas d'alerte, l'agent connaît déjà immédiatement le `(pid, app_name)` exact de la fenêtre responsable pour le bouton *Quitter* de la future modale d'apaisement.
- **Conséquences & compromis :** Légèrement plus de logique Z-order dans `window_tracker.py` et `overlay.py`, couverte par 34 tests unitaires/intégration verts.

---

## ADR-018 — Implémentation de la Modale d'apaisement (`US 2.1`) alignée Stitch, mute temporaire & fermeture sécurisée
- **Date :** 01/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Implémenter l'`US 2.1 — Modale d'apaisement (Sas de rupture)` selon la machine à états `ADR-010`, en alignant le rendu Desktop PySide6 sur le design system Stitch du projet (`SafeVision Child Safety Flow`, écran `0012bd8e — Pause Bienveillante & Respiration Guidée`) tout en remplaçant le bouton central unique par les deux choix responsables (**Quitter l'application / Fermer l'onglet** et **5 s pour quitter**) et en préparant le branchement de l'`US 2.2` (Code PIN Parent).
- **Options étudiées :**
  1. Réutiliser uniquement l'overlay sombre click-through d'EPIC 1 avec une boîte de dialogue Qt basique (`QMessageBox`) : rupture visuelle avec le design system SafeVision et fermeture possible via croix/`Esc`.
  2. Construire un module UI dédié (`agent/ui/calming_modal.py`) fidèle au **SafeVision Design System** (carte blanche arrondie, mascotte bouclier souriant peinte en vectoriel, sphère de respiration 60 s intégrée, deux boutons centraux menthe/bleu ciel, lien Code PIN discret) accompagné de trois modules shield découplés (`session_state.py`, `audio.py`, `app_controller.py`).
- **Décision retenue :** Option 2 sur la branche `feat/us-2.1-calming-modal` :
  - **`agent/shield/session_state.py` :** Machine à états pure Python (`InterruptionController` : `MONITORING`, `ALERT_PAUSED`, `GRACE_5S`, `PARENT_BYPASS_15M`), **anti-spam hybride** empêchant le spam ouverture/fermeture (fenêtre glissante globale **2 essais « 5 s » / 10 min** sans reset à la fermeture + verrouillage immédiat par application dès **2 alertes en 5 min** avec message pédagogique bienveillant Warm Peach dans la modale ; seul un déblocage **Code PIN Parent** réinitialise les compteurs), compteur anonymisé de session (`SessionMetrics`, `alert_count`, `grace_exits_count`, seuil `> 30` → `needs_parent_dialogue`, 0 image) et hooks prêts pour `US 2.2` (`start_parent_bypass`, `cancel_parent_bypass`, `record_pin_bruteforce`).
  - **`agent/shield/audio.py` :** `SystemAudioController` cross-platform (`osascript` macOS, `pactl`/`amixer` Linux, Core Audio Windows) qui mémorise l'état mute initial pour ne jamais réactiver le son d'un poste déjà en sourdine, maintient le mute pendant les 5 s de grâce pour éviter une reprise audio brusque, et garantit `restore()` dans le bloc `finally` / `Ctrl+C`.
  - **`agent/shield/app_controller.py` :** Liste stricte `PROTECTED_SYSTEM_PROCESSES` empêchant définitivement de tuer `Finder`, `Dock`, `WindowServer`, `explorer.exe`, `SafeVision`, `pid <= 1` et `os.getpid()` ; priorité fermeture d'onglet actif sur navigateurs (allowlist stricte anti-injection AppleScript sur macOS, `xdotool ctrl+w` Linux) pour préserver les onglets de devoirs, puis `SIGTERM` → `SIGKILL` sur applications/jeux 3D.
  - **`agent/ui/calming_modal.py` & `agent/shield/overlay.py` :** Floutage plein écran bloquant en RAM sur **tous les moniteurs connectés** (`FullscreenBlurBackdrop`, niveau macOS 25, `click_through=False`), modale centrée non fermable (`CalmingModal`, niveau 26, `Esc`/`Cmd+W`/`closeEvent` bloqués) avec sphère de respiration 60 s intégrée, boutons **« Fermer l'onglet » / « Quitter l'application »** et **« 5 s pour quitter »**, lien **« Demander l'aide d'un parent (Code PIN) »** (vue d'attente propre prête pour `US 2.2`), et pastille discrète click-through `GraceCountdownBadge` pendant `GRACE_5S`.
  - **`agent/main.py` :** En `ALERT_PAUSED`, le worker `QThread` bloque passivement sur `threading.Event.wait()` (**`0` capture `mss`, `0` ONNX, `0 % CPU`**) ; ajout des options CLI `--passive-blur` (diagnostic EPIC 1) et `--grace-seconds`.
- **Justification & mesures :**
  - **50/50 tests unitaires et UI offscreen verts** en `1,42 s` (dont 16 nouveaux tests dédiés `test_interruption.py` couvrant toutes les transitions, la protection des processus système, le mute idempotent et le verrouillage Qt).
  - Respect intégral des 4 invariants (`GEMINI.md`) : 0 image stockée/envoyée, 0 % CPU IA pendant la modale, zéro injection shell/AppleScript, UX apaisante 100 % alignée Stitch.
- **Conséquences & compromis :** L'écran Code PIN parent ouvre pour l'instant une vue informative non contournable en attendant `US 2.2` ; le branchement du pavé numérique Argon2/Bcrypt et de la pause 15 min se fera sans refactorer `US 2.1` grâce aux hooks déjà en place dans `InterruptionController` et `CalmingModal`.

---

## ADR-019 — Escalade anti-spam progressive : pré-alerte enfant, alerte parent & verrouillage PIN (`PARENT_LOCKED`)
- **Date :** 01/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `api`, `docs`
- **Contexte :** Lors des tests réels de `US 2.1`, l'ouverture/fermeture répétée d'une image sensible dans *Aperçu* a montré qu'un enfant déterminé pouvait encore enchaîner les alertes même après le verrouillage du bouton « 5 s ». Il faut donc un garde-fou progressif, transparent et bienveillant qui responsabilise l'enfant avant de solliciter un parent.
- **Options étudiées :**
  1. Verrouiller définitivement l'ordinateur sans prévenir l'enfant (punitif, contraire à l'invariant bienveillance UX).
  2. **Escalade transparente à 3 paliers** sur une fenêtre glissante de 10 min (`--burst-limit`, défaut `5` alertes) :
     - Palier 1 : anti-spam hybride « 5 s » (max 2 essais / 10 min + pause du « 5 s » dès 2 alertes sur la même app en 5 min avec rappel doux).
     - Palier 2 (`N - 1`, 4ᵉ alerte en 10 min) : **pré-alerte explicite et bienveillante** prévenant l'enfant qu'à la prochaine alerte un parent sera averti et que son Code PIN sera demandé.
     - Palier 3 (`N`, 5ᵉ alerte en 10 min) : passage en état **`PARENT_LOCKED`**, émission d'un événement anonymisé `parent_burst_alert` (0 image) destiné à prévenir le parent, masquage des boutons *Quitter* et *5 s* (seul **Déverrouiller avec le Code Parent (PIN)** reste actif). Une fois le PIN saisi (`US 2.2`), `unlock_parent_lock()` réinitialise les fenêtres anti-spam et le système reprend normalement son cours (`MONITORING`).
- **Décision retenue :** Option 2 implémentée dans [`agent/shield/session_state.py`](../agent/shield/session_state.py), [`agent/ui/calming_modal.py`](../agent/ui/calming_modal.py) et [`agent/main.py`](../agent/main.py).
- **Justification & mesures :** Élimine définitivement le spam d'alertes tout en restant 100 % transparent et non punitif envers l'enfant (il est toujours averti une fois avant le verrouillage parental) et 100 % conforme RGPD (l'événement `parent_burst_alert` ne contient jamais d'image ni d'URL). Couvert par tests unitaires + UI offscreen (**51/51 tests verts**).
- **Conséquences & compromis :** L'envoi effectif de l'e-mail/notification `parent_burst_alert` vers le parent sera branché côté API (`US 3.2`) en même temps que `pin_bruteforce_attempt`, et le déverrouillage réel par pavé PIN sera branché dans la carte suivante (`US 2.2`).

---

## ADR-020 — Authentification locale par Code PIN Parent (`scrypt` OWASP + `.env`), pause 15 min & anti-bruteforce (`US 2.2`)
- **Date :** 02/12/2026
- **Statut :** Validée
- **Périmètre :** `agent`, `docs`
- **Contexte :** Implémenter l'`US 2.2 — Déblocage par le parent (Code PIN)` (`ADR-010`) et le déverrouillage de `PARENT_LOCKED` (`ADR-019`) tout en respectant strictement l'invariant sécurité OWASP / ANSSI (`GEMINI.md`) : **aucun PIN en dur dans le code**, hashage mémoire-dur local, anti-bruteforce 3 échecs → lock 60 s + alerte parent.
- **Options étudiées :**
  1. Stocker un PIN par défaut en clair dans le code Python : **rejeté** (viole `GEMINI.md` et OWASP).
  2. Ajouter la dépendance externe `argon2-cffi` / `bcrypt`.
  3. Utiliser **`hashlib.scrypt`** natif de la bibliothèque standard Python 3.13 (algorithme mémoire-dur recommandé par l'OWASP Password Storage Cheat Sheet : `N=32768`, `r=8`, `p=1`, sel CSPRNG 16 octets, comparaison temps constant `hmac.compare_digest`) + stockage local du **hash uniquement** dans `agent/.env` (`chmod 600`, ignoré par Git) avec modèle `agent/.env.example` et assistant CLI `--set-pin`.
- **Décision retenue :** Option 3 implémentée dans [`agent/shield/pin_auth.py`](../agent/shield/pin_auth.py), [`agent/ui/pin_pad.py`](../agent/ui/pin_pad.py), [`agent/ui/calming_modal.py`](../agent/ui/calming_modal.py) et [`agent/main.py`](../agent/main.py) :
  - **Pavé numérique PySide6 intégré (`PinKeypadWidget`) :** clavier tactile `0–9` + saisie clavier physique, points masqués (`● / ○`), double mode (`bypass` 15 min depuis `ALERT_PAUSED` et `unlock` depuis `PARENT_LOCKED`).
  - **Pause 15 min ciblée par processus (`_bypassed_processes`) + masquage d'occlusion Z-order :** sur PIN valide, la pause de 15 minutes (`--bypass-minutes` configurable) s'applique **uniquement au(x) processus (`pid`) sur le(s)quel(s) l'alerte a été détectée** (`0 ms` ONNX dessus) tandis que **toutes les autres applications ouvertes restent activement protégées** en temps réel (repli global uniquement en mode `--fullscreen-scan` sans PID). De plus, `crop_window_from_monitors()` masque en gris neutre (`OCCLUSION_MASK_RGB`) les zones recouvertes par des fenêtres situées au premier plan afin qu'une fenêtre en pause (ex. *Aperçu*) posée devant *Google Chrome* ne puisse jamais déclencher un faux positif sur la fenêtre derrière elle. Affiche la pastille cliquable `ParentBypassBadge` (`🛡️ Pause (Aperçu) : MM:SS` ou `🛡️ Pause (2 apps) : MM:SS` + bouton **`Réactiver`** pour reprise anticipée immédiate).
  - **Anti-bruteforce :** après **3 tentatives erronées**, verrouillage de la saisie pendant **60 s** (compte à rebours live) + enregistrement anonymisé `pin_bruteforce_attempt` (prêt pour e-mail parent `US 3.2`).
- **Justification & mesures :** Résistance élevée aux attaques GPU/ASIC (~32 Mo RAM, ~40 ms/essai), zéro dépendance pip supplémentaire, zéro secret dans le dépôt Git, et couverture complète par tests unitaires + UI Qt offscreen.
- **Conséquences & compromis :** L'envoi effectif de l'e-mail sur `pin_bruteforce_attempt` et la synchronisation du hash maître depuis le compte parent seront branchés lors du Sprint 2 Backend (`EPIC 3`).

---

## ADR-021 — Verrouillage du Backend API en FastAPI (Python 3.13) & réorganisation du backlog Sprint 2
- **Date :** 02/12/2026
- **Statut :** Validée
- **Périmètre :** `api`, `web`, `agent`, `docs`, `Trello SAFEVISION`
- **Contexte :** Après la clôture de `US 2.1` et `US 2.2` côté agent Desktop, deux questions structurantes se posaient avant de lancer les rituels de quiz (`US 2.3` / `US 2.4`) et la plateforme web :
  1. Verrouiller définitivement le framework Backend (`FastAPI` vs `NestJS`).
  2. Réordonner le backlog Trello pour éviter de coder les quiz Desktop sur des données factices alors que les profils enfants (`daily_limit_min`), le PIN maître, les thématiques de quiz et les alertes parent dépendent de l'API et du Dashboard Parent.
- **Options étudiées :**
  1. **NestJS (TypeScript) :** partage de types avec React, mais introduit un second runtime serveur (`Node.js`) en plus de Python 3.13 déjà maîtrisé sur l'agent Desktop.
  2. **FastAPI (Python 3.13) + PostgreSQL :** langage unifié Python 3.13 entre `agent/` et `apps/api/`, validation stricte **Pydantic v2** (garantissant côté API le rejet systématique de tout champ média/binaire pour l'invariant Privacy by Design), documentation OpenAPI/Swagger auto-générée, hautes performances `async`, et réutilisation directe des conventions de hashage sécurité OWASP (`scrypt`/Argon2).
- **Décision retenue :** Option 2 (**FastAPI + Python 3.13 + PostgreSQL**) et réorganisation du tableau Trello **`SAFEVISION`** dans l'ordre d'exécution logique :
  1. **Socle Backend & Dashboard Parent (`US 3.1` → `US 3.5`) AVANT les quiz Desktop (`US 2.3` → `US 2.4`) :**
     - `US 3.1` *(nouvelle)* : Socle Backend FastAPI, PostgreSQL, Auth Parent (JWT) & PIN Maître.
     - `US 3.2` *(ex `3.1`)* : Dashboard Parent React/TS — Création & gestion des profils Enfants (`daily_limit_min`, sensibilité IA, heure d'Extinction Calme).
     - `US 3.3` *(nouvelle)* : Synchronisation Agent ↔ API (télémétrie RGPD 0 image, alertes e-mail `pin_bruteforce_attempt` & `parent_burst_alert`, profil actif).
     - `US 3.4` *(ex `3.2`)* : Journal de bord Parent (Privacy-Friendly, 0 image, seuil `> 30 alertes`).
     - `US 3.5` *(ex `3.3`)* : Configuration des Thématiques & Banques de Quiz (`/api/quizzes/sync`).
  2. **Rituels Desktop, filtrage & Plateforme Web Kids (`US 2.3` → `US 2.7`) :**
     - `US 2.3` & `US 2.4` restent dans l'**agent Desktop PySide6** (écrans verrouillants natifs non contournables + cache JSON hors-ligne synchronisé depuis FastAPI).
     - `US 2.5` : Bloqueur de sites & Liste noire/blanche parentale (filtrage local sans historique envoyé au serveur).
     - `US 2.6` *(nouvelle, alignée Stitch)* : Espace Web **SafeVision Kids** (Apprentissage, Étoiles & Découverte) en React + TypeScript.
     - `US 2.7` *(nouvelle, alignée Stitch)* : Menu d'**Accessibilité & Confort Numérique** (dyslexie, taille texte, contraste doux) persisté par profil.
- **Justification & mesures :** Un seul écosystème Python 3.13 côté agent + backend, zéro donnée factice jetable lors du développement des quiz `US 2.3`/`US 2.4`, couverture 100 % des écrans Stitch et aucune carte sans critères d'acceptation (`US 5.1` et `US 2.5` complétées).
- **Conséquences & compromis :** La prochaine User Story à développer est désormais **`US 3.1`** (`apps/api/` + Docker PostgreSQL) plutôt que `US 2.3`.












