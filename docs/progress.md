# PROGRESS.md — Suivi & Mémoire de Session (SafeVision)

> **Règle de mise à jour (pour Antigravity) :** À la fin de chaque tâche validée, mets à jour la section *En cours*, ajoute une ligne datée dans *Fait récemment* (garde les 15 dernières entrées max), résume toute nouvelle décision ci-dessous **et documente-la en détail (`ADR-XXX`) dans [`docs/decisions.md`](./decisions.md)**, puis précise la *Prochaine étape*.

* **Sprint actif :** Sprint 2 — Backend FastAPI, Dashboard Parent & Médiation (`EPIC 3` puis `EPIC 2`)
* **Dernière mise à jour :** 02/12/2026

---

## 1. En cours (Focus actuel)

* **Tâche active :** **`US 2.1` & `US 2.2` terminées à 100 % et mergées sur `main`** (**58/58 tests verts**). Backend verrouillé sur **FastAPI (Python 3.13)** (`ADR-021`) et backlog Trello `SAFEVISION` réorganisé dans l'ordre d'exécution logique (`EPIC 3` avant `US 2.3`/`US 2.4`).
* **User Story cible (Trello) :** Prochaine carte : `US 3.1 - Socle Backend FastAPI, PostgreSQL, Auth Parent & PIN Maître` *(`US 2.1` et `US 2.2` passées dans **Fait** sur `SAFEVISION`)*.
* **Statut :** Branche `main` propre et poussée sur `origin/main` (58/58 tests verts). Prêt à démarrer **`US 3.1`**.

---

## 2. Suivi du Backlog (Sync Trello — `SAFEVISION`)

### Sprint 1 — Core Shield (`EPIC 1 : Agent de Protection IA`) — ✅ TERMINÉ
* [x] `US 1.1` Capture vidéo optimisée (2–4 FPS, < 5 % CPU) *(Trello : **Fait**)*
* [x] `US 1.2` Inférence IA Locale ONNX (`siglip2` par défaut + `clip` rapide, catégorisation multi-risques par âge, latence fixe CoreML `batch=1`) *(Trello : **Fait**)*
* [x] `US 1.3` Floutage instantané (Overlay `PySide6` multi-fenêtres + capture unique/écran + découpage Z-order `QRegion` + hystérésis — `ADR-010`, `ADR-014`, `ADR-017`) *(Trello : **Fait**)*
* [x] `US 1.4` Mode Éco-veille (suspension IA & capture à 0 % CPU si écran éteint/verrouillé + éco-inactivité anti-contournement vidéo — `ADR-015`) *(Trello : **Fait**)*

### Sprint 2 — Sas d'interruption, Backend FastAPI, Dashboard & Rituels (`EPIC 2` & `EPIC 3`) — *Ordre Trello*
* [x] `US 2.1` Modale d'apaisement (Sas de rupture) sur fond flouté : choix **Quitter** / **5 s pour quitter** (anti-spam hybride + escalade `PARENT_LOCKED`) / **Code Parent** + compteur d'alertes de session (`ADR-010`, `ADR-018`, `ADR-019`) *(Trello : **Fait**)*
* [x] `US 2.2` Déblocage par le parent (Code PIN `scrypt`) : pause **15 min ciblée par processus**, masquage d'occlusion Z-order, réactivation anticipée, anti-bruteforce 3 échecs → lock 60 s + alerte e-mail parent (`ADR-010`, `ADR-020`) *(Trello : **Fait**)*
* [ ] `US 3.1` Socle Backend **FastAPI**, PostgreSQL, Auth Parent (JWT) & PIN Maître
* [ ] `US 3.2` Dashboard Parent (React + TS) : Création & gestion des profils Enfants + sensibilité IA par âge & `daily_limit_min`
* [ ] `US 3.3` Synchronisation Agent ↔ API (Télémétrie RGPD 0 image, Alertes E-mail `pin_bruteforce_attempt` / `parent_burst_alert` & Profil actif)
* [ ] `US 3.4` Journal de bord Parent (Privacy-Friendly, 0 image) + récap session (`alert_count` + conseil de dialogue si `> 30 alertes`)
* [ ] `US 3.5` Configuration des Thématiques & Banques de Quiz (`/api/quizzes/sync`)
* [ ] `US 2.3` Quiz d'ouverture de session & Chronomètre de quota quotidien (`SessionTimer` PySide6)
* [ ] `US 2.4` Sas de fermeture (`T-5 min`, Quiz de sortie, Extinction Calme & récap bienveillant enfant + Étoiles)
* [ ] `US 2.5` Bloqueur de sites & Liste noire/blanche parentale (filtrage local Privacy by Design + écran bienveillant)
* [ ] `US 2.6` Espace Web **SafeVision Kids** (Apprentissage, Étoiles & Découverte — React + TS, Stitch)
* [ ] `US 2.7` Menu d'Accessibilité & Confort Numérique (dyslexie, taille texte, contraste doux — Stitch)

### Sprint 3 — SafeRecovery, Déploiement TV & SaaS (`EPIC 4` & `EPIC 5`)
* [ ] `US 4.1` Minuterie anti-impulsion & Cohérence cardiaque (Mode SafeRecovery)
* [ ] `US 4.2` Bilan d'hygiène numérique mensuel (SafeRecovery)
* [ ] `US 5.1` Déploiement & Packaging multi-plateformes (`.dmg` macOS / `.exe` Windows / Linux + Docker & CI)
* [ ] `US 5.2` Synchronisation multi-appareils & Portail Smart TV (QR Code)
* [ ] `US 5.3` Souscription Stripe & Vitrine Éthique (SaaS : `Free`, `Family`, `Premium`)
* [ ] `US 5.4` Mises à jour silencieuses OTA (modèles `.onnx` & packs quiz `.json` avec SHA-256)

---

## 3. Fait récemment (Trace chronologique — 15 dernières entrées)

* **02/12/2026** — `Trello SAFEVISION`, `GEMINI.md`, `docs/{decisions,progress,architecture}.md` : Verrouillage du Backend API en **FastAPI (Python 3.13) + PostgreSQL** (`ADR-021`), ajout des 4 stories manquantes (`US 3.1`, `US 3.3`, `US 2.6`, `US 2.7`), rédaction des descriptions de `US 2.5` (*Bloqueur de sites*) et `US 5.1`, renumérotation cohérente et réordonnancement des 16 cartes `A faire` dans l'ordre exact d'exécution (`US 3.1` → `US 3.5` puis `US 2.3` → `US 2.7` puis `EPIC 4` & `EPIC 5`).
* **02/12/2026** — `agent/shield/{worker,pin_auth,window_tracker,overlay}.py`, `agent/ui/{pin_pad,calming_modal}.py`, `agent/main.py`, `agent/tests/test_pin_auth.py`, `docs/decisions.md` : Clôture complète et merge sur `main` (`2aae50a`) de **`US 2.2`** (**58/58 tests verts**, Trello **Fait**) — extraction `shield/worker.py` (`main.py` 1 280 → 363 lignes), pause 15 min ciblée par processus + masquage d'occlusion Z-order, correction `Qt.DirectConnection` sur bouton `Réactiver`, hash `scrypt` OWASP dans `agent/.env`.
* **01/12/2026** — `agent/ui/calming_modal.py`, `agent/shield/{session_state,audio,app_controller,overlay}.py`, `agent/main.py`, `agent/tests/test_interruption.py`, `docs/decisions.md` : Implémentation de l'**`US 2.1` — Modale d'apaisement (Sas de rupture)** sur `feat/us-2.1-calming-modal` alignée sur le design Stitch `0012bd8e` (floutage plein écran tous moniteurs, coupure/restauration son système, pause IA `0 % CPU`, sphère de respiration 60 s intégrée, 2 boutons centraux **Quitter / Fermer l'onglet** + **5 s pour quitter** max 2 essais, hook **Code Parent** prêt pour `US 2.2`, compteur d'alertes anonymisé de session, **50/50 tests verts**, `ADR-018`).
* **01/12/2026** — `docs/epic1_core_shield.md`, `docs/progress.md`, `main`, `Trello SAFEVISION` : Clôture complète de l'**EPIC 1** — merge de `US 1.3` + `US 1.4` + bouclier multi-fenêtres dans `main` + push `origin`, passage de `US 1.3` et `US 1.4` dans **Fait** sur Trello, et rédaction du guide récapitulatif complet vulgarisé + technique de l'EPIC 1 (`docs/epic1_core_shield.md`).
* **01/12/2026** — `agent/core/classifier.py`, `agent/shield/window_tracker.py`, `agent/shield/overlay.py`, `agent/main.py`, `agent/tests/test_analyzer.py`, `docs/decisions.md` : Correction des faux positifs YouTube/Twitch webcam (`adult_suggestive` `0.858 → 0.001`, 8/8 captures réelles validées, `ADR-016`) + passage au **bouclier multi-fenêtres par capture unique/écran** (crop RAM Retina-safe, diff par fenêtre 0 ms si fixe, plafond 2 IA/tick round-robin, overlays indépendants avec découpage Z-order `QRegion`, 34/34 tests verts, `ADR-017`).
* **01/12/2026** — `agent/shield/power_monitor.py`, `agent/shield/__init__.py`, `agent/main.py`, `agent/tests/test_analyzer.py`, `docs/decisions.md` : Merge `US 1.3` dans `main`, puis implémentation de l'**`US 1.4 - Mode Éco-veille`** sur `feat/us-1.4-eco-sleep` (détection native veille écran/verrouillage/session/inactivité macOS/Windows/Linux, suspension `0 % CPU` sans capture ni ONNX, éco-inactivité `0,5 FPS` sur écran fixe sans contourner la lecture vidéo, flag `--idle-timeout`, 32/32 tests verts, `ADR-015`).
* **01/12/2026** — `agent/shield/window_tracker.py`, `agent/shield/overlay.py`, `agent/main.py`, `agent/tests/test_analyzer.py`, `docs/decisions.md` : Merge `US 1.2` dans `main` + push `origin` + passage `US 1.2` en **Fait** sur Trello, puis implémentation sur `feat/us-1.3-window-blur-overlay` du **floutage strict de la fenêtre active** (cross-platform CoreGraphics/Win32/xdotool, multi-écrans, suivi de déplacement, skip ONNX à 0 ms tant que l'image ne change pas, 26/26 tests verts) et documentation `ADR-014`.
* **01/12/2026** — `agent/core/models/{siglip2,clip}_onnx.py`, `agent/core/classifier.py`, `agent/main.py`, `docs/decisions.md` : Correction du gel CoreML de 23 s sur alerte via `batch_size=1` fixe + `localize=False` par défaut (`--zones` opt-in) et ajout des prompts 3D/Roblox `gore`/`violence` — latence constante **183–188 ms** en veille comme en alerte, `ROBLOX_GORE` classé en `gore=0.833`, 20/20 tests verts, `ADR-013`.
* **01/12/2026** — `agent/core/classifier.py`, `agent/core/models/{siglip2,clip}_onnx.py`, `agent/main.py`, `agent/tests/test_analyzer.py`, `docs/decisions.md` : Recalibrage anti-faux positifs (`child_7_10`: `0.65/0.70/0.82`, prompt art/musée dans `SAFE`), ajout du *Sticky Focus* et de `AlertHysteresis` (2 frames ou `≥ 0.90` pour activer, 2 frames saines pour lever) — validé 5/5 sur chaque capture (0 faux positif sur recherche Botticelli, 0 clignotement sur Roblox ultra-large/MYM), 20/20 tests verts, `ADR-012`.
* **01/12/2026** — `Trello SAFEVISION`, `agent/core/`, `agent/main.py`, `agent/requirements.txt`, `GEMINI.md`, `docs/decisions.md` : Synchronisation des 5 cartes Trello (`US 1.3`, `2.1`, `2.2`, `2.4`, `3.2`) avec `ADR-010`, nettoyage pré-merge (suppression `nudenet`/`hybrid`/OpenCV, conservation de `siglip2` par défaut + `clip` rapide), ajout du **scan multi-vues rotatif** détectant les petites fenêtres sur écrans ultra-larges sans zoom (`IMG_5700.jpg` détecté à `0.853`), 19/19 tests verts, et `ADR-011`.
* **01/12/2026** — `docs/decisions.md`, `docs/architecture.md`, `docs/progress.md` : Spécification complète (`ADR-010`) de la machine à états d'interruption bienveillante (fond flouté + mute + pause analyse 0 % CPU, modale Quitter / délai de grâce 5 s max 2 essais / déblocage PIN parent 15 min avec anti-bruteforce + alerte e-mail parent, compteur d'alertes par session & récapitulatif enfant/parent avec conseil de dialogue si `> 30 alertes`).
* **30/11/2026** — `agent/core/base.py`, `agent/shield/overlay.py`, `agent/tests/test_analyzer.py`, `docs/decisions.md` : Passage au **Quadtree multi-zones adaptatif** (`max_branches=4`, fusion alignée par arête sans coutures collées, zoom `12,5 % × 12,5 %`) + documentation `ADR-009`.
* **30/11/2026** — `agent/core/models/siglip2_onnx.py`, `agent/core/base.py`, `agent/shield/overlay.py`, `agent/main.py`, `docs/decisions.md` : Ajout du plugin **Google SigLIP 2 ONNX** (`--model siglip2`, `safe=0.993`, `adult=0.970–0.994`, ~92 ms sur CoreML) + documentation `ADR-008`.
* **30/11/2026** — `agent/core/models/`, `agent/main.py`, `docs/decisions.md` : Retrait du plugin expérimental `shieldgemma2` (46 s de chargement, > 32 s/frame — documenté en `ADR-007`), ajout d'un garde-fou `try/except` dans le worker `QThread`.
* **30/11/2026** — `docs/decisions.md`, `GEMINI.md`, `docs/progress.md`, `docs/architecture.md`, `.agents/skills/safevision-git/SKILL.md` : Création du journal des décisions (`ADR-001` à `ADR-006`) et ajout de la règle de mise à jour systématique.
* **30/11/2026** — `agent/core/{base,registry,models/*}.py`, `agent/shield/overlay.py`, `agent/main.py`, `GEMINI.md` : Architecture pluggable multi-modèles (`@register_model`), verrouillage **PySide6 (Qt 6)** Win/Mac/Linux et overlay click-through anti-scintillement (`NSWindowSharingNone` / `WDA_EXCLUDEFROMCAPTURE`).
* **30/11/2026** — `agent/core/classifier.py`, `agent/core/analyzer.py`, `agent/tests/test_analyzer.py` : Prompts 3D / Roblox NSFW + max-pooling par catégorie.
* **30/11/2026** — `agent/core/classifier.py`, `agent/core/analyzer.py`, `agent/main.py`, `agent/requirements.txt` : Implémentation **CLIP ViT-B/32 ONNX** (zéro PyTorch, 3 profils d'âge, < 35 ms sur CoreML).
* **30/11/2026** — `agent/core/analyzer.py`, `agent/main.py`, `agent/tests/test_analyzer.py` : Validation et fusion `US 1.1` (capture 2 FPS en RAM, aspect ratio préservé) sur `main`.
* **30/11/2026** — `.gitignore`, `.agents/skills/safevision-git/` : Initialisation dépôt Git (`main`), `.gitignore` Privacy by Design et skill `safevision-git` avec contrôles pré-commit.
* **30/11/2026** — `GEMINI.md`, `docs/architecture.md`, `docs/progress.md`, `docs/CAHIER_DES_CHARGES.md` : Cadrage complet du projet et cahier des charges.

---

## 4. Décisions Techniques (Log)

> Historique complet, options étudiées et justifications chiffrées dans **[`docs/decisions.md`](./decisions.md)** *(à compléter à chaque nouvelle décision)*.

### Validées
* **Backend API : FastAPI (Python 3.13) + PostgreSQL (`ADR-021`) :** Écosystème Python unifié entre `agent/` et `apps/api/`, validation stricte Pydantic v2 (rejet garanti de tout champ image/média), OpenAPI auto-générée et backlog Sprint 2 réordonné (`EPIC 3` avant `US 2.3`/`US 2.4`).
* **Floutage fenêtre active + diff perceptuel (`ADR-014`) :** Suivi natif de la fenêtre active (`CoreGraphics` / `Win32` / `xdotool`), 1 seule passe ONNX `batch=1` (~90 ms `siglip2` / ~27 ms `clip`), skip ONNX complet (`0 ms` GPU/ANE) tant que l'image ne bouge pas.
* **Pile IA ONNX pure (`ADR-011` / `ADR-013`) :** `siglip2` par défaut (`onnx-community/siglip2-base-patch16-224-ONNX`), `clip` en mode rapide (`< 30 ms`), inférence `batch_size=1` fixe sur CoreML.
* **Framework UI Agent Desktop : PySide6 (Qt 6) (`ADR-005`) :** Compatibilité native **Windows, macOS et Linux** (overlay click-through + futures modales pause/respiration/quiz/PIN).
* **Machine à états d'interruption bienveillante (`ADR-010`, `ADR-018`, `ADR-019`, `ADR-020`) :** Flou + mute + pause IA, modale `Quitter` / `5 s pour quitter` (anti-spam hybride + escalade `PARENT_LOCKED`) / `PIN parent scrypt` (pause 15 min ciblée par processus + masquage occlusion Z-order + anti-bruteforce 3 échecs → lock 60 s + mail parent) + compteur d'alertes session & récap (`> 30` alertes → conseil de dialogue).
* **IA 100 % Locale (ONNX Runtime) & Éco-conception :** Zéro image sur disque ou réseau (RGPD strict), 2–4 FPS max, suspension auto sur écran verrouillé / inactif.
* **Base de données & Monorepo :** PostgreSQL (métadonnées texte anonymisées uniquement) + monorepo (`agent/`, `apps/api`, `apps/web`).

### À verrouiller
* *Aucune décision d'architecture bloquante en suspens pour Sprint 2.*

---

## 5. Bugs connus & Dettes techniques

* *Aucun bug bloquant ouvert.* Les 58 tests unitaires et UI offscreen de l'agent (`EPIC 1`, `US 2.1`, `US 2.2`) sont verts sur `main`.

---

## 6. Prochaine étape (Prochain prompt Antigravity)

1. Démarrer **`US 3.1` — Socle Backend FastAPI, PostgreSQL, Auth Parent & PIN Maître** sur `feat/us-3.1-fastapi-auth` (`infra/docker-compose.yml`, `apps/api/`, SQLAlchemy/Alembic, JWT + hashage OWASP mot de passe & PIN maître, tests `pytest`).
2. Enchaîner sur **`US 3.2` — Dashboard Parent (React + TypeScript)** puis **`US 3.3` — Synchronisation Agent ↔ API**, avant de brancher les rituels de quiz **`US 2.3`** / **`US 2.4`** sur des profils et banques réels.
