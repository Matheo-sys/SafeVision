# PROGRESS.md — Suivi & Mémoire de Session (SafeVision)

> **Règle de mise à jour (pour Antigravity) :** À la fin de chaque tâche validée, mets à jour la section *En cours*, ajoute une ligne datée dans *Fait récemment* (garde les 15 dernières entrées max), résume toute nouvelle décision ci-dessous **et documente-la en détail (`ADR-XXX`) dans [`docs/decisions.md`](./decisions.md)**, puis précise la *Prochaine étape*.

* **Sprint actif :** Sprint 1 — Core Shield (Mois 1 : Agent Desktop & IA Locale)
* **Dernière mise à jour :** 01/12/2026

---

## 1. En cours (Focus actuel)

* **Tâche active :** Banc de test multi-modèles (`--model clip|nudenet|hybrid`) + floutage ciblé uniquement sur les zones en alerte (`--blur` via PySide6 cross-platform Win/Mac/Linux).
* **User Story cible :** `1.1.2` / `1.2.1` — Validation comparative des modèles IA locaux et floutage localisé temps réel.
* **Statut :** Architecture pluggable multi-modèles et overlay de floutage ciblé PySide6 implémentés sur `feat/us-1.1.2-content-categorization`, prêts pour les tests visuels live.

---

## 2. Suivi du Backlog (Sync Trello)

### Sprint 1 — Core Shield (`EPIC 1 : Agent Protection IA`)
* [ ] `0.0` Initialisation du monorepo (`apps/api`, `apps/web`, `infra/`) & environnement Docker *(dossier `agent/` initialisé en Python 3.13)*
* [x] `1.1.1` US : Capture d'écran optimisée (2–4 FPS) & inférence locale ONNX (< 50 ms, < 5 % CPU)
* [x] `1.1.2` US : Catégorisation des contenus (`violence`, `gore`, `adult`) selon les seuils d'âge
* [ ] `1.2.1` US : Overlay de floutage instantané (0 ms, compatible jeux 3D / plein écran) + hystérésis anti-faux positif + pause analyse (0 % CPU) sur alerte *(voir `ADR-010`)*
* [ ] `1.2.2` US : Blocage temporaire du son système dès l'affichage du flou + modale
* [ ] `1.3.1` US : Mode Éco-veille (suspension IA à 0 % CPU si écran inactif/verrouillé)

### Sprint 2 — Médiation & Dashboard (`EPIC 2` & `EPIC 3`)
* [ ] `2.1.1` US : Modale de pause bienveillante (*"Oups ! Faisons une petite pause"*) sur fond flouté : choix **Quitter** (onglet navigateur / processus protégé), **5 s pour quitter** (max 2 essais, coupure uniquement si alerte persiste à `T+5s`) + compteur d'alertes de session *(voir `ADR-010`)*
* [ ] `2.1.2` US : Exercice de respiration guidée (60 s)
* [ ] `2.2.1` US : Quiz d'ouverture de session
* [ ] `2.2.2` US : Sas de fermeture (alerte T-5 min + quiz de sortie + récap bienveillant de session & étoiles)
* [ ] `2.3.1` US : Déblocage faux positif **15 min** via Code PIN parent (hash local, réactivation anticipée, anti-bruteforce 3 échecs → lock 60 s + alerte e-mail parent) *(voir `ADR-010`)*
* [ ] `3.1.1` US : CRUD profils enfants + calcul automatique sensibilité IA
* [ ] `3.1.2` US : Gestion du PIN Maître administrateur (hashé)
* [ ] `3.2.1` US : Statistiques temps d'écran (Dashboard Parent)
* [ ] `3.2.2` US : Journal d'incidents 100 % texte (zéro capture stockée) + récapitulatif de session (`alert_count` + conseil de dialogue si `> 30 alertes`) + alerte e-mail bruteforce PIN
* [ ] `3.3.1` US : Configuration des thématiques de quiz par profil

### Sprint 3 — Déploiement TV, SafeRecovery & Bêta (`EPIC 4` & `EPIC 5`)
* [ ] `4.1.1` US : Minuterie anti-impulsion (Mode SafeRecovery)
* [ ] `4.2.1` US : Module de cohérence cardiaque adulte
* [ ] `4.3.1` US : Bilan mensuel d'hygiène numérique
* [ ] `5.1.1` US : Packaging installeurs Desktop (`.exe` Windows / `.dmg` macOS)
* [ ] `5.1.2` US : Portail Web TV & appairage par scan QR Code
* [ ] `5.2.1` US : Intégration abonnements SaaS Stripe (`Free`, `Family`, `Premium`)
* [ ] `5.3.1` US : Mises à jour silencieuses OTA (modèles `.onnx` & packs quiz `.json` avec SHA-256)

---

## 3. Fait récemment (Trace chronologique)

* **01/12/2026** — `docs/decisions.md`, `docs/architecture.md`, `docs/progress.md` : Spécification complète (`ADR-010`) de la machine à états d'interruption bienveillante (fond flouté + mute + pause analyse 0 % CPU, modale Quitter / délai de grâce 5 s max 2 essais / déblocage PIN parent 15 min avec anti-bruteforce + alerte e-mail parent, compteur d'alertes par session & récapitulatif enfant/parent avec conseil de dialogue si `> 30 alertes`).
* **30/11/2026** — `agent/core/base.py`, `agent/shield/overlay.py`, `agent/tests/test_analyzer.py`, `docs/decisions.md` : Passage au **Quadtree multi-zones adaptatif** (`max_branches=4`, fusion alignée par arête sans coutures collées, zoom `12,5 % × 12,5 %` sur chaque zone isolée et couverture complète des galeries multi-images, marge `2 px` dans l'overlay) + documentation `ADR-009`.
* **30/11/2026** — `agent/core/models/siglip2_onnx.py`, `agent/core/base.py`, `agent/shield/overlay.py`, `agent/main.py`, `docs/decisions.md` : Ajout du plugin **Google SigLIP 2 ONNX** (`--model siglip2`, `safe=0.993` sur écran sain, `adult=0.970` sur Roblox NSFW, `0.994` sur MYM, ~92 ms sur CoreML), factorisation du **Quadtree 3 niveaux (`12,5 % × 12,5 %`)**, bordure nette + option `--box-only`, et documentation `ADR-008`.
* **30/11/2026** — `agent/core/models/`, `agent/main.py`, `docs/decisions.md` : Retrait du plugin expérimental `shieldgemma2` (trop lourd : 46 s de chargement, > 32 s/frame — documenté en `ADR-007`), ajout d'un garde-fou `try/except` dans le worker `QThread` de `main.py`, et retour sur la pile légère ONNX (`clip`, `nudenet`, `hybrid`) pour phase de fine-tuning.
* **30/11/2026** — `docs/decisions.md`, `GEMINI.md`, `docs/progress.md`, `docs/architecture.md`, `.agents/skills/safevision-git/SKILL.md` : Création du journal des décisions (`ADR-001` à `ADR-006`) et ajout de la règle de mise à jour systématique dans tous les fichiers de cadrage.
* **30/11/2026** — `agent/core/models/shieldgemma2.py`, `agent/core/models/__init__.py`, `agent/tests/test_analyzer.py` : Ajout du plugin **Google ShieldGemma 2 (4B)** (`--model shieldgemma2`, imports lazy `torch`/`transformers`, support cross-platform CUDA/MPS/CPU, policies `sexual` + `suggestive` + `violence` + `dangerous` calibrées par âge).
* **30/11/2026** — `agent/core/{base,registry,models/*}.py`, `agent/shield/overlay.py`, `agent/main.py`, `GEMINI.md` : Mise en place d'une architecture pluggable multi-modèles (`--model clip|nudenet|hybrid`, ajout de nouveaux modèles via `@register_model`), verrouillage de **PySide6 (Qt 6)** pour Win/Mac/Linux, et floutage gaussien ciblé **uniquement sur les zones en alerte** (`--blur`, click-through, anti-scintillement natif Win/Mac + fallback Linux).
* **30/11/2026** — `agent/core/classifier.py`, `agent/core/analyzer.py`, `agent/tests/test_analyzer.py` : Ajout des prompts 3D / Roblox NSFW et passage au max-pooling par catégorie (détection validée sur 4/4 images Roblox NSFW, MYM et Vénus).
* **30/11/2026** — `agent/core/classifier.py`, `agent/core/analyzer.py`, `agent/main.py`, `agent/tests/test_analyzer.py`, `agent/requirements.txt`, `GEMINI.md`, `.gitignore` : Implémentation de l'US `1.1.2` — moteur local **CLIP ViT-B/32 ONNX** (`vision_model_fp16.onnx` sur CoreML + encodage prompts one-shot via `text_model_int8.onnx`, zéro PyTorch), 3 profils d'âge (`child_7_10`, `teen_11_14`, `adult_recovery`), détection validée en ~31–36 ms sur écran sain (`safe=0.952`), nu explicite (`0.958`) et contenu suggestif MYM (`adult=0.957`), 9/9 tests verts.
* **30/11/2026** — `agent/core/analyzer.py`, `agent/main.py`, `agent/tests/test_analyzer.py` : Correction du pipeline image (passage en RGB pour contourner la double inversion de `nudenet 3.4.2`, redimensionnement proportionnel max `960 px`, `mss.MSS()`, mode `--debug` métadonnées seules, 6/6 tests verts) et validation de la fusion US `1.1.1` sur `main`.
* **30/11/2026** — `agent/core/analyzer.py`, `agent/main.py`, `agent/tests/test_analyzer.py`, `agent/requirements.txt`, `GEMINI.md` : Implémentation de l'US `1.1.1` (capture `mss` 2 FPS redimensionnée en RAM, inférence locale ONNX via `NudeDetector` avec `CoreMLExecutionProvider` ~19–20 ms, tests unitaires/intégration verts) et verrouillage de Python 3.13 pour l'Agent Desktop.
* **30/11/2026** — `.gitignore`, `.agents/skills/safevision-git/` : Initialisation du dépôt Git local (`main`), configuration du `.gitignore` (stack + Privacy by Design) et création du skill `safevision-git` avec script de contrôle pré-commit.
* **30/11/2026** — `GEMINI.md`, `docs/ARCHITECTURE.md`, `docs/PROGRESS.md` : Mise en place des fichiers de cadrage Antigravity, traduction de l'arbre fonctionnel en architecture technique et initialisation du suivi de sprints.
* **30/11/2026** — `docs/cahier_des_charges_safevision.md` : Finalisation du cahier des charges complet (spécifications fonctionnelles, contraintes RGPD/éco-conception, roadmap 4 mois).

---

## 4. Décisions Techniques (Log)

> Historique complet, options étudiées et justifications chiffrées dans **[`docs/decisions.md`](./decisions.md)** *(à compléter à chaque nouvelle décision)*.

### Validées
* **Framework UI Agent Desktop : PySide6 (Qt 6) :** Choix verrouillé pour compatibilité native **Windows, macOS et Linux** (overlay de floutage ciblé click-through + futures modales pause/respiration/quiz/PIN).
* **Architecture IA pluggable (`agent/core/registry.py`) :** Interface commune `BaseAnalyzer` + sortie `RegionBox` normalisée `[0, 1]`, permettant de brancher/comparer n'importe quel modèle local via `--model` sans modifier la boucle principale ni l'overlay.
* **Agent Desktop en Python 3.13 (`agent/`) :** Choix validé (`mss`, `Pillow`, `NumPy`, `onnxruntime` avec `CoreMLExecutionProvider` + fallback `CPUExecutionProvider`).
* **Transition vers un classifieur vision-langage ONNX (`MobileCLIP` / `CLIP`) pour l'US `1.1.2` :** Les tests réels ont montré que `NudeNet 320n` ne détecte ni les scènes suggestives/lingerie (type MYM/OnlyFans) ni la violence/gore/3D ; un encodeur image ONNX avec embeddings texte pré-calculés couvrira toutes les catégories en un seul passage local (< 50 ms) avec seuils configurables par tranche d'âge.
* **IA 100 % Locale (ONNX Runtime / TFLite) :** Aucune image ni capture d'écran ne quitte la machine utilisateur (Privacy by Design / RGPD + réduction des coûts serveurs GPU).
* **Éco-conception :** Boucle de capture bridée à 2–4 FPS avec mise en veille automatique sur inactivité OS.
* **Architecture Monorepo :** Regroupement de `agent/` (client lourd), `apps/api` et `apps/web` dans un dépôt unique pour faciliter la cohérence des contrats JSON et le suivi Git.
* **Base de données :** PostgreSQL pour les comptes, profils, abonnements et logs texte anonymisés.
* **Workflow Git (`safevision-git`) :** Branche principale `main`, branches par User Story (`feat/us-<id>-<slug>`), Conventional Commits en anglais avec scopes monorepo et garde-fous pré-commit RGPD/secrets.

### À verrouiller (avant de coder)
* [ ] **Modèle IA final par défaut :** Benchmark live en cours entre `clip`, `nudenet`, `hybrid` et futurs plugins (ex. `siglip`, `mobileclip`, `nsfw_vit`).
* [ ] **Framework Backend API :** Trancher entre **FastAPI (Python)** ou **NestJS (TypeScript)**.

---

## 5. Bugs connus & Dettes techniques

* *Aucun bug bloquant ouvert (le remplacement de `NudeNet 320n` par CLIP ViT-B/32 ONNX résout la détection des contenus suggestifs, violents et gore ; calibration fine des prompts à poursuivre au fil des tests réels).*

---

## 6. Prochaine étape (Prochain prompt Antigravity)

1. Tester `python main.py --debug` (et `--profile child_7_10` / `teen_11_14` / `adult_recovery`) en live puis fusionner `feat/us-1.1.2-content-categorization` dans `main`.
2. Verrouiller le framework UI Desktop (**PySide6/PyQt** vs **Tkinter**) et implémenter l'**US `1.2.1`** (overlay de floutage instantané 0 ms compatible jeux 3D / plein écran).