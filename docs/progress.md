# PROGRESS.md — Suivi & Mémoire de Session (SafeVision)

> **Règle de mise à jour (pour Antigravity) :** À la fin de chaque tâche validée, mets à jour la section *En cours*, ajoute une ligne datée dans *Fait récemment* (garde les 15 dernières entrées max), note toute nouvelle décision technique et précise la *Prochaine étape*.

* **Sprint actif :** Sprint 1 — Core Shield (Mois 1 : Agent Desktop & IA Locale)
* **Dernière mise à jour :** 30/11/2026

---

## 1. En cours (Focus actuel)

* **Tâche active :** Initialisation du monorepo & verrouillage de la stack technique (Agent Desktop + API).
* **User Story cible :** `1.1.1` — Capture d'écran optimisée (2–4 FPS) & inférence locale ONNX.
* **Statut :** Prêt à démarrer.

---

## 2. Suivi du Backlog (Sync Trello)

### Sprint 1 — Core Shield (`EPIC 1 : Agent Protection IA`)
* [ ] `0.0` Initialisation du monorepo (`apps/agent`, `apps/api`, `apps/web`, `infra/`) & environnement Docker
* [ ] `1.1.1` US : Capture d'écran optimisée (2–4 FPS) & inférence locale ONNX (< 50 ms, < 5 % CPU)
* [ ] `1.1.2` US : Catégorisation des contenus (`violence`, `gore`, `adult`) selon les seuils d'âge
* [ ] `1.2.1` US : Overlay de floutage instantané (0 ms, compatible jeux 3D / plein écran)
* [ ] `1.2.2` US : Blocage temporaire du son système si détection critique
* [ ] `1.3.1` US : Mode Éco-veille (suspension IA à 0 % CPU si écran inactif/verrouillé)

### Sprint 2 — Médiation & Dashboard (`EPIC 2` & `EPIC 3`)
* [ ] `2.1.1` US : Modale de pause bienveillante (*"Oups ! Faisons une petite pause"*)
* [ ] `2.1.2` US : Exercice de respiration guidée (60 s)
* [ ] `2.2.1` US : Quiz d'ouverture de session
* [ ] `2.2.2` US : Sas de fermeture (alerte T-5 min + quiz de sortie + étoiles)
* [ ] `2.3.1` US : Déblocage faux positif via Code PIN parent
* [ ] `3.1.1` US : CRUD profils enfants + calcul automatique sensibilité IA
* [ ] `3.1.2` US : Gestion du PIN Maître administrateur (hashé)
* [ ] `3.2.1` US : Statistiques temps d'écran (Dashboard Parent)
* [ ] `3.2.2` US : Journal d'incidents 100 % texte (zéro capture stockée)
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

* **30/11/2026** — `.gitignore`, `.agents/skills/safevision-git/` : Initialisation du dépôt Git local (`main`), configuration du `.gitignore` (stack + Privacy by Design) et création du skill `safevision-git` avec script de contrôle pré-commit.
* **30/11/2026** — `GEMINI.md`, `docs/ARCHITECTURE.md`, `docs/PROGRESS.md` : Mise en place des fichiers de cadrage Antigravity, traduction de l'arbre fonctionnel en architecture technique et initialisation du suivi de sprints.
* **30/11/2026** — `docs/cahier_des_charges_safevision.md` : Finalisation du cahier des charges complet (spécifications fonctionnelles, contraintes RGPD/éco-conception, roadmap 4 mois).

---

## 4. Décisions Techniques (Log)

### Validées
* **IA 100 % Locale (ONNX Runtime / TFLite) :** Aucune image ni capture d'écran ne quitte la machine utilisateur (Privacy by Design / RGPD + réduction des coûts serveurs GPU).
* **Éco-conception :** Boucle de capture bridée à 2–4 FPS avec mise en veille automatique sur inactivité OS.
* **Architecture Monorepo :** Regroupement de `apps/agent`, `apps/api` et `apps/web` dans un dépôt unique pour faciliter la cohérence des contrats JSON et le suivi Git.
* **Base de données :** PostgreSQL pour les comptes, profils, abonnements et logs texte anonymisés.
* **Workflow Git (`safevision-git`) :** Branche principale `main`, branches par User Story (`feat/us-<id>-<slug>`), Conventional Commits en anglais avec scopes monorepo et garde-fous pré-commit RGPD/secrets.

### À verrouiller (avant de coder)
* [ ] **Langage Agent Desktop :** Trancher entre **Python (PyQt/PySide6)** (prototypage rapide IA) ou **Rust (Tauri)** (empreinte RAM/CPU minimale et binaire ultra-léger).
* [ ] **Framework Backend API :** Trancher entre **FastAPI (Python)** ou **NestJS (TypeScript)**.

---

## 5. Bugs connus & Dettes techniques

* *Aucun bug enregistré pour le moment (phase d'initialisation).*

---

## 6. Prochaine étape (Prochain prompt Antigravity)

1. Valider le choix de stack (**Agent Desktop** et **API**) et mettre à jour la section 2 de `GEMINI.md` et la section 4 de `docs/PROGRESS.md`.
2. Initialiser l'arborescence du monorepo (`apps/agent`, `apps/api`, `apps/web`, `infra/docker-compose.yml`).
3. Démarrer l'implémentation de la **US 1.1.1** (boucle de capture 2–4 FPS + test d'inférence locale ONNX) sur une branche `feat/us-1.1.1-local-onnx-capture`.