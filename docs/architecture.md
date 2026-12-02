# ARCHITECTURE.md — SafeVision

Ce document est la source de vérité technique du projet **SafeVision**. Il traduit l'arbre fonctionnel (5 Epics) en structure de code, flux de données, schéma de base de données et contrats d'API.

---

## 1. Vue d'ensemble & Architecture Système

SafeVision repose sur une architecture hybride **Edge-First / Local-First** :
* **Traitement critique en local (`apps/agent`) :** Capture d'écran, inférence IA (ONNX), floutage instantané, coupure audio et sas de médiation enfant/adulte. **Aucune donnée visuelle ne quitte l'appareil.**
* **Synchronisation légère via API (`apps/api`) :** Gestion des comptes, profils, règles, banques de quiz, abonnements Stripe, mises à jour OTA et télémétrie anonymisée (JSON uniquement).
* **Interfaces Web (`apps/web`) :** Tableau de bord Parent (gestion, stats) et Portail Smart TV (navigation télécommande + appairage QR Code).

```text
[ Appareil Utilisateur (PC / Mac) ]                [ Cloud SafeVision ]
  ├── Capture (2-4 FPS)                            ├── API REST (FastAPI / Python 3.13)
  ├── Inférence ONNX Locale  ──(Aucune image)──X   ├── PostgreSQL (Comptes, Logs texte)
  ├── Overlay Flou + Mute                          ├── Stripe (Abonnements SaaS)
  └── UI Locale (Pause, Quiz, SafeRecovery)        └── Stockage OTA (Modèles .onnx, Quiz .json)
           │                                                    ▲
           └────────── JSON léger (HTTPS / TLS) ────────────────┘
```

---

## 2. Structure du Dépôt (Monorepo)

```text
safevision/
├── GEMINI.md                      # Règles strictes pour l'agent IA
├── docs/
│   ├── architecture.md            # Ce fichier (plan technique)
│   ├── progress.md                # Mémoire de session et suivi Trello
│   ├── decisions.md               # Journal des décisions d'architecture (ADR)
│   ├── arbre_fonctionnel.md       # Arbre fonctionnel (5 Epics)
│   └── CAHIER_DES_CHARGES.md
├── apps/
│   ├── agent/                     # Client lourd Desktop (EPIC 1, 2, 4, 5.1, 5.3)
│   │   ├── src/
│   │   │   ├── capture/           # Capture écran optimisée (2-4 FPS) + veille OS
│   │   │   ├── ai/                # Runtime ONNX, prétraitement, catégorisation
│   │   │   ├── shield/            # Overlay de floutage (0 ms) + contrôle audio OS
│   │   │   ├── ui/                # Modale pause, respiration, quiz, PIN, SafeRecovery
│   │   │   ├── sync/              # Client HTTP léger, cache local SQLite, OTA updater
│   │   │   └── main.*             # Point d'entrée et orchestrateur
│   │   └── models/                # Modèles .onnx locaux (ignorés par Git si lourds)
│   ├── api/                       # Backend REST (EPIC 3, 4.3, 5.2, 5.3)
│   │   ├── src/
│   │   │   ├── auth/              # JWT, comptes parents, hashage PIN maître
│   │   │   ├── profiles/          # CRUD profils enfants/adultes + sensibilité IA
│   │   │   ├── devices/           # Appairage QR Code, gestion PC/Mac/TV
│   │   │   ├── telemetry/         # Réception logs sans capture & stats temps d'écran
│   │   │   ├── quizzes/           # Banques de questions & thématiques configurables
│   │   │   ├── recovery/          # Rapports d'hygiène numérique (SafeRecovery)
│   │   │   ├── billing/           # Intégration Stripe & webhooks SaaS
│   │   │   └── ota/               # Manifestes de versions (modèles IA & quiz)
│   │   └── migrations/            # Migrations SQL PostgreSQL
│   └── web/                       # Frontend React + TypeScript (EPIC 3, 5.1.2, 5.2)
│       └── src/
│           ├── dashboard/         # Espace Parent (profils, stats, config quiz, billing)
│           ├── tv/                # Portail Smart TV (navigation clavier/télécommande + QR)
│           └── shared/            # Composants UI, client API, types partagés
└── infra/
    ├── docker-compose.yml         # PostgreSQL + API + Web en dev local
    └── ci/                        # Pipelines lint, tests, builds Desktop (.exe / .dmg)
```

---

## 3. Cartographie Arbre Fonctionnel → Modules Techniques

### EPIC 1 : Agent Protection IA (`apps/agent`)
* **1.1 Analyse visuelle**
  * `1.1.1 Inférence locale (ONNX)` : `agent/src/ai/inference.*` — Chargement du modèle quantifié en RAM, exécution CPU/GPU local (< 50 ms).
  * `1.1.2 Catégorisation contenu` : `agent/src/ai/classifier.*` — Classification par seuils selon l'âge du profil (`violence`, `gore`, `adult`).
* **1.2 Floutage**
  * `1.2.1 Overlay instantané (0 ms)` : `agent/shield/overlay.py` — Fenêtre transparente *always-on-top* cross-platform (`PySide6`, Win/Mac/Linux) compatible jeux 3D (Roblox) et plein écran. Sur alerte confirmée (**hystérésis** : 2 frames consécutives ou 1 frame `≥ 0.85`), applique un **fond flouté plein écran** et **suspend immédiatement la boucle d'analyse (0 % CPU)** jusqu'au choix utilisateur (voir machine à états ci-dessous et `ADR-010`).
  * `1.2.2 Blocage du son` : `agent/shield/audio.py` — Mute temporaire du flux audio système dès l'apparition du flou + modale, puis rétablissement au retour à la normale.
* **1.3 Éco-gestion**
  * `1.3.1 Suspension IA si veille` : `agent/capture/power_monitor.py` — Écoute des événements OS (veille, verrouillage, écran inactif) pour passer la boucle à 0 % CPU.

### EPIC 2 : Médiation Pédagogique (`agent/ui` & `apps/web/src/tv`)
* **2.1 Sas d'interruption (Machine à états `ADR-010`)**
  ```text
  MONITORING (2 FPS) ──[alerte confirmée]──▶ ALERT_PAUSED (flou + mute + analyse en pause 0% CPU)
                                                ├── [Quitter] ──────────▶ ferme onglet/processus ─▶ MONITORING
                                                ├── [5s pour quitter] ──▶ GRACE_5S (compte à rebours 5s, max 2 essais)
                                                │                            ├── écran sain à T+5s ──▶ MONITORING
                                                │                            └── alerte à T+5s ──────▶ coupe onglet/processus ─▶ MONITORING
                                                └── [Code PIN parent] ──▶ PARENT_BYPASS_15M (pause 15 min, réactivation anticipée)
                                                                             └── [3 erreurs PIN] ────▶ lock 60s + alerte mail parent
  ```
  * `2.1.1 Modale de pause` : Modale centrée bienveillante sur fond flouté (*"Oups ! Faisons une petite pause"*) donnant le choix à l'enfant : **Quitter** (fermeture onglet `Cmd+W`/`Ctrl+W` prioritaire sur navigateurs, fermeture propre du processus sur apps/jeux avec **liste protégée système** interdisant de tuer `Finder`/`Dock`/`WindowServer`/`explorer.exe`/`SafeVision`), **5 s pour quitter** (compte à rebours discret, observation silencieuse pendant 5 s puis coupure uniquement si l'alerte persiste à `T+5s`, max 2 essais consécutifs), ou **Débloquer 15 min (Code Parent)**. Maintient un **compteur d'alertes de session** en mémoire.
  * `2.1.2 Exercice respiration` : Minuteur 60 s avec animation visuelle de respiration guidée.
* **2.2 Rituels de Quiz**
  * `2.2.1 Quiz d'ouverture` : Verrouillage au démarrage de session, débloqué après 1 question adaptée à l'âge.
  * `2.2.2 Quiz de sortie` : Alerte T-5 min, quiz de fin + **récapitulatif bienveillant de session côté enfant** (valorisation des bons réflexes et étoiles gagnées, sans culpabilisation) avant mise en pause de l'écran.
* **2.3 Déblocage**
  * `2.3.1 Code PIN (Faux positif)` : Pavé numérique vérifiant le hash local (Argon2/Bcrypt) du PIN parent pour activer une **pause de 15 minutes** (ex. devoir scolaire/faux positif) avec pastille discrète de réactivation anticipée. **Anti-bruteforce :** blocage 60 s après 3 échecs + événement `pin_bruteforce_attempt` déclenchant un **e-mail d'alerte au parent**.

### EPIC 3 : Tableau de Bord Parent (`apps/web/src/dashboard` & `apps/api`)
* **3.1 Gestion profils**
  * `3.1.1 Création profil enfant` : Formulaire + calcul automatique du niveau de sensibilité IA selon l'âge.
  * `3.1.2 PIN Maître administrateur` : Définition/modification du PIN (stocké hashé en base, synchronisé sous forme hashée sur l'agent).
* **3.2 Historique Privacy**
  * `3.2.1 Stats temps d'écran` : Agrégation quotidienne/hebdomadaire des sessions.
  * `3.2.2 Journal sans capture & Récapitulatif de session` : Liste des événements `{timestamp, category, action}` — **aucun champ média** — complétée par un **récapitulatif par session** (`alert_count`, sorties autonomes 5 s, déblocages PIN) et une **alerte de médiation pédagogique** si le volume est anormal (ex. `> 30 alertes` sur une session → conseil de discuter avec l'enfant). Notification e-mail immédiate en cas de `pin_bruteforce_attempt`.
* **3.3 Config quiz**
  * `3.3.1 Choix des thématiques` : Activation/désactivation des thèmes (cybersécurité, culture G, maths, numérique responsable) par profil.

### EPIC 4 : Mode Adulte — SafeRecovery (`apps/agent/src/ui` & `apps/api/src/recovery`)
* **4.1 Temporisation**
  * `4.1.1 Minuterie anti-impulsion` : Écran de délai incompressible (ex. 30 s) avant levée manuelle sur contenu sensible.
* **4.2 Auto-régulation**
  * `4.2.1 Cohérence cardiaque` : Module guidé accessible pendant la temporisation.
* **4.3 Rapports**
  * `4.3.1 Bilan de sevrage` : Agrégation mensuelle (impulsions évitées, temps économisé) exposée dans le dashboard sécurisé.

### EPIC 5 : Infrastructure & Onboarding (`apps/agent`, `apps/web`, `apps/api`, `infra`)
* **5.1 Multi-devices**
  * `5.1.1 Agent PC & Mac` : Packaging natif (`.exe` Windows / `.dmg` macOS) avec démarrage automatique en tâche de fond.
  * `5.1.2 Web TV & Scan QR` : Génération d'un token temporaire (TTL 5 min) affiché en QR Code sur la TV/PC, validé depuis le compte parent.
* **5.2 Abonnements (SaaS)**
  * `5.2.1 Paiement Stripe` : Checkout + gestion webhooks (`free`, `family`, `premium`) mettant à jour les quotas (nombre d'appareils, accès SafeRecovery).
* **5.3 Mises à jour**
  * `5.3.1 Maj OTA (Modèles IA)` : Vérification quotidienne du manifeste `/api/ota/latest`, téléchargement différentiel des fichiers `.onnx` et `.json` (quiz) avec vérification de checksum SHA-256.

---

## 4. Schéma de Base de Données (PostgreSQL)

| Table | Colonnes clés | Rôle |
| :--- | :--- | :--- |
| `users` | `id`, `email`, `password_hash`, `master_pin_hash`, `plan` (`free`\|`family`\|`premium`), `stripe_customer_id`, `created_at` | Comptes parents / adultes titulaires |
| `profiles` | `id`, `user_id` (FK), `name`, `type` (`child`\|`adult`), `age`, `ai_sensitivity`, `daily_limit_min`, `stars_balance`, `quiz_themes` (JSONB) | Profils protégés & préférences pédagogiques |
| `devices` | `id`, `user_id` (FK), `profile_id` (FK), `name`, `platform` (`windows`\|`macos`\|`web_tv`), `device_token_hash`, `last_seen_at` | Appareils appairés (PC, Mac, TV) |
| `pairing_codes` | `code`, `device_temp_id`, `platform`, `expires_at`, `claimed_by_user_id` | Tokens temporaires pour scan QR Code |
| `screen_sessions` | `id`, `profile_id` (FK), `device_id` (FK), `started_at`, `ended_at`, `duration_sec`, `alert_count`, `grace_exits_count`, `exit_quiz_completed` | Suivi du temps d'écran, compteur d'alertes & récap de session |
| `incident_logs` | `id`, `profile_id` (FK), `device_id` (FK), `session_id` (FK), `category` (`violence`\|`gore`\|`adult_explicit`\|`adult_suggestive`\|`security`), `action_taken` (`blur`\|`quit_app`\|`grace_5s_resolved`\|`grace_5s_killed`\|`pin_bypass_15m`\|`pin_bruteforce_attempt`), `occurred_at` | Journal **100 % texte, zéro image** (RGPD) |
| `quiz_questions` | `id`, `theme`, `min_age`, `max_age`, `question`, `options` (JSONB), `correct_index`, `version` | Banque de quiz synchronisée en local |
| `ota_releases` | `id`, `artifact_type` (`onnx_model`\|`quiz_pack`), `version`, `download_url`, `sha256_checksum`, `created_at` | Gestion des mises à jour silencieuses |

---

## 5. Contrats d'API Principaux (`apps/api`)

Toutes les routes (hors auth et webhooks) sont protégées par **JWT** (Dashboard) ou **Device Token** (Agent/TV) sur **HTTPS**.

* **Authentification & Compte**
  * `POST /api/auth/register` | `POST /api/auth/login`
  * `PUT /api/auth/master-pin` — Met à jour le PIN maître hashé.
* **Profils & Quiz (EPIC 3)**
  * `GET /api/profiles` | `POST /api/profiles` | `PATCH /api/profiles/:id`
  * `GET /api/quizzes/sync?version=X` — Retourne le delta JSON des questions par tranche d'âge et thèmes.
* **Appareils & Appairage QR (EPIC 5.1)**
  * `POST /api/devices/pairing/init` — Génère un code QR temporaire depuis la TV/PC.
  * `POST /api/devices/pairing/claim` — Valide le QR Code depuis le compte parent.
* **Télémétrie & SafeRecovery (EPIC 3.2 & 4.3)**
  * `POST /api/telemetry/events` — Reçoit un batch JSON d'incidents/sessions (validation stricte : rejette tout champ binaire/image).
  * `GET /api/telemetry/stats?profileId=X&range=7d` — Statistiques temps d'écran et historique.
  * `GET /api/recovery/report?month=YYYY-MM` — Bilan mensuel SafeRecovery.
* **Facturation & OTA (EPIC 5.2 & 5.3)**
  * `POST /api/billing/checkout` | `POST /api/billing/webhook` (Stripe).
  * `GET /api/ota/latest` — Retourne les versions courantes et checksums SHA-256 des modèles `.onnx`.