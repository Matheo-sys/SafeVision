# GEMINI.md — SafeVision

## 1. Contexte du projet
**SafeVision** est un logiciel de protection d'écran et de médiation pédagogique pour les familles (enfants 7–14 ans) et les adultes en auto-régulation (*SafeRecovery*).
- **Cœur métier :** Détection et floutage en temps réel des contenus inadaptés (y compris jeux 3D type Roblox et Smart TV) via une IA **100 % locale** + rituels de quiz (sas de déconnexion) pour éviter les crises d'arrêt d'écran.
- **Documentation de référence :**
  - Architecture et schémas : `@docs/architecture.md`
  - Suivi et mémoire de session : `@docs/progress.md`
  - Journal des décisions (ADR) : `@docs/decisions.md`
  - Cahier des charges : `@docs/CAHIER_DES_CHARGES.md`
- **Tableau Trello autorisé (exclusif) :**
  - Nom : **SAFEVISION**
  - URL : https://trello.com/b/UolmtEEn/safevision
  - Board ARI : `ari:cloud:trello::board/workspace/691d9f30921f33ef947ca7fd/6aeb2b5db5ca157cb9acc351`
  - **Règle stricte :** Utiliser **uniquement** ce tableau Trello pour ce projet. Ne jamais lire, modifier ou créer de contenu sur un autre tableau.

---

## 2. Stack Technique
- **Agent Desktop (Client lourd — `agent/`) :** **Python 3.13** (`mss`, `Pillow`, `NumPy`, **PySide6 / Qt 6** cross-platform Win/Mac/Linux) + Inférence locale **ONNX Runtime** (`CoreMLExecutionProvider` / `CPUExecutionProvider`) avec registre pluggable ONNX pur (**`siglip2`** par défaut, **`clip`** mode rapide `< 30 ms`).
- **Frontend Web & Portail TV :** React.js + TypeScript.
- **Backend API :** FastAPI (Python) ou NestJS (Node.js/TypeScript) *(à verrouiller)*.
- **Base de données :** PostgreSQL.
- **Paiement & DevOps :** Stripe (SaaS), Docker, GitHub Actions / GitLab CI.

---

## 3. Règles Non-Négociables (Invariants)
Tu DOIS respecter ces 4 principes sur chaque ligne de code générée :

1. **Privacy by Design (RGPD strict) :**
   - L'inférence IA et la capture d'écran tournent **exclusivement en local**.
   - **INTERDICTION ABSOLUE** d'envoyer, sauvegarder sur disque ou logger une capture d'écran, un flux vidéo ou une donnée visuelle vers le Backend ou un service tiers.
   - Les journaux d'incidents envoyés au Dashboard Parent ne contiennent que des métadonnées anonymisées (horodatage, catégorie détectée, action prise).

2. **Éco-conception & Performances :**
   - La capture d'écran de l'agent est cadencée entre **2 et 4 FPS** (jamais de capture 60 FPS en continu).
   - Consommation cible en tâche de fond : **< 5 % CPU**.
   - Suspension automatique de l'analyse lorsque l'écran est verrouillé ou en veille.
   - Trafic réseau limité à des payloads JSON légers.

3. **Sécurité (OWASP / ANSSI) :**
   - Aucun secret, clé API (Stripe, JWT) ou mot de passe en dur dans le code (utiliser `.env`).
   - Validation systématique des entrées utilisateur côté API.
   - Hashage sécurisé des mots de passe et codes PIN parents (Bcrypt / Argon2).

4. **Philosophie UX (Bienveillance) :**
   - Jamais d'écran d'erreur punitif ou culpabilisant côté enfant : toujours privilégier un ton apaisant et pédagogique.

---

## 4. Workflow & Règles de Collaboration (Antigravity)
- **Planifier avant de coder :** Avant toute modification de plus d'un fichier, propose un plan clair listant les fichiers créés/modifiés et attends ma validation.
- **Périmètre strict :** Ne modifie jamais de fichiers hors du périmètre de la User Story (US) en cours. Pas de refactoring opportuniste non demandé.
- **Qualité du code :** Code typé strictement (TypeScript / Type hints Python), modulaire, lisible et commenté uniquement sur la logique complexe (le *pourquoi*, pas le *quoi*).
- **Vérification :** Après chaque implémentation, exécute les tests unitaires et le linter correspondants pour t'assurer qu'il n'y a aucune régression.
- **Mémoire obligatoire :**
  - À la fin de chaque tâche validée, mets à jour `@docs/progress.md` (section *Fait récemment*, décisions techniques éventuelles et prochaine étape).
  - À chaque nouvelle décision technique, architecturale, IA, produit, UX ou de workflow, ajoute **systématiquement** une entrée `ADR-XXX` datée et argumentée dans `@docs/decisions.md` (contexte, options étudiées, décision, justification/mesures, conséquences).

---

## 5. Conventions Git & Nommage
- **Langue :** Code, variables, tables SQL et commits en **anglais** ; textes d'interface utilisateur (UI) et documentation projet en **français**.
- **Commits :** Format Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`). Exemple : `feat(agent): add local onnx inference loop at 3fps`.