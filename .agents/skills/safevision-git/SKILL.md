---
name: safevision-git
description: >-
  Manage Git workflows for the SafeVision monorepo: branching per User Story,
  enforcing English Conventional Commits with monorepo scopes, running local
  Privacy-by-Design and secret pre-commit checks, syncing with main, and
  preparing pull requests. Use this skill whenever creating branches, staging,
  committing, rebasing, pushing, tagging, or reviewing Git history in SafeVision.
---

# SafeVision — Skill de Gestion Git

Ce skill définit la procédure Git officielle du monorepo **SafeVision** (`apps/agent`, `apps/api`, `apps/web`, `infra`, `docs`), alignée sur `GEMINI.md` (conventions, RGPD/Privacy by Design, sécurité OWASP/ANSSI et mémoire projet).

---

## 1. Stratégie de branches

- **`main`** : branche stable, toujours déployable et vérifiée (tests + linter verts). Ne jamais commiter directement sur `main` en cours de sprint (hors initialisation ou demande explicite).
- **Branches de travail** (créées depuis `main` à jour, en **anglais** et en minuscules kebab-case) :
  - User Story / fonctionnalité : `feat/us-<id>-<short-slug>` (ex. `feat/us-1.1.1-local-onnx-capture`)
  - Correction de bug : `fix/<short-slug>` (ex. `fix/overlay-fullscreen-focus`)
  - Documentation : `docs/<short-slug>` (ex. `docs/update-api-contracts`)
  - Refactoring : `refactor/<short-slug>`
  - Maintenance / outillage / CI : `chore/<short-slug>`

### Démarrer une nouvelle tâche / User Story
```bash
git checkout main
git status
# Si un remote origin existe : git pull --ff-only origin main
git checkout -b feat/us-1.1.1-local-onnx-capture
```

---

## 2. Convention de Commits (Strict)

Tous les messages de commit doivent être rédigés en **anglais** au format **Conventional Commits** :

```text
<type>(<scope>): <imperative summary>
```

### Types autorisés
| Type | Usage |
| :--- | :--- |
| `feat` | Nouvelle fonctionnalité ou User Story |
| `fix` | Correction d'un bug |
| `docs` | Documentation (`docs/`, `README.md`, `GEMINI.md`) |
| `refactor` | Refactoring sans changement de comportement |
| `test` | Ajout ou modification de tests |
| `perf` | Optimisation CPU/RAM/FPS/latence |
| `chore` | Outillage, configuration, maintenance |
| `ci` | Pipelines GitHub Actions / GitLab CI |
| `build` | Packaging (`.exe`, `.dmg`, Docker, dépendances) |
| `style` | Formatage pur (linter/prettier/ruff) |

### Scopes autorisés (monorepo)
- `agent` (`apps/agent`)
- `api` (`apps/api`)
- `web` (`apps/web`)
- `infra` (`infra/`)
- `docs` (`docs/`, `GEMINI.md`)
- `git` (`.gitignore`, skill Git, hooks)
- `ci` (pipelines CI/CD)
- `deps` (mises à jour de dépendances)

### Règles de rédaction
- En-tête **≤ 72 caractères**, verbe à l'impératif présent en minuscule, sans point final.
- Exemples valides :
  - `feat(agent): add local onnx inference loop at 3fps`
  - `fix(api): hash parent pin with argon2 before persistence`
  - `docs(docs): update sprint 1 progress after us 1.1.1`
  - `chore(infra): add postgresql service to docker compose`

---

## 3. Procédure obligatoire avant tout commit

Suivre ces étapes dans l'ordre avant d'exécuter `git commit` :

1. **Vérifier le périmètre (User Story en cours)** :
   ```bash
   git status -sb
   git diff --stat
   ```
   Ne jamais inclure de modifications hors périmètre ni de fichiers temporaires.

2. **Exécuter les vérifications qualité du module touché** :
   - Lancer les tests unitaires et le linter du ou des sous-projets modifiés (`apps/agent`, `apps/api`, `apps/web`) dès qu'ils existent.

3. **Stager les fichiers de façon ciblée** :
   Privilégier `git add <chemins précis>` plutôt que `git add -A` pour éviter d'embarquer des fichiers non désirés.

4. **Lancer le script de contrôle pré-commit SafeVision** :
   Exécuter [pre_commit_check.sh](./scripts/pre_commit_check.sh) en lui passant le message de commit envisagé :
   ```bash
   ./.agents/skills/safevision-git/scripts/pre_commit_check.sh "feat(agent): add local onnx inference loop at 3fps"
   ```
   Ce script vérifie automatiquement :
   - **Sécurité (OWASP/ANSSI)** : aucun fichier `.env`, clé privée, ni secret potentiel (Stripe `sk_live_`/`sk_test_`, JWT, AWS) dans le diff stagé.
   - **Privacy by Design (RGPD)** : aucune capture d'écran, vidéo ou donnée visuelle brute stagée.
   - **Poids du dépôt** : aucun modèle IA lourd (`.onnx`, `.tflite`, `.pt`) ni fichier > 5 Mo.
   - **Format du commit** : conformité stricte Conventional Commits + scope SafeVision.

5. **Mémoire projet (`docs/progress.md` & `docs/decisions.md`)** :
   - À la fin d'une tâche ou d'une US validée, vérifier que `docs/progress.md` est mis à jour (section *Fait récemment*, décisions techniques, prochaine étape) avant le commit final de la branche.
   - Si une décision technique, architecturale, IA, produit, UX ou de workflow a été prise, vérifier qu'une nouvelle entrée `ADR-XXX` a bien été ajoutée dans `docs/decisions.md`.

6. **Créer le commit** :
   ```bash
   git commit -m "feat(agent): add local onnx inference loop at 3fps"
   ```

---

## 4. Synchronisation, Pull Requests & Releases

### Mettre à jour sa branche par rapport à `main`
```bash
git fetch origin
git rebase origin/main
```
En cas de conflit, résoudre fichier par fichier, vérifier les tests, puis `git rebase --continue`.

### Préparer une Pull Request (PR)
Avant d'ouvrir ou de proposer une PR :
1. Vérifier la propreté de l'historique : `git log --oneline main..HEAD`.
2. Vérifier que les tests + linters passent sur le dernier commit.
3. Rédiger la description de la PR (en français) avec :
   - Référence User Story / carte Trello (`SAFEVISION`).
   - Résumé des changements par module (`agent`, `api`, `web`, `infra`).
   - Validation des invariants (`Privacy by Design`, `< 5% CPU`, sécurité).
   - Commandes de test exécutées.

### Tags & Versions (SemVer)
- Format : `vMAJOR.MINOR.PATCH` (ex. `v0.1.0` pour fin de Sprint 1).
- Créer un tag annoté sur `main` uniquement après validation utilisateur :
  ```bash
  git tag -a v0.1.0 -m "Sprint 1: Core Shield MVP"
  ```

---

## 5. Garde-fous (Actions interdites sans accord explicite)

Ne **jamais** exécuter sans confirmation explicite de l'utilisateur :
- `git push --force` ou `git push --force-with-lease` sur `main` (ou sur une branche partagée).
- `git reset --hard`, `git checkout -- .`, `git clean -fd` (perte de travail local non commité).
- `git commit --no-verify` (contournement des hooks de sécurité).
- `git branch -D` sur une branche non fusionnée.
- Toute publication (`git push`) vers un dépôt distant non demandé par l'utilisateur.
