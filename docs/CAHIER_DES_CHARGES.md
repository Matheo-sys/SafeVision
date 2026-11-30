# **CAHIER DES CHARGES \- PROJET SAFEVISION**

**Date :** Novembre 2026

**Auteur :** SafeVision

**Nature du document :** Spécifications fonctionnelles, techniques et stratégiques

## **1\. PRÉSENTATION DU PROJET**

### **1.1 Contexte et Problématique**

Les filtres parentaux actuels sont obsolètes face aux nouveaux usages numériques. Ils opèrent par blocage d'URL ou surveillance intrusive, mais s'avèrent aveugles face aux contenus streamés dans les jeux 3D (ex: Roblox) ou sur les Smart TV. Conséquences :

* **76 % des mineurs sont exposés** à des contenus choquants.  
* Des conflits familiaux récurrents (le « drame de 18h30 ») lors de la coupure brutale des écrans.

### **1.2 Vision et Objectifs**

**SafeVision** est un bouclier éducatif intelligent qui remplace la surveillance punitive par la médiation bienveillante.

* **Objectif Principal :** Flouter instantanément les images inappropriées en local (Edge Computing) et transformer l'arrêt de l'écran en rituel d'apprentissage apaisé (sas de déconnexion).  
* **Objectifs d'Impact :** Triple impact positif (Économique, Carbone, Social) validé par une éco-conception stricte et le respect absolu de la vie privée.

## **2\. PUBLICS CIBLES (PERSONAS)**

1. **La Famille (Cible Cœur) :** Parents d'enfants/pré-ados (7-14 ans) cherchant à protéger sans espionner et à réduire les conflits liés au temps d'écran.  
2. **L'Enfant (Utilisateur Final) :** Joueur sur PC/Mac ou téléspectateur sur Smart TV, bénéficiant d'une UI déculpabilisante.  
3. **L'Adulte (SafeRecovery) :** Utilisateur cherchant un outil d'auto-régulation numérique (sevrage de contenus sensibles, réduction du temps d'écran).  
4. **Institutions (B2B) :** Écoles et médiathèques équipées de parcs informatiques.

## 

## **3\. PÉRIMÈTRE FONCTIONNEL**

Le développement s'articule autour de 5 Epics majeurs (détaillés dans le backlog Trello) :

* **EPIC 1 : Agent de Protection IA (Core)**  
  * Capture vidéo optimisée (2-4 fps).  
  * Inférence locale via modèles ONNX/TFLite (détection de violence, nudité).  
  * Application d'un filtre de floutage dynamique en 0 ms.  
  * Mode Éco-veille (suspension de l'analyse si écran inactif).  
* **EPIC 2 : Médiation Pédagogique (UI Enfant)**  
  * Modale d'interruption douce (« Faisons une pause ») avec cohérence cardiaque.  
  * Quiz d'ouverture de session pour valider l'accès.  
  * Sas de fermeture (quiz de fin) pour une transition cognitive apaisée.  
  * Déblocage parental exceptionnel (Code PIN).  
* **EPIC 3 : Dashboard Web (Espace Parent)**  
  * Gestion multi-profils (adaptation automatique de l'IA selon l'âge).  
  * Historique *Privacy-Friendly* (stats de temps, logs d'incidents sans images).  
  * Configuration des thématiques éducatives (cybersécurité, culture G).  
* **EPIC 4 : Mode Adulte (SafeRecovery)**  
  * Temporisation anti-impulsion (minuteur de réflexion).  
  * Modules psycho-éducatifs.  
  * Tableau de bord de sevrage (hygiène numérique).  
* **EPIC 5 : Infrastructure et Monétisation**  
  * Installeurs Desktop (Windows, macOS) et Web App TV.  
  * Synchronisation des appareils via QR Code.  
  * Système d'abonnement Freemium/SaaS via Stripe.  
  * Mises à jour silencieuses (OTA) des modèles IA et quiz.

## **4\. CONTRAINTES TECHNIQUES ET ARCHITECTURE**

### **4.1 Choix Technologiques (Stack CDA)**

* **Frontend Web / Dashboard :** React.js (pour la réactivité et la portabilité Web TV).  
* **Agent Desktop (Heavy Client) :** Python (PyQt/Tkinter) pour la légèreté, l'accès bas niveau à l'écran et les performances d'inférence.  
* **Backend API :** Python (FastAPI).  
* **Base de données :** PostgreSQL (données relationnelles : comptes, abonnements).  
* **Modèles IA :** TensorFlow Lite (TFLite) ou ONNX pour une exécution CPU/GPU locale hautement optimisée. (**se renseigner et comparer**)   
* **DevOps & CI/CD :** Docker, GitLab CI / GitHub Actions pour le déploiement continu.

### **4.2 Exigences Strictes (Les "Non-Négociables")**

1. **Privacy by Design (RGPD) :** L'analyse des images s'effectue à 100% sur la machine locale. **Aucun flux vidéo ni capture d'écran ne doit transiter vers un serveur distant.**  
2. **Éco-conception (Numérique Responsable) :** L'agent doit consommer moins de 5% de CPU en tâche de fond. Le trafic réseau se limite à des échanges JSON légers (configurations, logs texte).  
3. **Sécurité :** Chiffrement des flux API (TLS/HTTPS), sécurisation des mots de passe (Bcrypt), prévention des injections SQL/XSS (standards OWASP).

## **5\. MODÈLE ÉCONOMIQUE & RENTABILITÉ**

L'offre commerciale SaaS s'articule ainsi :

* **Basique (0 €/mois) :** Floutage d'urgence, 1 profil, 1 quiz/jour. Levier d'acquisition.  
* **Family (5,99 €/mois ou 49,99 €/an) :** Jusqu'à 3 appareils, sas complet, dashboard.  
* **Premium (9,99 €/mois ou 89,99 €/an) :** Illimité, personnalisation avancée, module SafeRecovery.

*Objectif cible An 1 (Base 100 clients) :* \~4 600 € de CA pour \~2 700 € de coûts, prouvant la scalabilité de l'architecture locale (Edge Computing).

## **6\. PLANNING DE DÉVELOPPEMENT (Roadmap 6 Mois \- SNEE)**

* **T1 : Sprint "Core Shield"**  
  * Développement de l'agent Desktop (capture et intégration IA locale).  
  * Mise en place de l'overlay de floutage.  
  * *Livrable :* MVP fonctionnel en local sur 1 poste. Tests avec 10 familles.  
* **T2 : Sprint "Médiation & Dashboard"**  
  * Développement du sas de quiz et de la modale d'apaisement.  
  * Création de l'API Backend et du Dashboard Web Parent.  
  * *Livrable :* Système interconnecté (Client lourd \+ Espace Web).  
* **T3 : Sprint "Déploiement TV & Bêta"**  
  * Adaptation de l'interface pour Smart TV / Web TV.  
  * Intégration du système de paiement Stripe.  
  * *Livrable :* Lancement de la Bêta fermée pour les 50 familles pionnières.  
* **T4 : Sprint "Conformité & Industrialisation"**  
  * Audits de sécurité, optimisation des performances (baisse CPU).  
  * Dépôt de marque à l'INPI et validation CGU/RGPD avec partenaires légaux.  
  * *Livrable :* V1 de production prête pour commercialisation à grande échelle.

