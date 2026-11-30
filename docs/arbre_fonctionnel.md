# Arbre Fonctionnel — SafeVision

Ce document représente la décomposition fonctionnelle complète du projet **SafeVision** (Epics, Features et User Stories). Il sert de référence visuelle et structurelle pour l'agent IA afin de situer chaque tâche dans le périmètre global du produit.

```mermaid
graph LR
    %% Noeud Racine
    Root["SafeVision (Système Global)"]

    %% Niveau 1 : Les 5 Epics
    Epic1["1. Agent Protection IA"]
    Epic2["2. Médiation Pédagogique"]
    Epic3["3. Tableau de Bord Parent"]
    Epic4["4. Mode Adulte (SafeRecovery)"]
    Epic5["5. Infrastructure & Onboarding"]

    Root --> Epic1
    Root --> Epic2
    Root --> Epic3
    Root --> Epic4
    Root --> Epic5

    %% Niveau 2 & 3 : EPIC 1
    Epic1 --> F1_1["1.1 Analyse visuelle"]
    F1_1 --> U1_1_1["1.1.1 US: Inférence locale (ONNX)"]
    F1_1 --> U1_1_2["1.1.2 US: Catégorisation contenu"]

    Epic1 --> F1_2["1.2 Floutage"]
    F1_2 --> U1_2_1["1.2.1 US: Overlay instantané (0 ms)"]
    F1_2 --> U1_2_2["1.2.2 US: Blocage du son"]

    Epic1 --> F1_3["1.3 Éco-gestion"]
    F1_3 --> U1_3_1["1.3.1 US: Suspension IA si veille"]

    %% Niveau 2 & 3 : EPIC 2
    Epic2 --> F2_1["2.1 Sas d'interruption"]
    F2_1 --> U2_1_1["2.1.1 US: Modale de pause"]
    F2_1 --> U2_1_2["2.1.2 US: Exercice respiration"]

    Epic2 --> F2_2["2.2 Rituels de Quiz"]
    F2_2 --> U2_2_1["2.2.1 US: Quiz d'ouverture"]
    F2_2 --> U2_2_2["2.2.2 US: Quiz de sortie"]

    Epic2 --> F2_3["2.3 Déblocage"]
    F2_3 --> U2_3_1["2.3.1 US: Code PIN (Faux positif)"]

    %% Niveau 2 & 3 : EPIC 3
    Epic3 --> F3_1["3.1 Gestion profils"]
    F3_1 --> U3_1_1["3.1.1 US: Création profil enfant"]
    F3_1 --> U3_1_2["3.1.2 US: PIN Maître administrateur"]

    Epic3 --> F3_2["3.2 Historique Privacy"]
    F3_2 --> U3_2_1["3.2.1 US: Stats temps d'écran"]
    F3_2 --> U3_2_2["3.2.2 US: Journal sans capture"]

    Epic3 --> F3_3["3.3 Config quiz"]
    F3_3 --> U3_3_1["3.3.1 US: Choix des thématiques"]

    %% Niveau 2 & 3 : EPIC 4
    Epic4 --> F4_1["4.1 Temporisation"]
    F4_1 --> U4_1_1["4.1.1 US: Minuterie anti-impulsion"]

    Epic4 --> F4_2["4.2 Auto-régulation"]
    F4_2 --> U4_2_1["4.2.1 US: Cohérence cardiaque"]

    Epic4 --> F4_3["4.3 Rapports"]
    F4_3 --> U4_3_1["4.3.1 US: Bilan de sevrage"]

    %% Niveau 2 & 3 : EPIC 5
    Epic5 --> F5_1["5.1 Multi-devices"]
    F5_1 --> U5_1_1["5.1.1 US: Agent PC & Mac"]
    F5_1 --> U5_1_2["5.1.2 US: Web TV & Scan QR"]

    Epic5 --> F5_2["5.2 Abonnements (SaaS)"]
    F5_2 --> U5_2_1["5.2.1 US: Paiement Stripe"]

    Epic5 --> F5_3["5.3 Mises à jour"]
    F5_3 --> U5_3_1["5.3.1 US: Maj OTA (Modèles IA)"]
```