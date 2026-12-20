# Feuille de route Architecture : Simulation IBM/ABM

**Contexte :** Modélisation dynamique de l'Aigle de Bonelli dans le massif des Alpilles.

**Principe directeur :** Séparation stricte entre le **moteur de simulation**, les **données environnementales** et les **comportements des espèces** (architecture modulaire). **Contrainte transverse :** règle ZÉRO HUMAIN (aucun dérangement anthropique).

## Jalon 1 : Spécification Conceptuelle (Protocole ODD) — ✅ Validé

Détails dans [[jalon_1_specifications_odd]].

Avant d'écrire la moindre ligne de code, figer les règles métier et le périmètre scientifique.

* **Définition des échelles :** Résolution spatiale et pas de temps ($\Delta t = 300\text{ s}$).
* **Inventaire des entités :** Variables d'état des agents (sexe, énergie, jabot, statut reproducteur) et de l'environnement (topographie, falaises, occupation du sol, aérologie).
* **Diagrammes de flux :** Cycle de vie et boucle de décision d'un pas de temps.
* **Critère de validation :** Document de spécification (protocole ODD) validé, sans ambiguïté sur les interactions agent-environnement.

## Jalon 2 : Architecture & Contrats d'Interface (Le « Squelette ») — ✅ Validé

Figer l'organisation du code et les règles de communication entre modules avant de coder la biologie ou le terrain.

* **Décisions techniques (ADR) :** Trancher les choix d'ingénierie et créer l'arborescence (`core/`, `agents/`, `environment/`, `io/`, `configs/`).
* **Contrats d'interface (`Protocol`) :** Définir les méthodes standardisées (`EnvironmentInterface`, `AgentProtocol`). Le moteur orchestre les tours sans dépendre des implémentations concrètes.
* **Gestionnaire de configuration :** Chargement et validation Pydantic des paramètres externes depuis les fichiers `YAML`.
* **Critère de validation :** Boucle à blanc fonctionnelle avec tests et linter au vert.

## Jalon 3 : MVP Simulation v1 (Moteur, Agent & Environnement Synthétique) — ✅ Validé

Détails dans [[jalon_3_mvp_simulation]].

Valider de bout en bout le moteur temporel et le module comportemental de l'Aigle de Bonelli sur un terrain synthétique contrôlé, avant d'introduire la complexité des données SIG réelles.

* **Environnement synthétique (`MockEnvironment`) :** Massif simplifié respectant `EnvironmentInterface` (crête, habitats ouverts/fermés, territoire voisin, météo avec coupure thermique Mistral $> 12{,}87\text{ m}\cdot\text{s}^{-1}$).
* **Module Aigle de Bonelli v1 (`agents/`) :** Sous-modèles biophysiques (énergétique, chasse, mouvement SSF Softmax, mémoire spatiale) et machine à états pilotée par `bonelli.yaml`.
* **Ordonnanceur & Export v1 :** `SimulationScheduler` multi-échelles et export `Parquet`/`CSV` avec métriques journalières alignées sur les cibles GPS.
* **Critère de validation :** Simulation viable et reproductible sur 30 jours, budget énergétique borné et cohérent, vol majoritairement plané.

## Jalon 4 : Environnement Réel des Alpilles & Simulation de Couple — 🔄 En cours

Détails dans [[jalon_4_environnement_alpilles]].

Remplacer `MockEnvironment` par les vraies couches physiques et SIG du massif des Alpilles derrière `EnvironmentInterface`, sans modifier `core/` ni `agents/`.

* **Couches SIG (`gis_loader.py`) :** Chargement des rasters réels des Alpilles en Lambert-93 (`EPSG:2154`) : MNT (altitude, pente, exposition), détectabilité $D_{\text{CLC}}$, perchoirs, nids et territoires voisins ($K_{95\%}$).
* **Aérologie & Trophique (`aerology.py`, `trophic.py`) :** Ascendances orographiques et thermiques réelles (coupure Mistral), série météo des Alpilles et rencontre de proies sur habitats réels.
* **Simulation de couple :** Exécution et visualisation d'un couple (mâle + femelle) sur les vraies Alpilles via `AlpillesEnvironment`.
* **Critère de validation :** Cartes de contrôle aérologiques validées (temps calme vs Mistral) et simulation fonctionnelle sur 30 jours d'un couple avec budget énergétique cohérent et utilisation réaliste du massif.

## Jalon 5 : Observabilité, Logs & Découplage I/O Avancé

Industrialiser l'enregistrement des résultats et le suivi d'événements pour des campagnes multi-runs et multi-annuelles.

* **Pattern Observateur (Event Bus) :** Le moteur émet des événements (`AgentMoved`, `PreyCaptured`, `ChickFledged`) sans savoir qui les écoute.
* **Exports analytiques avancés :** Enrichissement des sorties (`Parquet`, `GeoPackage` SIG pour QGIS) et journalisation structurée en mode « Headless » haute performance.
* **Visualisation déportée :** Scripts de rendu cartographique et tableaux de bord lisant uniquement les fichiers exportés.
* **Critère de validation :** Exécution en mode « Headless » rapide sur 1 an complet et génération directe de couches exploitables sous SIG.

## Jalon 6 : Vérification, Calibration & Validation (V&V)

S'assurer que le code reflète la réalité écologique observée sur le terrain.

* **Tests de robustesse & cas limites :** Vérification systématique des invariants biologiques et physiques (famine, tempêtes, saisons complètes).
* **Analyse de sensibilité :** Identifier les paramètres de `bonelli.yaml` et `alpilles.yaml` qui pilotent le plus les métriques émergentes.
* **Validation empirique :** Comparer les domaines vitaux ($K_{75\%}$, $K_{95\%}$), $\tau_{\text{flight}}$, $R_{\text{day}}$ et $St_{\text{day}}$ simulés aux données GPS historiques des Alpilles.
* **Critère de validation :** Les métriques émergentes correspondent aux ordres de grandeur observés sur le massif.

## Jalon 7 : Preuve de Modularité (Test d'Extensibilité)

Valider l'exigence architecturale principale avant d'aller plus loin.

* **Ajout d'une 2ème espèce :** Intégrer une espèce interagissante (proie dynamique ou concurrent comme l'Aigle royal) via un nouveau YAML et ses composants dédiés.
* **Ajout d'un 2ème environnement :** Charger un autre massif (ex. Luberon ou Gorges de l'Ardèche).
* **Critère de validation :** Aucune modification du code source de `core/` n'est nécessaire pour intégrer cette nouvelle espèce et ce nouveau territoire.