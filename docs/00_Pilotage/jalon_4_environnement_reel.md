---
type: jalon
projet: bonelli-ibm
jalon: 4
status: todo
branch: feat/jalon-4-alpilles-env
---
**Objectif global :** Remplacer `MockEnvironment` par les vraies couches physiques, SIG et aérologiques du massif des Alpilles (`AlpillesEnvironment`) derrière `EnvironmentInterface`, puis faire tourner une simulation fonctionnelle d'un individu et d'un couple d'Aigles de Bonelli sur le terrain réel, **sans modifier le moteur (`core/`) ni les équations de l'agent (`agents/`)**.

**Contrainte transverse :** Règle **ZÉRO HUMAIN** (aucune couche de dérangement, sentier, route ou bâti dans la prise de décision).

---

## Sous-étape 4.1 — Acquisition & Chargement SIG (`gis_loader.py`)

**Objectif :** Préparer les rasters géographiques réels des Alpilles (MNT, occupation du sol, nids naturels, territoires voisins) sur une grille commune en **Lambert-93 (`EPSG:2154`)** et implémenter leur chargement sécurisé via `rasterio`.

**Ce qu'il faut faire :**
- [ ] Rassembler et prétraiter les données SIG brutes des Alpilles dans `data/alpilles/` (emprise ~30–40 km × 20–30 km centrée sur le massif) : MNT (altitude, pente, exposition), Corine Land Cover converti en détectabilité $D_{\text{CLC}} \in [0, 1]$, disponibilité en perchoirs, et masques de territoires voisins ($K_{95\%}$).
- [ ] Implémenter `src/bonelli_ibm/environment/gis_loader.py` : chargement `rasterio`, vérification stricte de la projection (`EPSG:2154`), alignement des grilles/résolutions, conversion coordonnées $(x, y) \leftrightarrow (\text{row}, \text{col})$, gestion propre des valeurs `NoData` et des requêtes hors emprise.
- [ ] Compléter `configs/environments/alpilles.yaml` (chemins des rasters, emprise, table de correspondance CLC $\rightarrow D_{\text{CLC}}$, positions des nids).
- [ ] Écrire les tests unitaires dans `tests/test_gis_loader.py` (avec mini-rasters GeoTIFF synthétiques dans `tmp_path` pour garder la CI rapide et indépendante des gros fichiers).
- [ ] Générer une carte Plotly de contrôle (`scripts/plot_alpilles_env.py`) vérifiant l'alignement MNT, pentes, $D_{\text{CLC}}$ et nids.

**Livrables :**
* `src/bonelli_ibm/environment/gis_loader.py` implémenté.
* `configs/environments/alpilles.yaml` complété.
* `tests/test_gis_loader.py` passant au vert.
* Carte de contrôle SIG des Alpilles validée visuellement.

---

## Sous-étape 4.2 — Modèle Aérologique Réel & Météo (`aerology.py`)

**Objectif :** Calculer les ascendances orographiques et thermiques réelles sur le relief des Alpilles à partir de la pente/exposition du MNT et d'une chronique météorologique réaliste.

**Ce qu'il faut faire :**
- [ ] Implémenter `src/bonelli_ibm/environment/aerology.py` :
  - **Ascendance orographique ($w_{\text{oro}}$) :** calculée à partir du vecteur vent et de la normale locale du MNT (pente + exposition), avec gestion réaliste des versants au vent (ascendance) et sous le vent (rabattants / atténuation).
  - **Ascendance thermique ($w_{\text{th}}$) :** profil convectif trapézoïdal de couche de mélange (type Allen 2006, évitant l'écrasement à basse altitude), piloté par l'ensoleillement/heure solaire, modulé par l'occupation du sol si prévu dans l'ODD, et **coupure thermique stricte** sous Mistral $> 12{,}87\text{ m}\cdot\text{s}^{-1}$, pluie ou nuit.
- [ ] Intégrer le chargement d'une série météo horaire pour les Alpilles (données réelles Météo-France / Open-Meteo / ERA5 ou générateur climatique calibré sur Salon-de-Provence / Saint-Rémy : alternance temps calme, épisodes de Mistral et pluie).
- [ ] Écrire les tests unitaires dans `tests/test_aerology.py` (vents de face vs dos sur une crête, coupure Mistral $> 12{,}87\text{ m}\cdot\text{s}^{-1}$, profil nocturne nul, absence de `NaN`).
- [ ] Enrichir `scripts/plot_alpilles_env.py` pour afficher les cartes d'ascendance $w_{\text{uplift}}$ des Alpilles par **Temps calme (midi solaire)** vs **Mistral fort (N-NW, 15 m/s)**.

**Livrables :**
* `src/bonelli_ibm/environment/aerology.py` implémenté.
* `tests/test_aerology.py` passant au vert.
* Cartes Plotly d'aérologie des Alpilles (Temps calme vs Mistral) validées visuellement.

---

## Sous-étape 4.3 — Ressources Trophiques & Assemblage (`trophic.py` & `alpilles_env.py`)

**Objectif :** Implémenter la dynamique de rencontre des proies sur les habitats réels et assembler la classe `AlpillesEnvironment` conforme à `EnvironmentInterface`.

**Ce qu'il faut faire :**
- [ ] Implémenter `src/bonelli_ibm/environment/trophic.py` : calcul du taux de rencontre de proies à partir du $D_{\text{CLC}}$ local et tirage stochastique via le `rng` injecté (version v1 opérationnelle, avec les points d'extension prêts pour la phénologie/circadien v2).
- [ ] Implémenter `src/bonelli_ibm/environment/alpilles_env.py` (`AlpillesEnvironment`) en combinant `gis_loader`, `aerology` et `trophic` derrière les 5 méthodes exactes de `EnvironmentInterface` (`get_weather`, `get_aerology`, `get_cell_habitat`, `get_territorial_context`, `sample_prey_encounter`), avec gestion propre des bords de carte.
- [ ] Écrire les tests unitaires dans `tests/test_trophic.py` et `tests/test_alpilles_env.py` vérifiant le strict respect des types, unités (mètres, $\text{m}\cdot\text{s}^{-1}$, $[0, 1]$), bornes et reproductibilité.

**Livrables :**
* `src/bonelli_ibm/environment/trophic.py` et `src/bonelli_ibm/environment/alpilles_env.py` implémentés.
* `tests/test_trophic.py` et `tests/test_alpilles_env.py` passants.

---

## Sous-étape 4.4 — Simulation sur les Alpilles (Individu & Couple)

**Objectif :** Exécuter les premières simulations complètes sur le vrai massif des Alpilles (1 individu puis 1 couple mâle + femelle), exporter les métriques et vérifier la cohérence écologique et les performances.

**Ce qu'il faut faire :**
- [ ] Créer le script CLI `scripts/run_alpilles.py` permettant de lancer une simulation configurable (`--days`, `--seed`, `--mode single|pair`, `--phase`, `--output-dir`, `--csv`) sur `AlpillesEnvironment` et d'exporter les résultats via `exporter.py`.
- [ ] Créer le visualiseur Plotly `scripts/plot_alpilles_flight.py` superposant les trajectoires (mâle et femelle) sur le vrai fond de carte des Alpilles ($D_{\text{CLC}}$ / relief, nids, voisins) avec le bilan énergétique et les états FSM.
- [ ] Écrire un test d'intégration `tests/test_alpilles_integration.py` vérifiant : reproductibilité à `seed` identique, survie sur 14 jours, absence de `NaN`, utilisation effective de l'espace réel, et compatibilité multi-agents (couple mâle + femelle dans `SimulationScheduler`).
- [ ] Exécuter un run de contrôle de **30 jours** pour un **couple (mâle + femelle)** et analyser les métriques émergentes ($\tau_{\text{flight}}$, `soaring_ratio`, $R_{\text{day}}$, $St_{\text{day}}$, budget énergétique, temps CPU).

**Livrables :**
* `scripts/run_alpilles.py` et `scripts/plot_alpilles_flight.py` fonctionnels.
* `tests/test_alpilles_integration.py` passant au vert.
* Export `Parquet`/`CSV` et dashboard Plotly d'une simulation de 30 jours sur les Alpilles.

---

## Critères de validation du Jalon 4
- [ ] `ruff check src tests scripts` et `pytest -v` passent à 100 % au vert.
- [ ] **Preuve de découplage :** aucune modification nécessaire dans `src/bonelli_ibm/core/` pour passer de `MockEnvironment` à `AlpillesEnvironment`.
- [ ] Les cartes d'aérologie des Alpilles montrent clairement les ascendances orographiques sur les crêtes sous Mistral et les thermiques par temps calme.
- [ ] La simulation de 30 jours d'un couple sur les Alpilles produit un budget énergétique viable (`is_alive == True`), un vol majoritairement plané et une occupation réaliste des crêtes et milieux ouverts.
- [ ] Branche `feat/jalon-4-alpilles-env` fusionnée sur `main` avec `--no-ff`.