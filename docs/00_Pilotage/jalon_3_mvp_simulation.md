---
tags:
  - ibm
  - pilotage
  - jalon-3
  - mvp
  - simulation
type: milestone
status: todo
---

# Jalon 3 — Implémentation du MVP (Simulation v1)

> **Liens internes :** [[feuille_de_route_ibm]] | [[jalon_2_architecture_technique]] | [[ADR_03_Architecture_Logicielle_et_Perimetre_MVP]] | [[Interface_Requise_Environnement]]

## Objectif Global du Jalon

Donner vie au moteur de simulation en implémentant le **périmètre v1 (MVP vital)** défini dans [[ADR_03_Architecture_Logicielle_et_Perimetre_MVP]]. L'aigle doit pouvoir voler, gérer son budget énergétique, basculer entre vol et affût, chasser et dormir sur un **environnement synthétique (`MockEnvironment`)**, sans encore brancher les vrais fichiers SIG des Alpilles.

À l'issue de ce jalon, une simulation de plusieurs jours (puis d'une année test) doit tourner de bout en bout, être **100 % reproductible** via la `seed`, exporter ses trajectoires en `Parquet`/`CSV`, et passer des vérifications de cohérence biologique (*sanity checks*).

---

## Sous-étape 3.1 — Environnement Synthétique (`MockEnvironment`)

**Objectif :** Implémenter un terrain simplifié et entièrement contrôlé respectant [[Interface_Requise_Environnement]], permettant de tester tous les comportements de l'aigle sans dépendre de `rasterio` ni des rasters réels.

**Ce qu'il faut faire :**
- [x] Implémenter `MockEnvironment` (`src/bonelli_ibm/environment/mock_env.py`) avec un massif synthétique simple : un nid central, une zone de crête/falaise générant une ascendance orographique, des zones de chasse ouvertes ($D_{\text{CLC}} \ge 0.5$) et fermées ($D_{\text{CLC}} = 0$), des perchoirs et un territoire voisin.
- [x] Implémenter un cycle météo synthétique simple (lever/coucher du soleil, vent modéré avec épisodes de Mistral $> 12.87\text{ m}\cdot\text{s}^{-1}$ déclenchant la coupure thermique, épisodes de pluie).
- [x] Implémenter `sample_prey_encounter` en version v1 (processus de Poisson simple piloté par le RNG injecté, sans encore activer la phénologie dynamique ni les courbes circadiennes v2).
- [x] Écrire les tests unitaires vérifiant le respect strict des unités, bornes et types retournés par les 5 méthodes de `EnvironmentInterface`.

**Livrables :**
- `src/bonelli_ibm/environment/mock_env.py` implémenté.
- `tests/test_mock_env.py` passant au vert.

---

## Sous-étape 3.2 — Sous-Modèles Biophysiques v1 (Fonctions Pures)

**Objectif :** Coder et valider unitairement les équations vitales de l'agent ([[ODD_Agent_Sous_Modeles_Biophysiques]]) sous forme de fonctions mathématiques pures, indépendantes de la boucle de simulation.

**Ce qu'il faut faire :**
- [ ] **`energetics.py` :** Implémenter le calcul de la fraction de vol battu ($\alpha_{\text{flap}}$), la dépense énergétique sur $\Delta t = 5\text{ min}$ ($\Delta E_{\text{out}}$ selon `PERCHED`, `SOARING_GLIDING`, `FLAPPING`) et la digestion du jabot ($\Delta E_{\text{in}}$).
- [ ] **`foraging.py` :** Implémenter la résolution d'attaque en mode v1 (probabilité fixe `baseline_attack_success_prob = 0.282` lorsque `use_glmm_attack: false`, tout en laissant le branchement prêt pour la v2).
- [ ] **`movement.py` :** Implémenter le score d'attractivité $U(c')$ (avec la distance au nid impérativement **en kilomètres** et sans terme humain) ainsi que le tirage Softmax $P(c' \mid c)$ numériquement stable (soustraction du max avant `exp`).
- [ ] Écrire des tests unitaires ciblés couvrant les cas limites : vent fort/nul, jabot vide/plein, stabilité du Softmax pour de grandes distances, absence de valeurs `NaN`.

**Livrables :**
- `src/bonelli_ibm/agents/energetics.py`, `foraging.py`, `movement.py` implémentés.
- `tests/test_energetics.py`, `tests/test_foraging.py`, `tests/test_movement.py` passants.

---

## Sous-étape 3.3 — Machine à États, `RaptorAgent` et Ordonnanceur (`Scheduler`)

**Objectif :** Assembler le cycle de décision complet de l'oiseau ([[ODD_Agent_Cycle_Comportemental]]) et le faire avancer dans la boucle temporelle multi-échelle ([[ODD_Env_Dynamique_et_Planification]]).

**Ce qu'il faut faire :**
- [ ] **`state_machine.py` :** Implémenter toutes les transitions d'états (`ROOSTING`, `NEST_ATTENDANCE`, `TRANSIT_SOARING`, `FORAGING_SEARCH`, `HUNTING_ATTACK`, `FEEDING`, `TERRITORIAL_DEFENSE`), y compris la bascule vol $\leftrightarrow$ affût (`PERCHED`), l'abandon de spot infructueux et le retour systématique au dortoir à la nuit ou par tempête.
- [ ] **`raptor.py` :** Implémenter `RaptorAgent` (gestion des variables d'état, injection de `EnvironmentInterface`, `SpeciesConfig` et `rng`, méthode `step()`).
- [ ] **`scheduler.py` :** Implémenter `SimulationScheduler` orchestrant l'initialisation ($t=0$) et les boucles emboîtées ($24\text{ h}$, $1\text{ h}$, $5\text{ min}$) avec collecte de `AgentTelemetry`.
- [ ] Écrire des tests unitaires sur la machine à états (vérifier qu'aucun état ne peut bloquer l'aigle) et un test d'intégration sur 48 h simulées.

**Livrables :**
- `src/bonelli_ibm/agents/state_machine.py`, `raptor.py` et `src/bonelli_ibm/core/scheduler.py` implémentés.
- `tests/test_state_machine.py` et `tests/test_scheduler.py` passants.

---

## Sous-étape 3.4 — Export des Résultats, Exécution et Vérifications de Cohérence (*Sanity Checks*)

**Objectif :** Permettre de lancer facilement une simulation complète, sauvegarder les trajectoires et vérifier que le comportement émergent de l'aigle est physiquement et biologiquement crédible avant de passer aux vraies cartes au Jalon 4.

**Ce qu'il faut faire :**
- [ ] **`exporter.py` :** Implémenter l'export des trajectoires pas à pas (`Parquet` par défaut, `CSV` en option) et le calcul des métriques journalières agrégées ($\tau_{\text{flight}}$, $R_{\text{day}}$, $St_{\text{day}}$, bilan énergétique, captures) alignées sur [[Cibles_Validation_GPS]].
- [ ] Ajouter un point d'entrée simple d'exécution (ex : `src/bonelli_ibm/cli.py` ou script `scripts/run_mvp.py`) pour lancer une simulation paramétrable (durée en jours, `seed`, dossier de sortie `outputs/` ignoré par Git).
- [ ] Écrire une suite de tests d'intégration & *sanity checks* (`tests/test_mvp_integration.py`) vérifiant sur 7 à 30 jours simulés :
  1. **Reproductibilité stricte :** deux lancements avec la même `seed` produisent des résultats bit-à-bit identiques.
  2. **Rythme circadien :** l'aigle est en `ROOSTING` la nuit et actif le jour.
  3. **Viabilité énergétique :** sur un terrain synthétique équilibré, l'oiseau capture des proies et ne meurt pas de faim artificiellement.
  4. **Performance :** mesurer le temps d'exécution d'un mois simulé pour confirmer que le budget CPU sur 1 an ($105\,120$ pas) reste fluide.

**Livrables :**
- `src/bonelli_ibm/io/exporter.py` et point d'entrée d'exécution.
- `tests/test_mvp_integration.py` passant au vert.
- Premier jeu de résultats exporté et vérifié dans `outputs/`.

---

## Critères de Validation du Jalon 3

- [ ] Les 4 sous-étapes sont implémentées dans le strict respect de la règle **zéro humain**.
- [ ] `ruff check src tests` et l'ensemble de la suite `pytest` passent sans erreur ni avertissement.
- [ ] La reproductibilité stricte (même `seed` $\Rightarrow$ mêmes trajectoires) est prouvée par test automatique.
- [ ] Les *sanity checks* comportementaux et énergétiques sont validés sur plusieurs jours simulés.
- [ ] La branche `feat/jalon-3-mvp` est fusionnée sur `main` (`git merge --no-ff`).