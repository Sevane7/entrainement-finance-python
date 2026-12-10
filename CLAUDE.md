# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Banque d'exercices Python pour préparer les entretiens techniques en finance de marché (trading, structuration, quant). Le programme compte 35 exercices, rendus par lots de 8 ; la liste complète, avec thèmes et niveaux, est dans `README.md`. Le `CLAUDE.md` du dossier parent `ClaudeCode/` concerne un autre projet (Market Dashboard en Streamlit) : ses conventions ne s'appliquent pas ici.

## Commandes
- Environnement : `python3 -m virtualenv .venv && .venv/bin/pip install -r requirements.txt`. Sur cette machine WSL, `python3 -m venv` échoue faute de `ensurepip`.
- Un exercice : `.venv/bin/pytest exercice_NN_nom`, lancé depuis la racine.
- Un seul test : `.venv/bin/pytest exercice_NN_nom/test_exercice.py::test_name`.
- Les tests contre les corrigés : `SOLUTION=1 .venv/bin/pytest`.

## Architecture
- Chaque dossier `exercice_NN_nom/` contient `enonce.md`, `exercice.py` (le squelette) et `test_exercice.py`. Un dossier `data/` s'y ajoute seulement si l'exercice en a besoin, avec les CSV commités et un `make_data.py` (seed fixe) ou un `download_data.py` (yfinance).
- Les corrigés sont dans `solutions/exercice_NN_nom.py`, jamais dans le dossier de l'exercice. Le nom du fichier doit être **exactement** le nom du dossier.
- `_loader.py` : comme chaque dossier a son `exercice.py`, les tests n'importent jamais `exercice` directement. Ils commencent par `from _loader import load_exercise` puis `ex = load_exercise(__file__)`, et appellent `ex.func(...)`. Avec `SOLUTION=1`, le loader charge `solutions/<nom_du_dossier>.py` à la place.
- Exercices qui dépendent d'un exercice précédent (22 et 24 utilisent Black-Scholes et CRR) : les fonctions nécessaires sont **fournies déjà codées** dans `exercice.py`, sous un bandeau « Fourni : ne pas modifier », pour que chaque dossier reste autonome.
- `pytest.ini` : `--import-mode=importlib` (plusieurs fichiers s'appellent `test_exercice.py`), `pythonpath = .` (pour importer `_loader`), et `solutions`, `data`, `.venv` sont exclus de la collecte.

## Règles pour écrire un exercice
- Ordre de travail : la solution de référence, puis les tests, puis le squelette.
- **Squelette** : signatures avec type hints et docstring, corps `raise NotImplementedError`, aucune trace de solution.
- **Tests** : déterministes (`np.random.default_rng(seed)` ou `random.Random(seed)`), avec les cas limites (vide, NaN, un seul élément, valeurs extrêmes) et des tolérances explicites (`pytest.approx`, `np.testing.assert_allclose`).
  - Chaque test doit **appeler une fonction de l'exercice avant toute autre assertion**, pour échouer sur le squelette. C'est indispensable pour les contrôles statiques (AST anti-boucle, module interdit). Une fonction **fournie** (bandeau « Fourni », par ex. `load_csv`) ne compte pas : elle marche aussi sur le squelette.
  - Les interdictions (`bisect`, `np.cov`, boucles…) se vérifient sur l'AST (`ast.Attribute`, `ast.For`, etc.), pas par recherche de texte : une docstring qui mentionne `np.cov` ferait échouer à tort.
  - `NotImplementedError` hérite de `RuntimeError` : un test qui attend une `RuntimeError` (ou qui l'attrape) doit vérifier explicitement que ce n'est pas une `NotImplementedError`, sinon il passe sur le squelette.
  - Pour les tests statistiques (Monte Carlo, bootstrap) : vérifier la marge de la tolérance sur plusieurs seeds avant de la figer, et choisir des paramètres où une implémentation fausse plausible échoue nettement.
  - Les valeurs citées en exemple dans `enonce.md` sont recalculées avec la solution de référence avant de rendre le lot.
- **`enonce.md`** en français, sections dans cet ordre : Niveau et Temps cible, Contexte finance (2 à 3 lignes), Consigne avec signatures exactes, Contraintes (bibliothèques, complexité, tolérances), Exemples, Pistes de réflexion. Les pistes ne donnent jamais la solution. Chaque énoncé ressemble à un vrai test de banque et cache un piège ou un cas limite, que les tests vérifient.
- Noms de fonctions en anglais ; énoncés et commentaires en français.
- **Données** : aucun appel réseau dans `exercice.py` ni dans les tests, qui lisent uniquement des CSV de `data/`. Si yfinance échoue, générer un jeu simulé réaliste et le signaler dans `enonce.md`. Pour les exercices de nettoyage, injecter volontairement des défauts : NaN, doublons, outliers, dates non triées, fuseaux horaires mélangés, prix négatifs, jours fériés manquants. `data/` ne doit pas être ignoré par git.
- Une fois l'exercice créé, compléter sa ligne dans le tableau du `README.md` : lien, niveau, temps.

## Vérification avant de rendre un lot
1. `SOLUTION=1 .venv/bin/pytest` : tout passe.
2. `.venv/bin/pytest` : tout échoue, et uniquement à cause de `NotImplementedError`. Pour le contrôler, exporter avec `--junitxml` et vérifier que chaque `<failure>` mentionne `NotImplementedError`.
3. Les fichiers de données existent et se chargent.
4. Montrer la sortie de pytest, résumer le lot, puis attendre le « continue » de l'utilisateur avant le lot suivant.
