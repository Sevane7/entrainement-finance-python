# Entraînement Python : finance de marché

Exercices pour préparer les entretiens et tests techniques (stage trading, structuration, quant). Tout tourne en local, sans plateforme externe.

## Mode d'emploi
1. Installer l'environnement : `python3 -m venv .venv` (ou `python3 -m virtualenv .venv`), puis `source .venv/bin/activate` et `pip install -r requirements.txt`.
2. Ouvrir un dossier `exercice_NN_nom/`, lire `enonce.md` et chronométrer le temps cible.
3. Coder dans `exercice.py` : les signatures sont imposées, ne les renommez pas.
4. Vérifier depuis la racine avec `pytest exercice_NN_nom`, ou via l'onglet Testing de VS Code.
5. Cocher la case du tableau. Les corrigés sont dans `solutions/` : ne les ouvrez qu'après avoir fini.

> Vérification des corrigés (maintenance) : `SOLUTION=1 pytest` lance les tests sur `solutions/` au lieu des `exercice.py`.

## Index

| N° | Exercice | Thème | Niveau | Temps | Fait |
|---:|---|---|:-:|--:|:-:|
| 01 | [Fibonacci et complexité](exercice_01_fibonacci/enonce.md) | A. Python & algorithmes | ★ | 25 min | [ ] |
| 02 | [Dictionnaires et collections](exercice_02_collections/enonce.md) | A. Python & algorithmes | ★ | 30 min | [ ] |
| 03 | [Moyenne et médiane mobiles](exercice_03_rolling_window/enonce.md) | A. Python & algorithmes | ★★ | 35 min | [ ] |
| 04 | [Piles et files : parenthèses, stock span](exercice_04_stacks_queues/enonce.md) | A. Python & algorithmes | ★★ | 40 min | [ ] |
| 05 | [Tri et recherche dichotomique](exercice_05_binary_search/enonce.md) | A. Python & algorithmes | ★★ | 35 min | [ ] |
| 06 | [Vectorisation : rendements, corrélation](exercice_06_numpy_vectorization/enonce.md) | B. NumPy | ★★ | 30 min | [ ] |
| 07 | [Broadcasting et indexation avancée](exercice_07_broadcasting/enonce.md) | B. NumPy | ★★ | 35 min | [ ] |
| 08 | [Covariance, Cholesky, OLS](exercice_08_linear_algebra/enonce.md) | B. NumPy | ★★★ | 45 min | [ ] |
| 09 | Nettoyage de données de prix | C. Pandas | | | [ ] |
| 10 | `resample`, `rolling`, `groupby` | C. Pandas | | | [ ] |
| 11 | `merge_asof` trades / cotations | C. Pandas | | | [ ] |
| 12 | `pivot`, MultiIndex, `shift` | C. Pandas | | | [ ] |
| 13 | Anniversaires, Monty Hall, ruine du joueur | D. Probabilités | | | [ ] |
| 14 | Espérance, variance : exact vs simulation | D. Probabilités | | | [ ] |
| 15 | Bootstrap du Sharpe ratio | D. Statistiques | | | [ ] |
| 16 | Tests d'hypothèse (t-test, KS) | D. Statistiques | | | [ ] |
| 17 | Estimation de π, convergence en 1/√N | E. Monte Carlo | | | [ ] |
| 18 | Mouvement brownien géométrique | E. Monte Carlo | | | [ ] |
| 19 | Option européenne MC + réduction de variance | E. Monte Carlo | | | [ ] |
| 20 | Options asiatique et à barrière | E. Monte Carlo | | | [ ] |
| 21 | Black-Scholes : prix, grecques, parité | F. Pricing | | | [ ] |
| 22 | Volatilité implicite | F. Pricing | | | [ ] |
| 23 | Arbre CRR européen et américain | F. Pricing | | | [ ] |
| 24 | Convergence CRR → Black-Scholes | F. Pricing | | | [ ] |
| 25 | Delta-hedging simulé | F. Pricing | | | [ ] |
| 26 | Carnet d'ordres et moteur d'appariement | G. Microstructure | | | [ ] |
| 27 | VWAP, TWAP, spread, déséquilibre | G. Microstructure | | | [ ] |
| 28 | Métriques de performance | H. Backtest | | | [ ] |
| 29 | VaR et Expected Shortfall | H. Backtest | | | [ ] |
| 30 | Croisement de moyennes mobiles | H. Backtest | | | [ ] |
| 31 | Coûts de transaction et turnover | H. Backtest | | | [ ] |
| 32 | Pairs trading, z-score | H. Backtest | | | [ ] |
| 33 | Ridge / Lasso avec `TimeSeriesSplit` | I. scikit-learn | | | [ ] |
| 34 | Classification de direction, Pipeline | I. scikit-learn | | | [ ] |
| 35 | PCA sur rendements / courbe de taux | I. scikit-learn | | | [ ] |
