# Entraînement Python : finance de marché

Exercices pour préparer les entretiens et tests techniques (stage trading, structuration, quant). Tout tourne en local, sans plateforme externe.

## Mode d'emploi
1. Installer l'environnement : `python3 -m venv .venv` (ou `python3 -m virtualenv .venv`), puis `source .venv/bin/activate` et `pip install -r requirements.txt`.
2. Ouvrir un dossier `exercice_NN_nom/`, lire `enonce.md` et chronométrer le temps cible.
3. Coder dans `exercice.py` : les signatures sont imposées, ne les renommez pas.
4. Vérifier depuis la racine avec `pytest exercice_NN_nom`, ou via l'onglet Testing de VS Code.
5. Cocher la case du tableau. Les corrigés sont dans `solutions/` : ne les ouvrez qu'après avoir fini.

> Vérification des corrigés (maintenance) : `SOLUTION=1 pytest` lance les tests sur `solutions/` au lieu des `exercice.py`.
>
> Données : les CSV de `data/` sont commités. `download_data.py` (yfinance) ou `make_data.py` (simulation, seed fixe) servent seulement à les régénérer ; les exercices et les tests ne font aucun appel réseau.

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
| 09 | [Nettoyage de données de prix](exercice_09_data_cleaning/enonce.md) | C. Pandas | ★★ | 45 min | [ ] |
| 10 | [`resample`, `rolling`, `groupby`](exercice_10_resample_rolling/enonce.md) | C. Pandas | ★★ | 35 min | [ ] |
| 11 | [`merge_asof` trades / cotations](exercice_11_merge_asof/enonce.md) | C. Pandas | ★★★ | 40 min | [ ] |
| 12 | [`pivot`, MultiIndex, `shift`](exercice_12_pivot_seasonality/enonce.md) | C. Pandas | ★★ | 40 min | [ ] |
| 13 | [Anniversaires, Monty Hall, ruine du joueur](exercice_13_classic_simulations/enonce.md) | D. Probabilités | ★★ | 45 min | [ ] |
| 14 | [Espérance, variance : exact vs simulation](exercice_14_expectation_variance/enonce.md) | D. Probabilités | ★★ | 45 min | [ ] |
| 15 | [Bootstrap du Sharpe ratio](exercice_15_bootstrap_sharpe/enonce.md) | D. Statistiques | ★★★ | 40 min | [ ] |
| 16 | [Tests d'hypothèse (t-test, Welch, KS)](exercice_16_hypothesis_tests/enonce.md) | D. Statistiques | ★★★ | 45 min | [ ] |
| 17 | [Estimation de π, convergence en 1/√N](exercice_17_monte_carlo_pi/enonce.md) | E. Monte Carlo | ★ | 30 min | [ ] |
| 18 | [Mouvement brownien géométrique](exercice_18_gbm_paths/enonce.md) | E. Monte Carlo | ★★ | 30 min | [ ] |
| 19 | [Option européenne MC + réduction de variance](exercice_19_mc_european/enonce.md) | E. Monte Carlo | ★★ | 40 min | [ ] |
| 20 | [Options asiatique et à barrière](exercice_20_asian_barrier/enonce.md) | E. Monte Carlo | ★★★ | 50 min | [ ] |
| 21 | [Black-Scholes : prix, grecques, parité](exercice_21_black_scholes/enonce.md) | F. Pricing | ★★ | 40 min | [ ] |
| 22 | [Volatilité implicite](exercice_22_implied_vol/enonce.md) | F. Pricing | ★★★ | 45 min | [ ] |
| 23 | [Arbre CRR européen et américain](exercice_23_crr_tree/enonce.md) | F. Pricing | ★★★ | 45 min | [ ] |
| 24 | [Convergence CRR → Black-Scholes](exercice_24_crr_convergence/enonce.md) | F. Pricing | ★★★ | 40 min | [ ] |
| 25 | [Delta-hedging simulé](exercice_25_delta_hedging/enonce.md) | F. Pricing | ★★★ | 50 min | [ ] |
| 26 | [Carnet d'ordres et moteur d'appariement](exercice_26_order_book/enonce.md) | G. Microstructure | ★★★ | 60 min | [ ] |
| 27 | [VWAP, TWAP, spread, déséquilibre](exercice_27_execution_benchmarks/enonce.md) | G. Microstructure | ★★ | 45 min | [ ] |
| 28 | [Métriques de performance](exercice_28_performance_metrics/enonce.md) | H. Backtest | ★★ | 40 min | [ ] |
| 29 | [VaR et Expected Shortfall](exercice_29_var_es/enonce.md) | H. Backtest | ★★★ | 50 min | [ ] |
| 30 | [Croisement de moyennes mobiles](exercice_30_ma_crossover/enonce.md) | H. Backtest | ★★ | 40 min | [ ] |
| 31 | [Coûts de transaction et turnover](exercice_31_transaction_costs/enonce.md) | H. Backtest | ★★★ | 45 min | [ ] |
| 32 | [Pairs trading, z-score](exercice_32_pairs_trading/enonce.md) | H. Backtest | ★★★ | 60 min | [ ] |
| 33 | [Ridge / Lasso avec `TimeSeriesSplit`](exercice_33_ridge_lasso/enonce.md) | I. scikit-learn | ★★ | 45 min | [ ] |
| 34 | [Classification de direction, Pipeline](exercice_34_direction_classifier/enonce.md) | I. scikit-learn | ★★ | 45 min | [ ] |
| 35 | [PCA sur la courbe des taux](exercice_35_pca_yield_curve/enonce.md) | I. scikit-learn | ★★ | 40 min | [ ] |
