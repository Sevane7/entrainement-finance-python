"""Tests — exercice 09 : nettoyage de données de prix."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)
RAW_PATH = Path(__file__).parent / "data" / "raw_prices.csv"


def frame(rows):
    return pd.DataFrame(rows, columns=["timestamp", "ticker", "close"])


# --- to_paris_date -----------------------------------------------------------

def test_to_paris_date_mixed_zones():
    ts = pd.Series([
        "2023-03-01 17:35:00+01:00",   # Paris hiver
        "2023-07-03T15:35:00Z",        # UTC -> 17:35 Paris (été)
        "2023-03-01 16:00:00-05:00",   # New York -> 22:00 Paris
        "2023-03-02 06:00:00+09:00",   # piège : Tokyo, le 02 local = le 01 à Paris
        "2023-03-01T23:30:00Z",        # piège : le 01 en UTC = le 02 à Paris
    ])
    res = ex.to_paris_date(ts)
    expected = pd.to_datetime(["2023-03-01", "2023-07-03", "2023-03-01", "2023-03-01", "2023-03-02"])
    assert list(res) == list(expected)
    assert res.dt.tz is None


# --- clean_prices : petits cas construits à la main -------------------------

def test_ticker_normalisation_and_sorting():
    raw = frame([
        ["2023-01-04 17:35:00+01:00", " mc.pa ", 101.0],
        ["2023-01-03 17:35:00+01:00", "MC.PA", 100.0],
        ["2023-01-03 17:35:00+01:00", "AIR.PA", 50.0],
        ["2023-01-04 17:35:00+01:00", "air.pa", 51.0],
    ])
    wide, _ = ex.clean_prices(raw)
    assert list(wide.columns) == ["AIR.PA", "MC.PA"]
    assert list(wide.index) == list(pd.to_datetime(["2023-01-03", "2023-01-04"]))
    assert wide.loc["2023-01-04", "MC.PA"] == 101.0


def test_duplicates_keep_last_line_of_file():
    raw = frame([
        ["2023-01-03 17:35:00+01:00", "MC.PA", 103.0],   # erronée
        ["2023-01-02 17:35:00+01:00", "MC.PA", 100.0],
        ["2023-01-03T16:35:00Z", "MC.PA", 100.0],         # correction, même date à Paris
        ["2023-01-02 17:35:00+01:00", "MC.PA", 100.0],    # doublon exact
    ])
    wide, report = ex.clean_prices(raw)
    assert report["duplicates"] == 2
    assert wide["MC.PA"].tolist() == [100.0, 100.0]


def test_non_positive_and_missing():
    raw = frame([
        ["2023-01-02 17:35:00+01:00", "X", 10.0],
        ["2023-01-03 17:35:00+01:00", "X", 0.0],
        ["2023-01-04 17:35:00+01:00", "X", -10.0],
        ["2023-01-05 17:35:00+01:00", "X", np.nan],
        ["2023-01-06 17:35:00+01:00", "X", 11.0],
    ])
    wide, report = ex.clean_prices(raw, ffill_limit=1)
    assert report["non_positive"] == 2
    assert report["missing"] == 1
    # ffill limité à 1 : seul le 03 est rempli.
    np.testing.assert_array_equal(wide["X"].to_numpy(), [10.0, 10.0, np.nan, np.nan, 11.0])


def test_spike_removed_but_real_jump_kept():
    days = pd.bdate_range("2023-01-02", periods=8)
    prices = [100.0, 101.0, 1010.0, 102.0, 101.5, 75.0, 74.0, 74.5]
    #                         ^ pic (erreur de virgule)    ^ vrai décrochage, pas de retour
    raw = frame([[f"{d.date()} 17:35:00+01:00", "X", p] for d, p in zip(days, prices)])
    wide, report = ex.clean_prices(raw, spike_threshold=0.2, ffill_limit=0)
    assert report["spikes"] == 1
    assert np.isnan(wide["X"].iloc[2])
    assert wide["X"].iloc[5] == 75.0


def test_spike_neighbours_skip_missing_values():
    days = pd.bdate_range("2023-01-02", periods=6)
    prices = [100.0, np.nan, 10.0, np.nan, 99.0, 98.0]
    raw = frame([[f"{d.date()} 17:35:00+01:00", "X", p] for d, p in zip(days, prices)])
    _, report = ex.clean_prices(raw)
    assert report["spikes"] == 1


def test_no_forward_fill_across_tickers():
    # Piège : un ffill sur le format long recopierait le prix d'un autre titre.
    raw = frame([
        ["2023-01-02 17:35:00+01:00", "AAA", 10.0],
        ["2023-01-03 17:35:00+01:00", "AAA", 11.0],
        ["2023-01-03 16:00:00-05:00", "BBB", 50.0],
    ])
    wide, _ = ex.clean_prices(raw, ffill_limit=5)
    assert np.isnan(wide.loc["2023-01-02", "BBB"])


def test_does_not_mutate_input():
    raw = frame([["2023-01-02 17:35:00+01:00", " x ", -1.0]])
    copy = raw.copy()
    ex.clean_prices(raw)
    pd.testing.assert_frame_equal(raw, copy)


# --- clean_prices : fichier fourni -------------------------------------------

@pytest.fixture(scope="module")
def cleaned():
    raw = pd.read_csv(RAW_PATH)
    return raw, *ex.clean_prices(raw)


def test_file_report(cleaned):
    _, _, report = cleaned
    assert report == {"duplicates": 12, "missing": 15, "non_positive": 6, "spikes": 5}


def test_file_structure(cleaned):
    _, wide, _ = cleaned
    assert list(wide.columns) == ["AAPL", "AIR.PA", "MC.PA"]
    assert wide.index.is_monotonic_increasing and wide.index.is_unique
    assert wide.index.tz is None
    assert (wide.stack() > 0).all()
    # Jours fériés communs (Vendredi saint, Noël) : aucune ligne.
    assert pd.Timestamp("2023-04-07") not in wide.index
    assert pd.Timestamp("2023-12-25") not in wide.index
    # 260 jours ouvrés en 2023, moins les 2 fériés communs.
    assert len(wide) == 258


def test_file_holidays_filled_once(cleaned):
    _, wide, _ = cleaned
    # Lundi de Pâques : Euronext fermé, NYSE ouvert -> prix de la veille ouvrée pour AIR.PA.
    assert wide.loc["2023-04-10", "AIR.PA"] == wide.loc["2023-04-06", "AIR.PA"]
    # 4 juillet : NYSE fermé.
    assert wide.loc["2023-07-04", "AAPL"] == wide.loc["2023-07-03", "AAPL"]


def test_file_real_jump_preserved(cleaned):
    _, wide, _ = cleaned
    air = wide["AIR.PA"]
    ratio = air.loc["2023-07-20"] / air.loc["2023-07-19"]
    assert ratio < 0.8


def test_file_no_remaining_spikes(cleaned):
    _, wide, _ = cleaned
    lr = np.log(wide).diff().abs()
    assert (lr.stack() < 0.35).all()


def test_negative_ffill_limit_raises():
    with pytest.raises(ValueError):
        ex.clean_prices(frame([["2023-01-02 17:35:00+01:00", "X", 1.0]]), ffill_limit=-1)
