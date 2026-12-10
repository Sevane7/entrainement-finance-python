"""Tests — exercice 26 : carnet d'ordres et moteur d'appariement."""
import random
import time

import pytest

from _loader import load_exercise

ex = load_exercise(__file__)


def as_tuples(trades):
    return [(t.buy_id, t.sell_id, pytest.approx(t.price), t.qty) for t in trades]


def book_with_asks():
    b = ex.OrderBook(tick_size=0.01)
    assert b.submit_limit("s1", "sell", 100.02, 50) == []
    assert b.submit_limit("s2", "sell", 100.01, 30) == []
    assert b.submit_limit("s3", "sell", 100.01, 20) == []
    return b


def test_empty_book():
    b = ex.OrderBook()
    assert b.best_bid() is None and b.best_ask() is None
    assert b.depth("buy") == [] and b.depth("sell") == []
    assert b.submit_market("m1", "buy", 10) == []


def test_resting_orders_and_depth():
    b = book_with_asks()
    assert b.best_ask() == pytest.approx(100.01)
    assert b.best_bid() is None
    assert b.depth("sell") == [(pytest.approx(100.01), 50), (pytest.approx(100.02), 50)]
    b.submit_limit("b1", "buy", 99.98, 10)
    b.submit_limit("b2", "buy", 99.99, 5)
    assert b.depth("buy", levels=1) == [(pytest.approx(99.99), 5)]


def test_time_priority_at_same_price():
    b = book_with_asks()
    trades = b.submit_limit("b1", "buy", 100.01, 40)
    assert [t.sell_id for t in trades] == ["s2", "s3"]
    assert [t.qty for t in trades] == [30, 10]
    assert b.open_quantity("s3") == 10
    assert b.open_quantity("s2") == 0


def test_aggressive_limit_walks_the_book_at_resting_prices():
    # Piège : on exécute au prix de l'ordre au carnet (amélioration de prix), pas à la limite de l'agresseur.
    b = book_with_asks()
    trades = b.submit_limit("b1", "buy", 100.05, 120)
    assert as_tuples(trades) == [("b1", "s2", 100.01, 30), ("b1", "s3", 100.01, 20), ("b1", "s1", 100.02, 50)]
    # Le reliquat de 20 se place au carnet à sa limite.
    assert b.best_bid() == pytest.approx(100.05)
    assert b.depth("buy") == [(pytest.approx(100.05), 20)]
    assert b.best_ask() is None


def test_limit_does_not_cross_beyond_its_price():
    b = book_with_asks()
    trades = b.submit_limit("b1", "buy", 100.01, 80)
    assert sum(t.qty for t in trades) == 50
    assert b.best_bid() == pytest.approx(100.01) and b.best_ask() == pytest.approx(100.02)


def test_sell_side_aggressor():
    b = ex.OrderBook()
    b.submit_limit("b1", "buy", 50.00, 10)
    b.submit_limit("b2", "buy", 50.10, 10)
    trades = b.submit_limit("s1", "sell", 50.00, 15)
    assert as_tuples(trades) == [("b2", "s1", 50.10, 10), ("b1", "s1", 50.00, 5)]
    assert b.depth("buy") == [(pytest.approx(50.00), 5)]


def test_market_order_remainder_is_not_resting():
    b = book_with_asks()
    trades = b.submit_market("m1", "buy", 500)
    assert sum(t.qty for t in trades) == 100
    assert b.best_bid() is None and b.best_ask() is None
    assert b.open_quantity("m1") == 0


def test_cancel():
    b = book_with_asks()
    assert b.cancel("s2") is True
    assert b.cancel("s2") is False
    assert b.cancel("unknown") is False
    assert b.depth("sell") == [(pytest.approx(100.01), 20), (pytest.approx(100.02), 50)]
    trades = b.submit_market("m1", "buy", 25)
    assert [(t.sell_id, t.qty) for t in trades] == [("s3", 20), ("s1", 5)]


def test_cancel_partially_filled_and_filled_orders():
    b = book_with_asks()
    b.submit_market("m1", "buy", 40)  # s2 exécuté en entier, s3 à moitié
    assert b.cancel("s2") is False
    assert b.cancel("s3") is True
    assert b.depth("sell") == [(pytest.approx(100.02), 50)]


def test_level_emptied_by_cancel_disappears():
    b = ex.OrderBook()
    b.submit_limit("b1", "buy", 10.00, 1)
    b.submit_limit("b2", "buy", 9.99, 1)
    b.cancel("b1")
    assert b.best_bid() == pytest.approx(9.99)
    b.submit_limit("b3", "buy", 10.00, 2)
    assert b.depth("buy") == [(pytest.approx(10.00), 2), (pytest.approx(9.99), 1)]


def test_float_prices_land_on_the_same_level():
    # Piège : 0.1 + 0.2 != 0.3 en flottants ; les deux ordres doivent partager le même niveau.
    b = ex.OrderBook(tick_size=0.01)
    b.submit_limit("a", "sell", 0.1 + 0.2, 1)
    b.submit_limit("b", "sell", 0.3, 1)
    assert b.depth("sell") == [(pytest.approx(0.3), 2)]
    trades = b.submit_limit("c", "buy", 0.30, 2)
    assert [t.sell_id for t in trades] == ["a", "b"]


@pytest.mark.parametrize("price", [100.005, 0.0, -1.0])
def test_price_off_tick_or_non_positive(price):
    b = ex.OrderBook(tick_size=0.01)
    with pytest.raises(ValueError):
        b.submit_limit("x", "buy", price, 1)


def test_tick_size_half_euro():
    b = ex.OrderBook(tick_size=0.5)
    b.submit_limit("x", "buy", 101.5, 3)
    with pytest.raises(ValueError):
        b.submit_limit("y", "buy", 101.2, 3)


@pytest.mark.parametrize("qty", [0, -5, 1.5, True])
def test_invalid_quantity(qty):
    b = ex.OrderBook()
    with pytest.raises(ValueError):
        b.submit_limit("x", "buy", 10.0, qty)


def test_invalid_side_and_duplicate_ids():
    b = ex.OrderBook()
    with pytest.raises(ValueError):
        b.submit_limit("x", "bid", 10.0, 1)
    b.submit_limit("x", "buy", 10.0, 1)
    with pytest.raises(ValueError):
        b.submit_limit("x", "sell", 11.0, 1)
    b.submit_market("y", "sell", 1)  # exécute x
    with pytest.raises(ValueError):
        b.submit_limit("x", "buy", 10.0, 1)  # un identifiant ne se réutilise jamais
    with pytest.raises(ValueError):
        ex.OrderBook(tick_size=0)


def test_conservation_against_naive_engine():
    # Comparaison avec un moteur naïf (listes triées à chaque ordre) sur 2 000 ordres aléatoires.
    rng = random.Random(42)
    b = ex.OrderBook(tick_size=0.05)
    naive = {"buy": [], "sell": []}  # [ticks, seq, id, qty]
    seq = 0
    for i in range(2_000):
        side = rng.choice(["buy", "sell"])
        u = rng.random()
        oid = f"o{i}"
        if u < 0.15:
            live = [o for s in naive.values() for o in s if o[3] > 0]
            if live:
                victim = rng.choice(live)
                assert b.cancel(victim[2]) is True
                victim[3] = 0
            continue
        ticks = 2000 + rng.randint(-10, 10)
        qty = rng.randint(1, 20)
        market = u > 0.9
        trades = b.submit_market(oid, side, qty) if market else b.submit_limit(oid, side, ticks * 0.05, qty)
        opp = naive["sell" if side == "buy" else "buy"]
        opp.sort(key=lambda o: (o[0] if side == "buy" else -o[0], o[1]))
        expected = []
        for o in opp:
            if qty == 0:
                break
            if o[3] == 0:
                continue
            if not market and (o[0] > ticks if side == "buy" else o[0] < ticks):
                break
            fill = min(qty, o[3])
            o[3] -= fill
            qty -= fill
            pair = (oid, o[2]) if side == "buy" else (o[2], oid)
            expected.append((*pair, pytest.approx(o[0] * 0.05), fill))
        assert as_tuples(trades) == expected
        if qty and not market:
            seq += 1
            naive[side].append([ticks, seq, oid, qty])
    for side in ("buy", "sell"):
        levels = {}
        for o in naive[side]:
            if o[3]:
                levels[o[0]] = levels.get(o[0], 0) + o[3]
        exp = sorted(levels.items(), reverse=(side == "buy"))
        got = b.depth(side, levels=1_000)
        assert [(pytest.approx(t * 0.05), q) for t, q in exp] == got


def test_performance_large_flow():
    rng = random.Random(0)
    b = ex.OrderBook(tick_size=0.01)
    start = time.perf_counter()
    ids = []
    for i in range(100_000):
        side = "buy" if rng.random() < 0.5 else "sell"
        price = round(100 + (rng.randint(-50, 10) if side == "buy" else rng.randint(-10, 50)) * 0.01, 2)
        b.submit_limit(f"o{i}", side, price, rng.randint(1, 100))
        ids.append(f"o{i}")
        if i % 3 == 0:
            b.cancel(ids[rng.randrange(len(ids))])
    elapsed = time.perf_counter() - start
    assert elapsed < 3.0, f"{elapsed:.2f} s : la recherche du meilleur prix ou l'annulation n'est pas efficace"
    assert b.best_bid() < b.best_ask()
