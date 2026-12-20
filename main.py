"""Hourly Solana paper-trading bot: cross-sectional momentum.

The final window is three days of hourly bars across seven assets,
scored on net PnL, with at least eight trades, a 25% drawdown cap,
and a buy-and-hold bar to beat. That shape argues against both
sitting in cash and churning every hour: slippage and pool impact
tax every round trip, so the bot rebalances only every six hours,
holds the strongest few assets whose short and medium momentum
agree, and sizes down when recent volatility is high.

Signals, per asset, from closes only:
  * 6-hour and 24-hour log returns (trend agreement),
  * distance of the close from its 24-hour mean (trend filter),
  * 24-hour realised volatility (position sizing and ranking).
Assets are ranked by momentum per unit of volatility. Only assets
with positive 6h and 24h momentum and a close above the 24h mean
are eligible; the top three are held, weighted by score, with a
gross-exposure cap that shrinks as volatility rises. A held asset
whose 6h momentum turns sharply negative is sold at the next
rebalance even between the six-hour marks, which is the drawdown
guard. Everything is deterministic: no clock, no randomness.
"""

import math
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

REBALANCE_EVERY = 6        # hours between full rebalances
MAX_HELD = 3               # strongest eligible assets held at once
BASE_GROSS = 0.92          # fraction of equity deployed when calm
MIN_TRADE_FRACTION = 0.02  # ignore dust rebalances below 2% of equity
STOP_6H = -0.045           # exit a holding down this much over 6h
SLIPPAGE_BPS = 250         # generous bound; impact is checked first
MAX_IMPACT_BPS = 60        # skip trades whose pool impact is worse

history = {}               # symbol -> list of closes (floats)
last_rebalance = -10 ** 9


def log_return(closes, hours):
    """Log return over the last `hours` bars, or None if too short."""
    if len(closes) <= hours or closes[-hours - 1] <= 0:
        return None
    return math.log(closes[-1] / closes[-hours - 1])


def volatility(closes, hours=24):
    """Standard deviation of hourly log returns over the window."""
    window = closes[-(hours + 1):]
    if len(window) < 8:
        return None
    rets = [math.log(b / a) for a, b in zip(window, window[1:])
            if a > 0 and b > 0]
    if len(rets) < 7:
        return None
    mean = sum(rets) / len(rets)
    return math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))


def score(symbol):
    """Momentum per unit volatility, or None when ineligible.

    Eligibility is deliberately strict: both horizons positive and
    price above its 24-hour mean. In a falling tape nothing is
    eligible and the bot holds cash, which is how it can beat a
    buy-and-hold baseline that rides the whole drawdown.
    """
    closes = history.get(symbol, [])
    r6 = log_return(closes, 6)
    r24 = log_return(closes, 24)
    vol = volatility(closes)
    if r6 is None or r24 is None or vol is None or vol <= 0:
        # Early in the window, before 24 bars exist, fall back to
        # the shorter horizon so the bot is not idle for a day.
        r3 = log_return(closes, 3)
        if r3 is None or r6 is None:
            return None
        if r3 <= 0 or r6 <= 0:
            return None
        vol = volatility(closes, 12) or 0.01
        return (0.6 * r6 + 0.4 * r3) / max(vol, 0.002)
    mean24 = sum(closes[-24:]) / 24.0
    if r6 <= 0 or r24 <= 0 or closes[-1] <= mean24:
        return None
    return (0.55 * r6 + 0.45 * r24) / max(vol, 0.002)


def target_weights(state):
    """Desired weight per symbol after this rebalance."""
    scored = []
    for symbol in state.symbols:
        value = score(symbol)
        if value is not None and value > 0:
            scored.append((value, symbol))
    scored.sort(reverse=True)
    chosen = scored[:MAX_HELD]
    if not chosen:
        return {}
    # Gross exposure shrinks when the chosen assets are jumpy:
    # a 2%-per-hour tape halves the book, a calm tape runs full.
    vols = [volatility(history[s], 24) or volatility(history[s], 12)
            or 0.01 for _, s in chosen]
    avg_vol = sum(vols) / len(vols)
    gross = BASE_GROSS * min(1.0, 0.012 / max(avg_vol, 0.004))
    gross = max(gross, 0.35)
    total = sum(v for v, _ in chosen)
    return {s: gross * v / total for v, s in chosen}


def on_batch(state, batch):
    global last_rebalance
    # Record every close we are shown, warm-up bars included, so
    # the indicators are already warm when trading starts.
    for bar in batch.get("bars", []):
        symbol = bar.get("symbol")
        close = bar.get("c")
        if symbol and close is not None:
            history.setdefault(symbol, []).append(float(close))
    if state.warming_up:
        return []

    equity = max(state.equity, 1)
    orders = []

    # Drawdown guard between rebalances: cut a holding that has
    # fallen hard over six hours, whatever the schedule says.
    due = state.seq - last_rebalance >= REBALANCE_EVERY
    if not due:
        for symbol, holding in list(state.positions.items()):
            r6 = log_return(history.get(symbol, []), 6)
            if r6 is not None and r6 <= STOP_6H and holding.qty > 0:
                orders.append({
                    "side": "sell", "symbol": symbol,
                    "qty": holding.qty,
                    "max_slippage_bps": SLIPPAGE_BPS})
        return orders

    last_rebalance = state.seq
    targets = target_weights(state)

    # Sells first: anything held that is no longer wanted, or held
    # far above its target weight, is trimmed back.
    for symbol, holding in list(state.positions.items()):
        if holding.qty <= 0:
            continue
        current = state.value(symbol, holding.qty) / equity
        wanted = targets.get(symbol, 0.0)
        if wanted <= 0:
            qty = holding.qty
        elif current > wanted * 1.35 and current - wanted > 0.05:
            qty = int(holding.qty * (current - wanted) / current)
        else:
            continue
        if qty > 0:
            orders.append({
                "side": "sell", "symbol": symbol, "qty": qty,
                "max_slippage_bps": SLIPPAGE_BPS})

    # Buys: top up each target from cash. Sell proceeds do not fund
    # same-reply buys in this market, so size against cash on hand
    # and leave the rest for the next rebalance.
    cash = state.cash
    for symbol, weight in sorted(targets.items(),
                                 key=lambda kv: -kv[1]):
        holding = state.positions.get(symbol)
        held = state.value(symbol, holding.qty) if holding else 0
        want = int(weight * equity) - held
        if want < MIN_TRADE_FRACTION * equity:
            continue
        amount = min(want, int(cash * 0.98))
        if amount < MIN_TRADE_FRACTION * equity:
            continue
        # Refuse to pay heavy pool impact for a momentum signal;
        # a thinner pool will still be there in six hours.
        try:
            if state.impact_bps(symbol, amount) > MAX_IMPACT_BPS:
                amount = amount // 2
                if state.impact_bps(symbol, amount) > MAX_IMPACT_BPS:
                    continue
        except Exception:
            pass
        orders.append({
            "side": "buy", "symbol": symbol,
            "notional_quote_units": amount,
            "max_slippage_bps": SLIPPAGE_BPS})
        cash -= amount
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
