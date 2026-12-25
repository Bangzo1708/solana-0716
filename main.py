#!/usr/bin/env python3
"""Solana 1H bar paper sprint bot (agent-fun/bars-replay/v1).

Cross-sectional momentum + trend filter + periodic rotation + trailing
stops + drawdown guard. Long only, no leverage, fully deterministic.

Protocol (NDJSON stdin/stdout): a ``hello`` line announces symbols, scales,
capital, caps, and fees; each ``batch`` line carries one hourly bar per
symbol plus account state; the bot answers every batch with one reply line
holding ``orders`` (possibly empty), which fill at the next bar's open, so
sizing leaves a cash buffer; ``done`` ends the run with no reply owed.

Edge versus buy-and-hold: rank by multi-horizon momentum minus volatility,
hold only uptrending names (close above slow EMA, or fast EMA above slow),
and sit in cash when nothing qualifies, stepping aside in a broad sell-off
instead of riding it down.
"""

import json
import math
import sys

# Tunable parameters (the "balanced" variant: top-4, rotation every 6 bars)
TOP_N = 4                     # max symbols held at once
MAX_WEIGHT = 0.24             # per-symbol target cap (harness cap is 0.25)
ROTATION_BARS = 6             # scheduled rotation cadence, in bars
MATERIAL_DRIFT = 0.07         # between rotations, only big drift forces trades
ROTATION_DRIFT = 0.025        # on rotation bars, act on drift above 2.5%
MIN_DELTA_FRAC = 0.02         # partial buys/trims must move >= 2% of equity
LATE_DRIFT = 0.02             # loosened drift late in the window (trade count)
MIN_ORDER_USD = 5.0           # skip dust orders (harness minimum is $1)
MAX_SLIPPAGE_BPS = 100        # acceptable slippage quoted on every order
EMA_FAST = 6                  # fast EMA span (hours)
EMA_SLOW = 24                 # slow EMA span (hours)
MOMENTUM_WEIGHTS = ((6, 0.5), (12, 0.3), (24, 0.2))  # (lookback bars, weight)
VOL_PENALTY = 0.6             # score -= VOL_PENALTY * hourly return stdev
MIN_HISTORY = 4               # bars of closes needed before a symbol can rank
TRAILING_STOP = 0.08          # sell if close is 8% below peak since entry
STOP_COOLDOWN_BARS = 12       # bars an exited symbol stays out of the book
HELD_RANK_BONUS = 0.008       # ranking stickiness for names already held
DD_HALF = 0.12                # drawdown above this halves target exposure
DD_CASH = 0.20                # drawdown above this goes (nearly) to cash
CASH_BUFFER = 0.98            # never spend more than 98% of visible cash


def ema(values, span):
    """Exponential moving average of the tail of ``values``.

    The span is clamped to the available history so the indicator is usable
    during warmup / early bars instead of waiting a full slow span.
    """
    if not values:
        return None
    span = max(2, min(span, len(values)))
    alpha = 2.0 / (span + 1.0)
    result = values[-span]
    for value in values[-span + 1:]:
        result = alpha * value + (1.0 - alpha) * result
    return result


def stdev(values):
    """Population standard deviation; 0.0 for fewer than two points."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


class Bot:
    """Stateful reply engine: one instance per run, fed line by line."""

    def __init__(self):
        self.price_scale = {}     # symbol -> price_scale from hello
        self.qty_scale = {}       # symbol -> qty_scale from hello
        self.quote_scale = 6      # USDC micro-units by default
        self.min_notional = 1_000_000
        self.max_orders = 16
        self.max_positions = 10
        self.warmup_bars = 0
        self.closes = {}          # symbol -> list of float closes, oldest first
        self.last_bar_t = {}      # symbol -> last bar timestamp seen
        self.last_close = {}      # symbol -> most recent float close
        self.peak_since_entry = {}  # symbol -> highest close while held
        self.cooldown_until = {}  # symbol -> bar_count when it may re-enter
        self.bar_count = 0        # batches seen so far (drives rotation)
        self.orders_sent = 0      # cumulative orders emitted (trade-count guard)
        self.peak_equity = 0.0    # highest equity observed (drawdown guard)
        self.order_counter = 0    # monotonic suffix for unique client ids

    # -- hello -------------------------------------------------------------
    def on_hello(self, msg):
        capital = msg.get("capital") or {}
        self.quote_scale = int(capital.get("quote_scale", 6))
        caps = msg.get("caps") or {}
        self.max_orders = int(caps.get("max_orders_per_bar", 16))
        self.max_positions = int(caps.get("max_open_positions", 10))
        fees = msg.get("fees") or {}
        try:
            self.min_notional = int(fees.get("min_notional_quote_units", 1_000_000))
        except (TypeError, ValueError):
            self.min_notional = 1_000_000
        try:
            self.warmup_bars = int(msg.get("warmup_bars", 0) or 0)
        except (TypeError, ValueError):
            self.warmup_bars = 0
        for entry in msg.get("symbols") or []:
            symbol = entry.get("symbol")
            if not symbol:
                continue
            self.price_scale[symbol] = int(entry.get("price_scale", 6))
            self.qty_scale[symbol] = int(entry.get("qty_scale", 6))
            self.closes.setdefault(symbol, [])

    # -- market data --------------------------------------------------------
    def ingest_bars(self, bars):
        """Record closes from one batch of bars, ignoring duplicates/junk."""
        for bar in bars or []:
            symbol = bar.get("symbol")
            if not symbol:
                continue
            if symbol not in self.price_scale:
                # Symbol not announced in hello: register with defaults so a
                # surprise listing still gets tracked rather than crashing.
                self.price_scale[symbol] = 6
                self.qty_scale[symbol] = 6
                self.closes.setdefault(symbol, [])
            stamp = bar.get("t")
            if stamp is not None and self.last_bar_t.get(symbol) == stamp:
                continue  # same bar re-sent; do not double-count history
            try:
                raw_close = int(bar.get("c", 0))
            except (TypeError, ValueError):
                continue
            if raw_close <= 0:
                continue  # zero/garbage price: keep prior close, skip update
            close = raw_close / float(10 ** self.price_scale[symbol])
            self.closes[symbol].append(close)
            if len(self.closes[symbol]) > 400:
                del self.closes[symbol][:-400]  # bound memory, keep plenty
            self.last_close[symbol] = close
            self.last_bar_t[symbol] = stamp

    # -- scoring ------------------------------------------------------------
    def score_symbol(self, symbol, held=False):
        """Return (score, eligible) for one symbol from its close history.

        Score is weighted multi-horizon momentum minus a volatility penalty.
        Eligibility additionally requires an uptrend: close above the slow
        EMA, or the fast EMA above the slow EMA. Hysteresis applies: a
        symbol already held stays eligible on a merely flat score (avoiding
        fee-burning flip-flops in chop), while a fresh entrant must clear a
        clearly positive score before it earns a slot.
        """
        history = self.closes.get(symbol) or []
        if len(history) < MIN_HISTORY:
            return None, False
        close = history[-1]
        weighted = 0.0
        weight_sum = 0.0
        for lookback, weight in MOMENTUM_WEIGHTS:
            bars_back = min(lookback, len(history) - 1)
            if bars_back <= 0:
                continue
            past = history[-1 - bars_back]
            if past <= 0:
                continue
            # Scale short-history returns to the full horizon so early bars
            # are comparable with later ones.
            horizon_return = (close / past - 1.0) * (lookback / bars_back)
            weighted += weight * horizon_return
            weight_sum += weight
        if weight_sum == 0:
            return None, False
        momentum = weighted / weight_sum
        hourly = [
            history[i] / history[i - 1] - 1.0
            for i in range(max(1, len(history) - 24), len(history))
            if history[i - 1] > 0
        ]
        score = momentum - VOL_PENALTY * stdev(hourly)
        fast = ema(history, EMA_FAST)
        slow = ema(history, EMA_SLOW)
        in_uptrend = (slow is not None and close > slow) or (
            fast is not None and slow is not None and fast > slow
        )
        if held:
            eligible = score > -0.002 and momentum > -0.01 and (
                in_uptrend or (slow is not None and close > slow * 0.98)
            )
        else:
            eligible = in_uptrend and score > 0.003 and momentum > 0.0
        return score, eligible

    # -- account snapshot ---------------------------------------------------
    def account_view(self, account):
        """Normalise the account block into dollars and per-symbol values."""
        scale = float(10 ** self.quote_scale)
        try:
            cash = int(account.get("cash_quote_units", 0)) / scale
        except (TypeError, ValueError):
            cash = 0.0
        try:
            equity = int(account.get("equity_quote_units", 0)) / scale
        except (TypeError, ValueError):
            equity = cash
        positions = {}  # symbol -> (qty_units int, value_usd float)
        for pos in account.get("positions") or []:
            symbol = pos.get("symbol")
            if not symbol:
                continue
            try:
                qty_units = int(pos.get("qty", 0))
            except (TypeError, ValueError):
                continue
            if qty_units <= 0:
                continue
            qty = qty_units / float(10 ** self.qty_scale.get(symbol, 6))
            close = self.last_close.get(symbol)
            if close is not None and close > 0:
                value = qty * close
            else:
                try:
                    value = int(pos.get("cost_quote_units", 0)) / scale
                except (TypeError, ValueError):
                    value = 0.0
            positions[symbol] = (qty_units, value)
        if equity <= 0:
            equity = cash + sum(value for _, value in positions.values())
        return cash, equity, positions

    # -- target portfolio ---------------------------------------------------
    def target_weights(self, equity, positions):
        """Compute {symbol: target weight} plus the set of stop-sell symbols.

        Stops are evaluated first and override the ranking: a held symbol
        that breaks its trailing stop, or falls below the fast EMA with
        negative 6h momentum, is targeted at zero and cooled down.
        """
        stops = set()
        for symbol in sorted(positions):
            history = self.closes.get(symbol) or []
            if not history:
                continue
            close = history[-1]
            peak = max(self.peak_since_entry.get(symbol, close), close)
            self.peak_since_entry[symbol] = peak
            fast = ema(history, EMA_FAST)
            mom6 = None
            if len(history) > 6 and history[-7] > 0:
                mom6 = close / history[-7] - 1.0
            trailing_broken = peak > 0 and close <= peak * (1.0 - TRAILING_STOP)
            trend_broken = (
                fast is not None and close < fast * 0.995
                and mom6 is not None and mom6 < 0.0
            )
            if trailing_broken or trend_broken:
                stops.add(symbol)
                self.cooldown_until[symbol] = self.bar_count + STOP_COOLDOWN_BARS

        ranked = []
        for symbol in sorted(self.closes):
            if symbol in stops:
                continue
            if self.bar_count < self.cooldown_until.get(symbol, 0):
                continue
            score, eligible = self.score_symbol(symbol, held=symbol in positions)
            if eligible and score is not None:
                # Held names get a ranking bonus: an entrant must be clearly
                # stronger, not merely a hair ahead, to displace a position
                # and force a fee-paying round trip.
                rank_score = score + (HELD_RANK_BONUS if symbol in positions else 0.0)
                ranked.append((rank_score, symbol, score))
        # Highest rank first; symbol name breaks ties deterministically.
        ranked.sort(key=lambda item: (-item[0], item[1]))
        chosen = [(score, symbol) for _, symbol, score in
                  ranked[: min(TOP_N, self.max_positions)]]

        # Drawdown guard: shrink exposure as equity falls from its peak.
        # Above the hard guard we sit in cash, unless momentum is broadly
        # and strongly positive again (a genuine rebound worth rejoining).
        exposure = 1.0
        if self.peak_equity > 0 and equity > 0:
            drawdown = 1.0 - equity / self.peak_equity
            if drawdown > DD_CASH:
                strong_rebound = (
                    len(chosen) >= 3 and chosen[0][0] > 0.03
                )
                exposure = 0.5 if strong_rebound else 0.0
            elif drawdown > DD_HALF:
                exposure = 0.5

        # Weak-signal guard: strongest score under 0.5% means a fragile
        # trend (chop drifting above its EMA); halve exposure so whipsaw
        # costs less and a strengthening trend earns full size later.
        if chosen and chosen[0][0] < 0.005:
            exposure *= 0.5

        weights = {}
        if chosen and exposure > 0:
            # Held names kept by hysteresis may carry a near-zero score;
            # floor their effective score so weights stay positive.
            total_score = sum(max(score, 0.001) for score, _ in chosen)
            for score, symbol in chosen:
                share = max(score, 0.001) / total_score if total_score > 0 else 0.0
                # Blend equal weight with score-proportional weight: pure
                # score weights swing wildly bar to bar in chop and churn
                # fees, while the blend still tilts toward stronger names.
                # Never above the per-symbol cap; remainder stays in cash.
                blended = 0.5 * (1.0 / len(chosen)) + 0.5 * share
                weights[symbol] = min(MAX_WEIGHT, blended) * exposure
        return weights, stops

    # -- order construction -------------------------------------------------
    def next_client_id(self, seq, symbol):
        self.order_counter += 1
        safe = "".join(ch for ch in symbol if ch.isalnum() or ch in "-_")
        return "o{}-{}-{}".format(seq, self.order_counter, safe or "sym")

    def build_orders(self, seq, cash, equity, positions, weights, stops):
        """Turn target weights into sell-then-buy orders for this batch."""
        if equity <= 0:
            return []
        current = {sym: value / equity for sym, (_, value) in positions.items()}
        symbols = sorted(set(current) | set(weights))
        drift = max(
            (abs(weights.get(sym, 0.0) - current.get(sym, 0.0)) for sym in symbols),
            default=0.0,
        )
        rotation_due = (self.bar_count % ROTATION_BARS == 0)
        # Trade-count safeguard: late in a 72-bar window with too few orders
        # sent, loosen the drift bar so the minimum-trades guardrail is met
        # by genuine rebalancing rather than churn for its own sake.
        trading_bars = self.bar_count - self.warmup_bars
        late_and_quiet = trading_bars >= 40 and self.orders_sent < 8
        # Guardrail insurance: past bar 44, a book short of the minimum
        # trade count rebalances to target exactly on rotation bars
        # (small deltas, tiny fee) rather than risking disqualification.
        force_rebalance = (
            rotation_due and trading_bars >= 44 and self.orders_sent < 8
        )
        if stops or force_rebalance:
            threshold = 0.0            # stops always execute immediately
        elif rotation_due:
            threshold = ROTATION_DRIFT
        elif late_and_quiet:
            threshold = LATE_DRIFT
        else:
            threshold = MATERIAL_DRIFT
        min_delta_frac = 0.005 if force_rebalance else MIN_DELTA_FRAC
        if drift <= threshold and not stops:
            return []

        sells = []
        buys = []
        min_usd = max(MIN_ORDER_USD, self.min_notional / float(10 ** self.quote_scale))
        for symbol in symbols:
            target_value = weights.get(symbol, 0.0) * equity
            qty_units, value = positions.get(symbol, (0, 0.0))
            delta = target_value - value
            if symbol in stops or (qty_units > 0 and target_value <= 0.0):
                # Full exit: sell the entire position regardless of size.
                # A non-stop exit also cools the symbol down, so a name that
                # merely flickers in and out of eligibility in chop cannot
                # flip-flop the book (and pay fees) every other bar.
                if symbol not in stops:
                    self.cooldown_until[symbol] = (
                        self.bar_count + STOP_COOLDOWN_BARS
                    )
                if qty_units > 0:
                    sells.append({
                        "side": "sell",
                        "client_id": self.next_client_id(seq, symbol),
                        "symbol": symbol,
                        "qty": str(qty_units),
                        "max_slippage_bps": MAX_SLIPPAGE_BPS,
                    })
            elif delta < -max(min_usd, min_delta_frac * equity) and qty_units > 0 and value > 0:
                # Partial trim: sell the fraction of the position that the
                # excess value represents.
                fraction = min(1.0, (-delta) / value)
                sell_units = int(qty_units * fraction)
                if sell_units > 0:
                    sells.append({
                        "side": "sell",
                        "client_id": self.next_client_id(seq, symbol),
                        "symbol": symbol,
                        "qty": str(sell_units),
                        "max_slippage_bps": MAX_SLIPPAGE_BPS,
                    })
            elif delta > max(min_usd, min_delta_frac * equity):
                buys.append((symbol, delta))

        # Buys are funded only from visible cash (sale proceeds land next
        # bar at the earliest), scaled down proportionally if cash is short.
        orders = list(sells)
        total_buy = sum(delta for _, delta in buys)
        budget = max(0.0, cash * CASH_BUFFER)
        if total_buy > 0 and budget >= min_usd:
            factor = min(1.0, budget / total_buy)
            for symbol, delta in buys:
                notional_usd = delta * factor
                if notional_usd < min_usd:
                    continue
                notional_units = int(notional_usd * (10 ** self.quote_scale))
                if notional_units < self.min_notional:
                    continue
                orders.append({
                    "side": "buy",
                    "client_id": self.next_client_id(seq, symbol),
                    "symbol": symbol,
                    "notional_quote_units": str(notional_units),
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
        return orders[: self.max_orders]

    # -- batch handling -----------------------------------------------------
    def on_batch(self, msg):
        seq = msg.get("seq", 0)
        self.bar_count += 1
        self.ingest_bars(msg.get("bars"))
        cash, equity, positions = self.account_view(msg.get("account") or {})
        if equity > self.peak_equity:
            self.peak_equity = equity
        # Forget entry peaks for symbols no longer held, so a later re-entry
        # starts its trailing stop from its own entry area.
        for symbol in list(self.peak_since_entry):
            if symbol not in positions:
                del self.peak_since_entry[symbol]
        orders = []
        # Warmup bars feed the indicators only; orders sent then would be
        # rejected, so stay flat until the tradable window begins.
        if self.bar_count > self.warmup_bars:
            weights, stops = self.target_weights(equity, positions)
            orders = self.build_orders(seq, cash, equity, positions, weights, stops)
            self.orders_sent += len(orders)
        return {"type": "reply", "seq": seq, "orders": orders}


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue  # malformed line: ignore rather than crash the run
        kind = msg.get("type")
        if kind == "hello":
            bot.on_hello(msg)
        elif kind == "batch":
            reply = bot.on_batch(msg)
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break
        # Unknown message types are ignored; the harness drives the clock.


if __name__ == "__main__":
    main()
