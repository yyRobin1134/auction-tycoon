"""Offline, approximate auction self-play; no live bidding or truth leakage.

Each row represents one auction, seat zero is the evaluated policy, and each
seat receives only its own estimate. A tick is an abstract clock interval: bids
extend the clock, and a policy can wait for a shorter remaining window. This is
not a replay of the game's exact timing or rival decision model.
"""
from __future__ import annotations

import numpy as np

from auction_tycoon.strategy import BID_STEP, STARTING_BID, MAX_FINAL_BIDS

BASELINE = {"multiplier": 0.75, "reserve": 0.0, "window": 2}
_RIVALS = (
    {"multiplier": 0.55, "reserve": 0.0, "window": 3},
    {"multiplier": 0.70, "reserve": 0.0, "window": 1},
    {"multiplier": 0.85, "reserve": 250_000.0, "window": 2},
    {"multiplier": 0.95, "reserve": 0.0, "window": 1},
    {"multiplier": 1.05, "reserve": 0.0, "window": 3},
)


def _inputs(values, estimates, costs):
    values = np.asarray(values, dtype=float)
    estimates = np.asarray(estimates, dtype=float)
    costs = np.asarray(costs, dtype=float)
    if values.ndim != 1 or estimates.shape != (len(values), 4) or costs.shape not in (values.shape, estimates.shape) or not len(values):
        raise ValueError("expected nonempty values (n,), estimates (n, 4), and costs (n,) or (n,4)")
    if not all(np.isfinite(x).all() and (x >= 0).all() for x in (values, estimates, costs)):
        raise ValueError("values, estimates, and costs must be finite and nonnegative")
    return values, estimates, costs


def _policy(policy):
    p = {"multiplier": float(policy["multiplier"]), "reserve": float(policy["reserve"]), "window": int(policy["window"])}
    if not np.isfinite([p["multiplier"], p["reserve"]]).all() or not 0 <= p["multiplier"] <= 2 or p["reserve"] < 0 or not 1 <= p["window"] <= 3:
        raise ValueError("invalid policy")
    p['wait_below'] = float(policy.get('wait_below',0))
    if not 0 <= p['wait_below'] <= 1:
        raise ValueError('invalid wait threshold')
    return p


def _scenario(n, seed, rivals, openings=None):
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(rivals), size=(n, 3))
    multipliers = np.array([p["multiplier"] for p in rivals])[picks]
    reserves = np.array([p["reserve"] for p in rivals])[picks]
    windows = np.array([p["window"] for p in rivals])[picks]
    # Per-auction permutations avoid a fixed seat priority on tied clocks.
    order = np.argsort(rng.random((84, n, 4)), axis=2)
    latency = rng.random(order.shape, dtype=np.float32)
    opening = np.zeros(n)
    if openings is not None:
        samples = np.asarray(openings, dtype=float)
        if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all() or np.any(samples < 0):
            raise ValueError('invalid opening quotes')
        opening = rng.choice(samples, n)
    wait = np.array([p.get('wait_below',0) for p in rivals])[picks]
    return multipliers, reserves, windows, order, latency, opening, wait


def settle(values, prices, costs, won, winner_costs=None):
    # In 68 reconciled compensation records, loser credit = floor(winner loss / 4).
    if winner_costs is None:
        winner_costs = costs
    credit = np.where(prices > 0, np.maximum(0, prices + winner_costs - values) // 4, 0)
    return np.where(won, values - prices, credit) - costs


def _simulate(values, estimates, costs, policy, scenario, snipers=None):
    n = len(values)
    mult, reserve, windows, order, latency, opening, wait = scenario
    caps = np.empty((n, 4))
    caps[:, 0] = estimates[:, 0] * policy["multiplier"] - policy["reserve"]
    caps[:, 1:] = estimates[:, 1:] * mult - reserve
    window = np.column_stack((np.full(n, policy["window"]), windows))
    threshold = caps*np.column_stack((np.full(n,policy.get('wait_below',0)), wait))
    bids = np.zeros((n, 4), dtype=np.int8)
    price = np.zeros(n)
    leader = np.full(n, -1, dtype=np.int8)
    clock = np.full(n, 3, dtype=np.int8)
    rows = np.arange(n)
    # First observed rival quote can already be many steps above the minimum.
    # Treat it as a single legal jump, bounded by the opening rival's cap.
    first = np.where(order[0,:,0] == 0, order[0,:,1], order[0,:,0])
    limit = np.minimum(opening, caps[rows,first])
    active = limit >= STARTING_BID
    price[active] = STARTING_BID + ((limit[active]-STARTING_BID)//BID_STEP)*BID_STEP
    leader[active] = first[active]
    bids[rows[active],first[active]] = 1
    if snipers is not None:
        early = snipers >= 0
        price[early] = STARTING_BID
        leader[early] = snipers[early]
        bids[early] = 0
        bids[rows[early],snipers[early]] = 1
    for tick in range(84):
        if not np.any(clock > 0):
            break
        extended = np.zeros(n, dtype=bool)
        for position in range(4):
            seat = order[tick, :, position]
            quote = np.where(price == 0, STARTING_BID, price + BID_STEP)
            # Last-second confirmation is more likely to be missed.
            ready = latency[tick,rows,seat] < np.where(clock == 1, .72, .96)
            allowed = np.where(quote < threshold[rows,seat],1,window[rows,seat])
            # Only the first bidder can confirm against this tick's price.
            act = (~extended & ready & (clock > 0) & (clock <= allowed) &
                   (leader != seat) & (bids[rows, seat] < MAX_FINAL_BIDS) &
                   (quote <= caps[rows, seat]))
            price[act] = quote[act]
            leader[act] = seat[act]
            bids[rows[act], seat[act]] += 1
            extended |= act
        clock = np.where(extended, 3, clock - 1)
    won = leader == 0
    if costs.ndim == 2:
        net = settle(values, price, costs[:,0], won, costs[rows,leader])
    else:
        net = settle(values, price, costs, won)
    return net, won, price, bids


def _metrics(net, won, price, bids):
    return {"games": int(len(net)), "mean_net": float(np.mean(net)),
            "downside": float(np.mean(np.maximum(-net, 0))),
            "objective": float(np.mean(net) - 2.0 * np.mean(np.maximum(-net, 0))),
            "win_rate": float(np.mean(won)), "loss_rate": float(np.mean(net < 0)),
            "bid_exhaustion": float(np.mean(bids[:, 0] == MAX_FINAL_BIDS)),
            "mean_bids": float(np.mean(bids[:, 0])),
            "winner_loss_rate": float(np.mean(net[won] < 0)) if np.any(won) else None,
            "mean_winning_price": float(np.mean(price[won])) if np.any(won) else 0.0}


def evaluate_arena(values, estimates, costs, policy, seed, openings=None, snipers=None):
    """Compare baseline and policy on identical auctions, rivals and seat order."""
    values, estimates, costs = _inputs(values, estimates, costs)
    policy = _policy(policy)
    scenario = _scenario(len(values), seed, _RIVALS, openings)
    baseline = _simulate(values, estimates, costs, BASELINE, scenario, snipers)
    trained = _simulate(values, estimates, costs, policy, scenario, snipers)
    return {"baseline": _metrics(*baseline), "trained": _metrics(*trained),
            "mean_net_delta": float(np.mean(trained[0] - baseline[0]))}


def train_arena(values, estimates, costs, seed, generations=10, openings=None, snipers=None):
    """Evolve on a seeded training split; report a separate untouched holdout.

    Rival pool mixes fixed diverse strategies with earlier generation champions.
    Returns ordinary JSON-serializable values. The holdout is never used to select
    candidates; input rows must represent independent auctions for it to be useful.
    """
    values, estimates, costs = _inputs(values, estimates, costs)
    if len(values) < 5 or not isinstance(generations, int) or generations < 1:
        raise ValueError("training requires at least five games and one generation")
    if snipers is None:
        snipers = np.full(len(values),-1)
    if snipers.shape != values.shape or np.any((snipers < -1)|(snipers > 3)):
        raise ValueError('invalid sniper')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(values))
    split = max(1, len(values) // 5)
    holdout, train = order[:split], order[split:]
    selection = train[:split]
    pool = train[split:]
    chunks = np.array_split(pool, max(1, min(generations, (len(pool)+3999)//4000)))
    champion = dict(BASELINE)
    history, previous = [], []
    for generation in range(generations):
        train = chunks[generation % len(chunks)]
        rivals = list(_RIVALS) + previous[-3:]
        scenario = _scenario(len(train), int(rng.integers(0, 2**32)), rivals, openings)
        candidates = [dict(champion), dict(BASELINE)]
        for window in (1,2,3):
            candidates.append(dict(champion, window=window))
        for threshold in (.4,.65):
            candidates.append(dict(BASELINE,wait_below=threshold))
        for _ in range(5):
            candidates.append({"multiplier": float(np.clip(champion["multiplier"] + rng.normal(0, 0.12), 0.25, 1.0)),
                               "reserve": float(np.clip(champion["reserve"] + rng.normal(0, 200_000), 0, 1_500_000)),
                               "wait_below":float(np.clip(champion.get('wait_below',0) + rng.normal(.1,.3),0,1)),
                               "window": int(np.clip(champion["window"] + rng.integers(-1, 2), 1, 3))})
        scores, risks, exhausted, losses = [], [], [], []
        for candidate in candidates:
            result = _simulate(values[train], estimates[train], costs[train], candidate, scenario, snipers[train])
            metrics = _metrics(*result)
            scores.append(metrics["objective"])
            losses.append(metrics["winner_loss_rate"] or 0)
            risks.append(metrics["downside"])
            exhausted.append(metrics["bid_exhaustion"])
        # Guard against buying simulated profit with larger expected losses.
        scores = [v if risk <= risks[1]*1.04 and e <= exhausted[1] and loss <= losses[1]+.02 else -np.inf
                  for v,risk,e,loss in zip(scores, risks, exhausted, losses)]
        champion = candidates[int(np.argmax(scores))]
        previous.append(dict(champion))
        history.append({"generation": generation + 1, "objective": float(max(scores)), "policy": champion})
    # Evaluate distinct champions on fresh games, common random numbers and fixed rivals.
    scenario = _scenario(len(selection), seed+19, _RIVALS, openings)
    finalists = [dict(BASELINE)]
    for p in previous:
        if p not in finalists:
            finalists.append(p)
    valid = [_metrics(*_simulate(values[selection], estimates[selection], costs[selection], p, scenario, snipers[selection]))
             for p in finalists]
    eligible = [i for i,m in enumerate(valid) if m['downside'] <= valid[0]['downside']*1.04
                and m['bid_exhaustion'] <= valid[0]['bid_exhaustion']
                and (m['winner_loss_rate'] or 0) <= (valid[0]['winner_loss_rate'] or 0)+.01]
    champion = finalists[max(eligible, key=lambda i:valid[i]['objective'])]
    return {"policy": champion, "history": history, "training_games": int(len(pool)),
            "selection_games":len(selection), "finalists":len(finalists),
            "holdout": evaluate_arena(values[holdout], estimates[holdout], costs[holdout], champion, int(seed) + 1, openings, snipers[holdout])}
