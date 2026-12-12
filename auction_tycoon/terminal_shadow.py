"""Terminal estimates for local comparison only."""


def estimate(base, inputs):
    cells = inputs.get('visible_cells') or 0
    quote = inputs.get('observed_quote') or 0
    bounds = inputs.get('game_display_range')
    if cells < 90 or quote * 10 <= base * 11 or quote > 2 * base or not bounds:
        return base
    if not bounds[0] <= base < quote <= bounds[1]:
        return base
    return quote


def forecast(base, inputs, frame):
    prior = estimate(base, inputs)
    valuation = frame.get('valuation') or {}
    cells = inputs.get('visible_cells') or 0
    c = (valuation.get('grade_cells') or {}).get('C', 0)
    low = valuation.get('low')
    bounds = inputs.get('game_display_range')
    value = prior
    if (inputs.get('dashed_z') and 0 < cells < 90 and 3 * c >= cells
            and low and 0 < low < prior and bounds and bounds[0] <= prior <= bounds[1]
            and not valuation.get('whole_total')):
        value = max(bounds[0], round((3 * prior + low) / 4))
    span = (inputs.get('baseline') or {}).get('scenario_p10_p90')
    level = 'limited'
    if span and len(span) == 2 and 0 < span[0] <= value <= span[1]:
        width = span[1] - span[0]
        if 5 * width <= base:
            level = 'narrow'
        elif 10 * width <= 3 * base:
            level = 'moderate'
    return prior, value, level


AA50_CUTOFF = '20261212_143747'
AA50_RATIO = 0.934  # Median actual / HUD above 4M through the cutoff, rounded.


def calibrated_shadow(frame, ratio=AA50_RATIO):
    """Display experiment only. Preserve exact totals and the displayed floor."""
    hud = frame.get('hud') or {}
    base = hud.get('prediction')
    total = (frame.get('valuation') or {}).get('whole_total')
    if total or not base or base <= 0 or hud.get('source') != 'hud':
        return total or base
    raw = hud.get('raw_prediction')
    if base < 4_000_000:
        # Keep the low-price blend from jumping down at the band boundary.
        blended = round((base + raw) / 2) if raw and raw > 0 else base
        candidate = min(blended, round(4_000_000 * ratio))
    else:
        candidate = round(base * ratio)
    return max(hud.get('low') or 0, candidate)


def shadow_prediction(frame):
    valuation = frame.get('valuation') or {}
    base = valuation.get('display_prediction')
    if not base or base < 0 or valuation.get('whole_total') or not valuation.get('cells'):
        return None
    scenario = frame.get('scenario_summary') or {}
    span = [scenario.get('p10'), scenario.get('p90')]
    inputs = dict(visible_cells=valuation['cells'], observed_quote=frame.get('rival_highest_seen'),
                  game_display_range=frame.get('display_range'),
                  dashed_z=any(i.get('grade') == 'Z' and i.get('outline_confirmed') is False
                               for i in frame['board']),
                  baseline=dict(scenario_p10_p90=span if all(span) else None))
    prior, value, level = forecast(base, inputs, frame)
    return dict(hud_base=base, quote_adjusted=prior, prediction=value, span_level=level,
                aa50=calibrated_shadow(frame))
