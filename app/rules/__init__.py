"""
Rules package — data-driven configuration for TripEngine, StrategyPlanner,
and OfferScorer.

Everything in this package is *data*, not code. The principle from
CLAUDE.md ("LLM может предлагать. Backend должен проверять.") only works
if "what the backend checks against" is editable without redeploying. So:

  - Strategy definitions (express/economy/comfort + future ones) live in
    ``strategies.yaml``.
  - Per-trip-type preference profiles (family/business/friends/solo) live in
    ``trip_profiles.yaml``.
  - Fallback pricing tables (PRICE_PER_KM etc) — used when Duffel can't
    quote a real price — live in ``fallback_pricing.yaml``.

Import the singleton ``rules`` to read any of them:

    from app.rules import rules
    rules.strategies                 # list[StrategyDef]
    rules.trip_profiles["family"]    # TripProfile
    rules.fallback_pricing.price_per_km["flight"]   # 0.15
"""
from app.rules.loader import RuleBook, rules

__all__ = ["RuleBook", "rules"]
