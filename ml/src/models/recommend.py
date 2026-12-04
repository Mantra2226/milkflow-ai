"""
Rule-guided operational action recommendation engine for MilkFlow AI.

Recommendations support supervisor decision-making and never automatically
reject milk or impose farmer penalties.
"""

from __future__ import annotations

_DRIVER_TO_ACTION: dict[str, tuple[str, str, str]] = {
    "rolling_7d_cooler_downtime_rate": (
        "INSPECT_COOLER",
        "high",
        "Inspect collection centre cooling unit, compressor seals, and backup power before next collection.",
    ),
    "rolling_7d_avg_cooler_temp_c": (
        "CALIBRATE_CHILLER",
        "high",
        "Verify chiller thermostat calibration and check refrigerant levels to hold milk below 5 C.",
    ),
    "cooler_installed": (
        "PRIORITY_DISPATCH",
        "high",
        "Prioritise early pickup and insulated transport cans for satellite centre without mechanical cooling.",
    ),
    "rolling_7d_avg_delay_mins": (
        "REVIEW_DISPATCH",
        "medium",
        "Advance morning dispatch timing and audit bottleneck stops along the route.",
    ),
    "expected_duration_mins": (
        "SPLIT_OR_STAGGER_ROUTE",
        "medium",
        "Evaluate route splitting or staggered pickup windows to reduce milk transit time.",
    ),
    "distance_km": (
        "INSULATED_TRANSIT_CHECK",
        "medium",
        "Ensure insulated milk cans and shaded loading points are used across long-haul segments.",
    ),
    "rolling_7d_alcohol_fail_rate": (
        "FARMER_HYGIENE_OUTREACH",
        "high",
        "Conduct targeted farmer milk-handling hygiene refresher and pre-bulking alcohol screening.",
    ),
    "rolling_7d_low_lactometer_rate": (
        "ADULTERATION_LACTOMETER_CHECK",
        "high",
        "Run targeted lactometer spot-checks at farm collection points and verify calibration.",
    ),
    "rolling_7d_high_milk_temp_rate": (
        "PRE_CHILL_TEMP_CONTROL",
        "medium",
        "Enforce shaded collection waiting points and faster dispatch for warm-milk deliveries.",
    ),
    "rolling_14d_repeat_fault_farmer_share": (
        "TARGETED_FARMER_EXTENSION",
        "high",
        "Follow up with repeat-incident suppliers on milking hygiene, clean cans, and cooling practices.",
    ),
    "rolling_7d_rejection_rate": (
        "QUALITY_GATE_AUDIT",
        "high",
        "Review reception quality checks (lactometer & alcohol testing) and sanitize collection cans.",
    ),
    "rolling_7d_spoilage_rate": (
        "COLD_CHAIN_AUDIT",
        "high",
        "Audit end-to-end cold-chain handoffs from farm gate to chilling tank.",
    ),
    "rolling_7d_spillage_rate": (
        "LOADING_HANDLING_CHECK",
        "medium",
        "Inspect milk can lids, rubber gaskets, and vehicle tie-down racks to curb transit spillage.",
    ),
    "rolling_7d_transit_variance_litres": (
        "RECONCILE_VOLUMES",
        "medium",
        "Audit loading-to-reception volume logs and verify weighing/dipstick calibration.",
    ),
    "total_rainfall_mm": (
        "WET_WEATHER_CONTINGENCY",
        "medium",
        "Deploy protective tarpaulins and allow extra buffer time on murram road segments.",
    ),
    "avg_ambient_temp_c": (
        "HEAT_MITIGATION",
        "medium",
        "Accelerate morning collection cut-off and keep cans shaded prior to chilling.",
    ),
    "volume_ratio_7d_vs_30d": (
        "CAPACITY_CHECK",
        "low",
        "Confirm tanker and chilling tank headroom ahead of elevated daily collection volumes.",
    ),
}

_DEFAULT_ACTION = (
    "ROUTINE_SUPERVISION",
    "low",
    "Maintain standard pre-collection temperature, hygiene, and dispatch checks.",
)


def recommend_actions_from_drivers(
    drivers: list[dict],
    risk_level: str,
) -> list[dict]:
    """Map top SHAP risk drivers to deduplicated operational recommendations."""
    if risk_level == "Low" and not drivers:
        code, priority, text = _DEFAULT_ACTION
        return [
            {
                "action_code": code,
                "priority": priority,
                "action_text": text,
                "linked_driver": "baseline",
            }
        ]

    seen_codes: set[str] = set()
    actions: list[dict] = []
    for drv in drivers:
        feat = drv["feature"]
        if drv.get("direction") != "increases_risk" and risk_level == "Low":
            continue
        code, priority, text = _DRIVER_TO_ACTION.get(feat, _DEFAULT_ACTION)
        if code in seen_codes:
            continue
        seen_codes.add(code)
        # Escalate priority to high if overall route risk is High
        effective_priority = "high" if (risk_level == "High" and priority == "medium") else priority
        actions.append(
            {
                "action_code": code,
                "priority": effective_priority,
                "action_text": text,
                "linked_driver": feat,
            }
        )

    if not actions:
        code, priority, text = _DEFAULT_ACTION
        actions.append(
            {
                "action_code": code,
                "priority": priority,
                "action_text": text,
                "linked_driver": drivers[0]["feature"] if drivers else "baseline",
            }
        )
    return actions
