"""
Reproducible Synthetic Dairy Collection Dataset Generator for MilkFlow AI.

Generates clearly labelled synthetic dairy cooperative operational records
(180 days, 6 collection centres, 10 routes, 180 farmers) with realistic,
temporally persistent causal patterns for rejection, spoilage, and spillage.

All generated records carry `is_synthetic=True` and
`data_source='synthetic_demo_data'`.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA_SOURCE_LABEL = "synthetic_demo_data"
START_DATE = date(2026, 6, 1)
NUM_DAYS = 180


def _build_centres() -> pd.DataFrame:
    """Create 6 synthetic collection centres inspired by Nyeri / Kieni East."""
    centres = [
        {
            "centre_id": "CTR-01",
            "centre_name": "Kieni North Dairy Centre",
            "location_label": "Kieni East - Zone A",
            "capacity_litres": 2800.0,
            "cooler_installed": True,
            # Latent generator profiles (stripped before export)
            "_downtime_start_prob": 0.015,
            "_downtime_persist_prob": 0.45,
            "_quality_drift_base": 0.010,
        },
        {
            "centre_id": "CTR-02",
            "centre_name": "Mweiga Chilling Hub",
            "location_label": "Kieni West - Zone B",
            "capacity_litres": 3200.0,
            "cooler_installed": True,
            # Aging chiller unit -> higher multi-day downtime episodes
            "_downtime_start_prob": 0.085,
            "_downtime_persist_prob": 0.72,
            "_quality_drift_base": 0.025,
        },
        {
            "centre_id": "CTR-03",
            "centre_name": "Narumoru Ridge Station",
            "location_label": "Narumoru - Zone C",
            "capacity_litres": 2400.0,
            "cooler_installed": True,
            "_downtime_start_prob": 0.020,
            "_downtime_persist_prob": 0.40,
            "_quality_drift_base": 0.012,
        },
        {
            "centre_id": "CTR-04",
            "centre_name": "Chaka Valley Depot",
            "location_label": "Kieni South - Zone D",
            "capacity_litres": 2000.0,
            "cooler_installed": True,
            "_downtime_start_prob": 0.030,
            "_downtime_persist_prob": 0.50,
            "_quality_drift_base": 0.020,
        },
        {
            "centre_id": "CTR-05",
            "centre_name": "Kabaru Highland Point",
            "location_label": "Kieni East - Zone E",
            "capacity_litres": 1600.0,
            "cooler_installed": True,
            # Moderate-to-high cooler instability & quality issues
            "_downtime_start_prob": 0.060,
            "_downtime_persist_prob": 0.65,
            "_quality_drift_base": 0.035,
        },
        {
            "centre_id": "CTR-06",
            "centre_name": "Gakawa Satellite Bulking",
            "location_label": "Kieni East - Zone F",
            "capacity_litres": 950.0,
            "cooler_installed": False,  # Satellite point without mechanical cooler
            "_downtime_start_prob": 0.000,
            "_downtime_persist_prob": 0.00,
            "_quality_drift_base": 0.030,
        },
    ]
    df = pd.DataFrame(centres)
    df["is_synthetic"] = True
    df["data_source"] = DATA_SOURCE_LABEL
    return df


def _build_routes() -> pd.DataFrame:
    """Create 10 synthetic collection/transport routes mapped to centres."""
    routes = [
        ("RT-01", "Kieni North Feeder", "CTR-01", 11.5, 30, 0.08, 0.010),
        ("RT-02", "Nanyuki Border Track", "CTR-01", 24.0, 62, 0.14, 0.018),
        ("RT-03", "Mweiga Central Loop", "CTR-02", 14.0, 36, 0.12, 0.015),
        ("RT-04", "Mweiga Highland Spur", "CTR-02", 38.5, 102, 0.48, 0.055),
        ("RT-05", "Narumoru Plains", "CTR-03", 16.5, 42, 0.10, 0.012),
        ("RT-06", "Burguret River Run", "CTR-03", 28.0, 74, 0.22, 0.025),
        ("RT-07", "Chaka Agro Corridor", "CTR-04", 12.0, 32, 0.09, 0.012),
        ("RT-08", "Lusoi Murram Route", "CTR-04", 34.0, 92, 0.38, 0.048),
        ("RT-09", "Kabaru Forest Edge", "CTR-05", 41.0, 112, 0.52, 0.060),
        ("RT-10", "Gakawa Ridge Express", "CTR-06", 21.5, 58, 0.28, 0.032),
    ]
    df = pd.DataFrame(
        routes,
        columns=[
            "route_id",
            "route_name",
            "centre_id",
            "distance_km",
            "expected_duration_mins",
            "_delay_propensity",
            "_spill_propensity",
        ],
    )
    df["is_synthetic"] = True
    df["data_source"] = DATA_SOURCE_LABEL
    return df


def _build_farmers(rng: np.random.Generator, routes_df: pd.DataFrame) -> pd.DataFrame:
    """Create 180 synthetic smallholder dairy farmers assigned across routes/centres."""
    num_farmers = 180
    # Weight farmer count slightly toward higher-capacity routes
    route_weights = np.array([0.12, 0.10, 0.12, 0.10, 0.11, 0.09, 0.11, 0.09, 0.08, 0.08])
    assigned_idx = rng.choice(len(routes_df), size=num_farmers, p=route_weights)

    records = []
    for i in range(num_farmers):
        r = routes_df.iloc[assigned_idx[i]]
        avg_litres = float(np.clip(rng.lognormal(mean=2.65, sigma=0.42), 5.0, 42.0))
        # A small subset of farmers have chronic hygiene/adulteration risk
        quality_risk = float(
            rng.choice([0.005, 0.025, 0.09], p=[0.75, 0.18, 0.07])
        )
        records.append(
            {
                "farmer_id": f"FRM-{i + 1:04d}",
                "centre_id": r["centre_id"],
                "route_id": r["route_id"],
                "avg_daily_litres": round(avg_litres, 2),
                "_farmer_quality_risk": quality_risk,
            }
        )

    df = pd.DataFrame(records)
    df["is_synthetic"] = True
    df["data_source"] = DATA_SOURCE_LABEL
    return df


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _generate_daily_collections(
    rng: np.random.Generator,
    centres_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    farmers_df: pd.DataFrame,
) -> pd.DataFrame:
    """Simulate 180 days of AM/PM dairy collections with realistic risk mechanisms."""
    centre_lookup = centres_df.set_index("centre_id").to_dict("index")
    route_lookup = routes_df.set_index("route_id").to_dict("index")

    # Simulate Markov-chain cooler downtime state per centre across days
    cooler_downtime_state: dict[str, list[int]] = {}
    for cid, cinfo in centre_lookup.items():
        states = []
        curr = 0
        for _ in range(NUM_DAYS):
            if not cinfo["cooler_installed"]:
                curr = 0
            elif curr == 1:
                curr = int(rng.random() < cinfo["_downtime_persist_prob"])
            else:
                curr = int(rng.random() < cinfo["_downtime_start_prob"])
            states.append(curr)
        cooler_downtime_state[cid] = states

    # Simulate multi-day route disruption state (e.g., road mud/vehicle issue)
    route_disruption_state: dict[str, list[int]] = {}
    for rid, rinfo in route_lookup.items():
        states = []
        curr = 0
        for _ in range(NUM_DAYS):
            if curr == 1:
                curr = int(rng.random() < 0.55)
            else:
                curr = int(rng.random() < (0.04 * (0.5 + rinfo["_delay_propensity"])))
            states.append(curr)
        route_disruption_state[rid] = states

    # Simulate multi-day Markov farmer hygiene / adulteration flare episodes (3-6 days)
    farmer_flare_state: dict[str, list[int]] = {}
    for farmer in farmers_df.to_dict("records"):
        fid = farmer["farmer_id"]
        qrisk = farmer["_farmer_quality_risk"]
        start_p = 0.07 * (qrisk / 0.05) if qrisk >= 0.025 else 0.003
        persist_p = 0.78 if qrisk >= 0.025 else 0.45
        states = []
        curr = 0
        for _ in range(NUM_DAYS):
            if curr == 1:
                curr = int(rng.random() < persist_p)
            else:
                curr = int(rng.random() < start_p)
            states.append(curr)
        farmer_flare_state[fid] = states

    rows: list[dict] = []
    rec_counter = 1

    for day_idx in range(NUM_DAYS):
        curr_date = START_DATE + timedelta(days=day_idx)
        date_str = curr_date.isoformat()

        # Seasonal temperature wave + rainy season window
        seasonal_temp = 21.5 + 3.2 * np.sin(2 * np.pi * day_idx / 180.0)
        rain_prob = 0.22 + 0.18 * max(0.0, np.sin(2 * np.pi * (day_idx - 20) / 150.0))
        daily_rain = float(
            round(rng.gamma(shape=1.8, scale=8.5), 1)
            if rng.random() < rain_prob
            else 0.0
        )
        daily_rain = min(daily_rain, 58.0)

        for session in ("AM", "PM"):
            session_temp_offset = -2.8 if session == "AM" else 3.4
            ambient_temp = float(
                np.clip(
                    seasonal_temp + session_temp_offset + rng.normal(0, 1.4),
                    13.0,
                    31.5,
                )
            )
            session_rain = daily_rain * (0.65 if session == "AM" else 1.15)
            session_rain = float(round(min(session_rain, 60.0), 1))

            # Pre-compute route-session operational values
            route_session_stats: dict[str, dict] = {}
            for rid, rinfo in route_lookup.items():
                cid = rinfo["centre_id"]
                cinfo = centre_lookup[cid]
                downtime = cooler_downtime_state[cid][day_idx]
                disrupted = route_disruption_state[rid][day_idx]

                # Route delay driven by route propensity, rain, and multi-day disruption
                base_delay = (
                    rinfo["_delay_propensity"] * 22.0
                    + (0.45 * session_rain)
                    + (24.0 * disrupted)
                )
                delay_mins = int(
                    np.clip(rng.normal(base_delay, 7.5 + 8.0 * rinfo["_delay_propensity"]), 0, 115)
                )
                duration_mins = int(rinfo["expected_duration_mins"] + delay_mins)

                # Cooler temperature
                if not cinfo["cooler_installed"]:
                    # Insulated holding cans (warmer than mechanical chiller, cooler than ambient)
                    cooler_temp = float(np.clip(8.5 + 0.22 * (ambient_temp - 18.0) + rng.normal(0, 0.9), 7.5, 13.5))
                elif downtime == 1:
                    cooler_temp = float(np.clip(11.5 + 0.25 * (ambient_temp - 20) + rng.normal(0, 1.8), 7.5, 21.0))
                else:
                    cooler_temp = float(np.clip(3.9 + rng.normal(0, 0.55), 2.2, 6.0))

                # Dispatch & delivery time
                base_hour = 6 if session == "AM" else 15
                base_min = 30 if session == "AM" else 45
                sched_jitter = int(rng.integers(-10, 25))
                dispatch_dt = datetime.combine(curr_date, datetime.min.time()) + timedelta(
                    hours=base_hour, minutes=base_min + sched_jitter
                )
                delivery_dt = dispatch_dt + timedelta(minutes=duration_mins)

                route_session_stats[rid] = {
                    "downtime": downtime,
                    "disrupted": disrupted,
                    "delay_mins": delay_mins,
                    "duration_mins": duration_mins,
                    "cooler_temp": round(cooler_temp, 2),
                    "dispatch_time": dispatch_dt.strftime("%H:%M"),
                    "delivery_time": delivery_dt.strftime("%H:%M"),
                    "spill_propensity": rinfo["_spill_propensity"],
                }

            # Sample active farmers for this session
            active_prob = 0.78 if session == "AM" else 0.42
            active_mask = rng.random(len(farmers_df)) < active_prob
            active_farmers = farmers_df[active_mask]

            for farmer in active_farmers.to_dict("records"):
                rid = farmer["route_id"]
                cid = farmer["centre_id"]
                rstat = route_session_stats[rid]
                cinfo = centre_lookup[cid]

                # Volume collected
                session_share = 0.68 if session == "AM" else 0.32
                litres_collected = float(
                    np.clip(
                        farmer["avg_daily_litres"] * session_share * rng.normal(1.0, 0.14),
                        1.5,
                        65.0,
                    )
                )
                litres_collected = round(litres_collected, 2)

                # Milk temperature at reception/collection
                milk_temp = (
                    0.55 * rstat["cooler_temp"]
                    + 0.30 * ambient_temp
                    + 0.06 * rstat["delay_mins"]
                    + (1.4 if session == "PM" else 0.0)
                    + rng.normal(0, 1.1)
                )
                milk_temp = float(round(np.clip(milk_temp, 3.0, 35.0), 2))

                # Quality measurements (with multi-day farmer hygiene flare episodes)
                flare = farmer_flare_state[farmer["farmer_id"]][day_idx]
                adulterate_prob = 0.45 if flare == 1 else (farmer["_farmer_quality_risk"] * 0.25)
                is_adulterated = rng.random() < adulterate_prob
                if is_adulterated:
                    lactometer = float(round(rng.uniform(1.019, 1.0255), 4))
                else:
                    lactometer = float(round(np.clip(rng.normal(1.0292, 0.0011), 1.0255, 1.034), 4))

                # Alcohol test fail probability
                alc_logit = (
                    -4.8
                    + 0.24 * max(0.0, milk_temp - 10.5)
                    + 0.032 * max(0, rstat["delay_mins"] - 20)
                    + 2.2 * flare
                    + 8.0 * farmer["_farmer_quality_risk"]
                    + 10.0 * cinfo["_quality_drift_base"]
                )
                alcohol_fail = int(rng.random() < _sigmoid(alc_logit))
                alcohol_test_pass = 1 - alcohol_fail

                # --- Outcome probabilities (non-linear interactions + stochastic noise) ---
                # 1. Spoilage risk (cooler downtime/temp x delay & ambient heat interaction)
                spoil_logit = (
                    -5.8
                    + 1.45 * rstat["downtime"]
                    + 0.20 * max(0.0, rstat["cooler_temp"] - 6.0)
                    + 0.048 * max(0.0, rstat["cooler_temp"] - 6.2) * (rstat["delay_mins"] / 20.0)
                    + 0.20 * rstat["downtime"] * max(0.0, ambient_temp - 20.5)
                    + (0.35 if not cinfo["cooler_installed"] else 0.0)
                )
                spoilage_flag = int(rng.random() < _sigmoid(spoil_logit))

                # 2. Quality Rejection risk (QC fail + farmer flare + temp x delay interaction)
                reject_logit = (
                    -5.5
                    + 3.4 * alcohol_fail
                    + (3.2 if lactometer < 1.026 else 0.0)
                    + 1.5 * flare
                    + 0.016 * max(0.0, milk_temp - 11.5) * max(0, rstat["delay_mins"] - 15)
                    + 6.0 * cinfo["_quality_drift_base"]
                )
                rejection_flag = int(rng.random() < _sigmoid(reject_logit))

                # 3. Spillage risk (rough route x rainfall interaction + disruption + load)
                spill_logit = (
                    -5.1
                    + 13.0 * rstat["spill_propensity"]
                    + 0.015 * session_rain
                    + 0.90 * session_rain * rstat["spill_propensity"]
                    + 1.10 * rstat["disrupted"]
                    + (0.45 if litres_collected > 25.0 else 0.0)
                )
                spillage_flag = int(rng.random() < _sigmoid(spill_logit))

                # Compute physically consistent milk movement & loss litres
                if spillage_flag == 1:
                    spill_frac = float(np.clip(rng.uniform(0.04, 0.18), 0.03, 0.25))
                    total_spill = round(max(0.30, litres_collected * spill_frac), 2)
                    total_spill = min(total_spill, round(litres_collected * 0.4, 2))
                    farm_spill = round(total_spill * 0.25, 2)
                    transit_spill = round(total_spill - farm_spill, 2)
                else:
                    farm_spill = 0.0
                    transit_spill = 0.0

                litres_loaded = round(litres_collected - farm_spill, 2)
                litres_received = round(litres_loaded - transit_spill, 2)

                if spoilage_flag == 1 or rejection_flag == 1:
                    # Contaminated / spoiled delivery is not accepted into clean bulk
                    litres_accepted = 0.0
                else:
                    litres_accepted = litres_received

                loss_litres = round(litres_collected - litres_accepted, 2)

                # Primary loss category & reason
                if spoilage_flag == 1:
                    loss_category = "spoilage"
                    rejection_reason = "souring_spoilage"
                elif rejection_flag == 1:
                    loss_category = "rejection"
                    if alcohol_test_pass == 0:
                        rejection_reason = "alcohol_test_fail"
                    elif lactometer < 1.026:
                        rejection_reason = "low_lactometer"
                    else:
                        rejection_reason = "high_temperature"
                elif spillage_flag == 1:
                    loss_category = "spillage"
                    rejection_reason = "transit_spillage"
                else:
                    loss_category = "none"
                    rejection_reason = "none"

                rows.append(
                    {
                        "record_id": f"REC-{rec_counter:08d}",
                        "collection_date": date_str,
                        "session": session,
                        "farmer_id": farmer["farmer_id"],
                        "centre_id": cid,
                        "route_id": rid,
                        "litres_collected": litres_collected,
                        "litres_loaded": litres_loaded,
                        "litres_received": litres_received,
                        "litres_accepted": litres_accepted,
                        "dispatch_time": rstat["dispatch_time"],
                        "delivery_time": rstat["delivery_time"],
                        "route_duration_mins": rstat["duration_mins"],
                        "delay_mins": rstat["delay_mins"],
                        "milk_temp_c": milk_temp,
                        "cooler_temp_c": rstat["cooler_temp"],
                        "cooler_downtime_flag": rstat["downtime"],
                        "lactometer_reading": lactometer,
                        "alcohol_test_pass": alcohol_test_pass,
                        "ambient_temp_c": round(ambient_temp, 2),
                        "rainfall_mm": session_rain,
                        "rejection_flag": rejection_flag,
                        "spoilage_flag": spoilage_flag,
                        "spillage_flag": spillage_flag,
                        "loss_category": loss_category,
                        "loss_litres": loss_litres,
                        "rejection_reason": rejection_reason,
                        "is_synthetic": True,
                        "data_source": DATA_SOURCE_LABEL,
                    }
                )
                rec_counter += 1

    return pd.DataFrame(rows)


def _create_messy_sample(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Create a ~200-row sample with deliberate data quality defects for testing validation."""
    sample = df.tail(200).copy().reset_index(drop=True)
    # Convert typed columns to object where we inject string defects
    sample["collection_date"] = sample["collection_date"].astype(object)
    sample["litres_collected"] = sample["litres_collected"].astype(object)
    sample["milk_temp_c"] = sample["milk_temp_c"].astype(object)
    sample["route_id"] = sample["route_id"].astype(object)

    # Auto-cleanable formatting issues (should be cleaned & accepted)
    for idx in [2, 15, 28, 41, 55]:
        sample.loc[idx, "centre_id"] = f"  {str(sample.loc[idx, 'centre_id']).lower()} "
        sample.loc[idx, "route_id"] = f" {str(sample.loc[idx, 'route_id']).lower()}  "

    # Hard validation errors (should be flagged & rejected)
    sample.loc[5, "litres_collected"] = -4.5
    sample.loc[18, "litres_collected"] = np.nan
    sample.loc[33, "milk_temp_c"] = 88.0
    sample.loc[47, "milk_temp_c"] = -6.0
    sample.loc[62, "collection_date"] = "2026/99/99"
    sample.loc[79, "route_id"] = ""
    sample.loc[94, "lactometer_reading"] = 0.85

    # Cross-field & referential integrity errors (should also be rejected)
    sample.loc[105, "record_id"] = sample.loc[1, "record_id"]  # duplicate record_id
    sample.loc[112, "centre_id"] = "CTR-99"  # unknown centre_id
    sample.loc[120, "litres_collected"] = 20.0
    sample.loc[120, "litres_loaded"] = 20.0
    sample.loc[120, "litres_received"] = 20.0
    sample.loc[120, "litres_accepted"] = 20.0
    sample.loc[120, "loss_litres"] = 8.5  # inconsistent loss_litres
    sample.loc[130, "rejection_flag"] = 1
    sample.loc[130, "loss_category"] = "none"  # flag vs loss_category mismatch
    sample.loc[130, "litres_accepted"] = 0.0
    sample.loc[130, "loss_litres"] = sample.loc[130, "litres_collected"]

    # Minor missing contextual values (imputable)
    for idx in rng.choice(range(140, 195), size=5, replace=False):
        sample.loc[idx, "ambient_temp_c"] = np.nan

    return sample


def main() -> None:
    rng = np.random.default_rng(SEED)
    project_root = Path(__file__).resolve().parents[2]
    out_dir = project_root / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    centres_df = _build_centres()
    routes_df = _build_routes()
    farmers_df = _build_farmers(rng, routes_df)
    collections_df = _generate_daily_collections(rng, centres_df, routes_df, farmers_df)
    messy_sample_df = _create_messy_sample(collections_df, rng)

    # Strip internal latent generator columns before saving reference CSVs
    centres_export = centres_df[[c for c in centres_df.columns if not c.startswith("_")]]
    routes_export = routes_df[[c for c in routes_df.columns if not c.startswith("_")]]
    farmers_export = farmers_df[[c for c in farmers_df.columns if not c.startswith("_")]]

    centres_export.to_csv(out_dir / "synthetic_collection_centres.csv", index=False)
    routes_export.to_csv(out_dir / "synthetic_routes.csv", index=False)
    farmers_export.to_csv(out_dir / "synthetic_farmers.csv", index=False)
    collections_df.to_csv(out_dir / "synthetic_daily_collections.csv", index=False)
    messy_sample_df.to_csv(out_dir / "synthetic_sample_messy_upload.csv", index=False)

    # Print verification summary
    any_loss = (
        (collections_df["rejection_flag"] == 1)
        | (collections_df["spoilage_flag"] == 1)
        | (collections_df["spillage_flag"] == 1)
    )
    print(f"Generated synthetic datasets in: {out_dir}")
    print(f"Centres: {len(centres_export)} | Routes: {len(routes_export)} | Farmers: {len(farmers_export)}")
    print(
        f"Daily collections: {len(collections_df):,} rows "
        f"({collections_df['collection_date'].min()} to {collections_df['collection_date'].max()})"
    )
    print(
        f"Loss rates -> Any loss: {any_loss.mean():.2%} | "
        f"Rejection: {collections_df['rejection_flag'].mean():.2%} | "
        f"Spoilage: {collections_df['spoilage_flag'].mean():.2%} | "
        f"Spillage: {collections_df['spillage_flag'].mean():.2%}"
    )
    print(
        f"Total collected: {collections_df['litres_collected'].sum():,.1f} L | "
        f"Total lost: {collections_df['loss_litres'].sum():,.1f} L "
        f"({collections_df['loss_litres'].sum() / collections_df['litres_collected'].sum():.2%})"
    )
    print("\nLoss rate by centre:")
    centre_summary = (
        collections_df.assign(any_loss=any_loss.astype(int))
        .groupby("centre_id")
        .agg(
            records=("record_id", "count"),
            any_loss_rate=("any_loss", "mean"),
            spoilage_rate=("spoilage_flag", "mean"),
            rejection_rate=("rejection_flag", "mean"),
            spillage_rate=("spillage_flag", "mean"),
        )
    )
    print(centre_summary.round(4).to_string())


if __name__ == "__main__":
    main()
