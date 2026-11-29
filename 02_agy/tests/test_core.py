import numpy as np
import pandas as pd

from src.clean import _fix_kw_regimes, clean_meter_panel, load_static_tables, load_train_task_a_leakfree
from src.simulator import replay_station_day


def test_kw_regime_fix_catches_small_partial_kw():
    ts = pd.date_range("2025-03-01", periods=30, freq="h")
    loads = [2000.0] * 15 + [34.7] + [2100.0] * 4 + [2.1] * 10
    df = pd.DataFrame(
        {"window_id": -1, "feeder_id": "F04", "ts_pkt": ts, "load": loads}
    )
    fixed = _fix_kw_regimes(df, {"F04": 6.7})
    # Index 15 (34.7 kW inside kW regime) must become 0.0347 MW, NOT stay 34.7 MW
    assert abs(fixed.loc[15, "load_mw"] - 0.0347) < 1e-6
    # Post-switchover 2.1 MW must stay 2.1 MW
    assert abs(fixed.loc[25, "load_mw"] - 2.1) < 1e-6


def test_simulator_rules_exact():
    # 2 feeders: F0 (non-critical, weight=1), F1 (critical, weight=10)
    demand = np.full((2, 24), 5.0, dtype=np.float64)
    avail = np.full(24, 10.5, dtype=np.float64)
    priority = np.array([1.0, 10.0])
    critical = np.array([0, 1], dtype=np.int8)

    # 1. No shed -> no overload (5 + 5 = 10 <= 10.5), cost = 0
    shed = np.zeros((2, 24), dtype=np.int8)
    cost, bd = replay_station_day(demand, avail, priority, critical, shed)
    assert cost == 0.0 and bd["overload_station_hours"] == 0

    # 2. Shed F0 for 1h (hour 0): pickup at hour 1 = 5 * 1.12 = 5.6; total = 5.6 + 5 = 10.6 > 10.5 -> OVERLOAD at hour 1!
    shed = np.zeros((2, 24), dtype=np.int8)
    shed[0, 0] = 1
    cost, bd = replay_station_day(demand, avail, priority, critical, shed)
    # Hour 0 unserved: 5*1 = 5. Hour 1 overload: 5*1 + 5*10 = 55. Total = 60.
    assert abs(cost - 60.0) < 1e-6
    assert bd["overload_station_hours"] == 1
    # Verify hour 2 does NOT get pickup from hour 1 overload (rule 3)
    assert abs(bd["overload_cost"] - 55.0) < 1e-6

    # 3. Critical shed penalty (rule 4): shed critical F1 at hour 0 -> ignored, charge 30
    shed = np.zeros((2, 24), dtype=np.int8)
    shed[1, 0] = 1
    cost, bd = replay_station_day(demand, avail, priority, critical, shed)
    assert abs(cost - 30.0) < 1e-6 and bd["critical_penalty"] == 30.0

    # 4. Consecutive > 2h (rule 6) & daily > 6h (rule 5)
    avail_hi = np.full(24, 100.0)
    shed = np.zeros((2, 24), dtype=np.int8)
    shed[0, 0:4] = 1  # 4 consecutive -> hours 2 and 3 charged 15 each (30)
    shed[0, 10:12] = 1  # 2h
    shed[0, 15:17] = 1  # 2h -> total 8h (>6 -> 2 extra hours * 15 = 30)
    cost, bd = replay_station_day(demand, avail_hi, priority, critical, shed)
    assert abs(bd["unserved_cost"] - 40.0) < 1e-6
    assert abs(bd["daily_limit_penalty"] - 30.0) < 1e-6
    assert abs(bd["consec_limit_penalty"] - 30.0) < 1e-6
    assert abs(cost - 100.0) < 1e-6


def test_real_data_clean_sanity():
    data_dir = "/home/soban/Projects/hackathon/Start/data"
    feeders, _ = load_static_tables(data_dir)
    panel, _, _, _ = clean_meter_panel(f"{data_dir}/train", feeders, is_test=False)
    assert panel["load_mw"].max() < 25.0, "kW values leaked through!"
    assert panel["is_pure_clean"].sum() > 350_000
    ta = load_train_task_a_leakfree(f"{data_dir}/train")
    # Check complaints_00 is constant across blocks 0..3 for same (feeder, date)
    non_null = ta.dropna(subset=["complaints_00"])
    n_var = (non_null.groupby(["feeder_id", "date"])["complaints_00"].nunique() > 1).sum()
    assert n_var == 0, "complaints_00 must not vary across blocks within a day!"


def test_milp_handles_pickup_and_critical_lock():
    from src.optimize_c import solve_station_day_milp

    # 3 feeders: F0 (w=1, nc), F1 (w=2, nc), F2 (w=10, critical)
    demand = np.full((3, 24), 4.0, dtype=np.float64)
    avail = np.full(24, 15.0, dtype=np.float64)
    # Force deficit at hour 10 (total 12.0 > 8.5 -> must shed 1 feeder)
    # and make hour 11 tight (12.2 < 12.0 + 0.12*4 = 12.48 -> must keep F0 off at h11, then restore at h12 <= 15.0!)
    avail[10] = 8.5
    avail[11] = 12.2
    priority = np.array([1.0, 2.0, 10.0])
    critical = np.array([0, 0, 1], dtype=np.int8)

    shed = solve_station_day_milp(demand, avail, priority, critical, alpha_demand=0.0, z_station=0.0)
    # Critical feeder must NEVER be shed
    assert np.all(shed[2, :] == 0)
    cost, bd = replay_station_day(demand, avail, priority, critical, shed)
    # Must achieve zero overloads and strictly beat naive no-shed (52.0); optimal is shedding F0 at h10+h11 (cost=8.0)
    assert bd["overload_station_hours"] == 0
    assert abs(cost - 8.0) < 1e-6


def test_beam_plan_repeats_and_accounts_for_pickup():
    from src.optimize_c import plan_station_day_beam

    demand = np.full((3, 24), 4.0)
    available = np.full(24, 15.0)
    available[[10, 11]] = [8.5, 12.2]
    priority = np.array([1.0, 2.0, 10.0])
    critical = np.array([0, 0, 1])
    args = (demand, available, priority, critical, np.zeros_like(demand), 0.15)
    plan = plan_station_day_beam(*args)
    np.testing.assert_array_equal(plan, plan_station_day_beam(*args))
    assert plan[2].sum() == 0
    cost, replay = replay_station_day(demand, available, priority, critical, plan)
    assert cost == 8.0
    assert replay["overload_station_hours"] == 0


def test_trip_intensity_uses_only_the_window_before_midnight():
    from src.features import add_trip_intensity

    target = pd.Timestamp("2026-07-10")
    rows = pd.DataFrame({
        "window_id": [2, 2], "feeder_id": ["F01", "F01"], "date": [target, target],
        "block": [0, 1], "complaints_00": [4, 4], "trips_1d": [1, 1],
    })
    trips = pd.DataFrame({
        "window_id": [2, 2, 2, 2, 1], "feeder_id": ["F01"] * 5,
        "trip_dt": target - pd.to_timedelta([169, 168, 12, 0, 1], unit="h"),
    })
    result = add_trip_intensity(rows, trips)
    midnight = np.exp(-168 / 96) + np.exp(-12 / 96)
    np.testing.assert_allclose(result["trip_intensity_96h"], [midnight, midnight * np.exp(-6 / 96)])


def test_download_order_matches_optional_sample(tmp_path):
    from src.predict import _submission_order

    rows = pd.DataFrame({"row_id": [90, 12, 37], "shed": [1, 0, 0]})
    assert _submission_order(rows, tmp_path, "c")["row_id"].tolist() == [12, 37, 90]
    pd.DataFrame({"row_id": [37, 90, 12], "shed": [0, 0, 0]}).to_csv(tmp_path / "sample_submission_c.csv", index=False)
    result = _submission_order(rows, tmp_path, "c")
    assert result["row_id"].tolist() == [37, 90, 12]
    assert result["shed"].tolist() == [0, 1, 0]

