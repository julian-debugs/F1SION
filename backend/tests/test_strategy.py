"""Offline tests of the race-strategy simulator on synthetic races."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
import pytest

from app.ml import strategy
from app.ml.strategy import StrategyError, analyse_race, normalise_stints, simulate_strategy

START = datetime(2026, 5, 3, 13, 0, tzinfo=timezone.utc)
LAPS = 50
BASE = 90.0
TREND = -0.05
TYRE = {"MEDIUM": (0.0, 0.10), "HARD": (0.6, 0.05), "SOFT": (-0.5, 0.18)}
PIT_IN, PIT_OUT = 4.0, 18.0


def stamp(seconds: float) -> str:
    return (START + timedelta(seconds=seconds)).isoformat()


class Race:
    """Builds OpenF1-shaped rows for a race with known tyre behaviour."""

    def __init__(self, tyre: Optional[dict[str, tuple[float, float]]] = None, seed: int = 1) -> None:
        self.tyre = tyre or TYRE
        self.rng = np.random.default_rng(seed)
        self.laps: list[dict[str, Any]] = []
        self.stints: list[dict[str, Any]] = []
        self.pit: list[dict[str, Any]] = []
        self.control: list[dict[str, Any]] = []
        self.results: list[dict[str, Any]] = []
        self.finish: dict[int, tuple[int, float]] = {}

    def car(
        self, number: int, pace: float, plan: list[tuple[str, int]], *, laps: int = LAPS, grid: float = 0.0,
        extra: Optional[dict[int, float]] = None, noise: float = 0.05,
    ) -> None:
        """Adds a car. ``plan`` is (compound, last lap of the stint)."""
        t, start = grid, 1
        for k, (compound, end) in enumerate(plan):
            end = min(end, laps)
            self.stints.append(
                {"driver_number": number, "stint_number": k + 1, "lap_start": start, "lap_end": end, "compound": compound, "tyre_age_at_start": 0}
            )
            offset, wear = self.tyre.get(compound, (3.0, 0.1))
            for lap in range(start, end + 1):
                seconds = BASE + pace + TREND * lap + offset + wear * (lap - start) + self.rng.normal(0, noise)
                seconds += (extra or {}).get(lap, 0.0) + (5.0 if lap == 1 else 0.0)
                last = k < len(plan) - 1 and lap == end
                first = k > 0 and lap == start
                seconds += PIT_IN * last + PIT_OUT * first
                self.laps.append(
                    {"driver_number": number, "lap_number": lap, "date_start": stamp(t), "lap_duration": seconds, "is_pit_out_lap": first}
                )
                t += seconds
                if last:
                    self.pit.append({"driver_number": number, "lap_number": lap, "date": stamp(t), "pit_duration": 21.0, "stop_duration": 2.5})
            start = end + 1
        self.finish[number] = (laps, t)

    def message(self, seconds: float, text: str, flag: Optional[str] = None) -> None:
        self.control.append({"date": stamp(seconds), "lap_number": None, "category": "Other", "flag": flag, "message": text})

    def classify(self, *, retired: tuple[int, ...] = (), penalties: Optional[dict[int, float]] = None) -> None:
        """Official result from the lap data, time penalties added."""
        penalties = penalties or {}
        total = {n: t + penalties.get(n, 0.0) for n, (_, t) in self.finish.items()}
        order = sorted((n for n in self.finish if n not in retired), key=lambda n: (-self.finish[n][0], total[n]))
        best = self.finish[order[0]][0]
        for rank, n in enumerate(order, 1):
            down = best - self.finish[n][0]
            gap: Any = total[n] - total[order[0]] if down == 0 else f"+{down} LAP"
            self.results.append(self._row(n, rank, gap, False))
        self.results += [self._row(n, None, None, True) for n in retired]

    def _row(self, n: int, position: Optional[int], gap: Any, dnf: bool) -> dict[str, Any]:
        return {"driver_number": n, "position": position, "number_of_laps": self.finish[n][0], "gap_to_leader": gap, "dnf": dnf, "dns": False, "dsq": False}

    def model(self, **kwargs: Any) -> strategy.RaceModel:
        drivers = [{"driver_number": n, "name_acronym": f"D{n:02d}"} for n in self.finish]
        args: dict[str, Any] = {"is_sprint_weekend": False} | kwargs
        return analyse_race(
            laps=self.laps, stints=self.stints, pit=self.pit, race_control=self.control, results=self.results, drivers=drivers, **args
        )


def standard_race(**kwargs: Any) -> Race:
    """Ten cars on spread-out one- and two-stop strategies, about 6 s apart."""
    race = Race(**kwargs)
    for i in range(10):
        plan = [("MEDIUM", 16 + i), ("HARD", LAPS)] if i % 2 else [("MEDIUM", 12 + i), ("HARD", 32 + i), ("MEDIUM", LAPS)]
        race.car(i + 1, 0.3 * i, plan, grid=0.3 * i)
    return race


@pytest.fixture(scope="module")
def dry() -> strategy.RaceModel:
    race = standard_race()
    race.classify()
    return race.model()


def change(number: int, start: str, *stops: tuple[int, str]) -> dict[str, Any]:
    return {"driver_number": number, "start_compound": start, "stops": [{"lap": l, "compound": c} for l, c in stops]}


def real(model: strategy.RaceModel, number: int) -> dict[str, Any]:
    row = next(d for d in model.public["drivers"] if d["driver_number"] == number)
    return change(number, row["stints"][0]["compound"], *((s["lap"], s["compound"]) for s in row["stops"]))


def result(out: dict[str, Any], number: int) -> dict[str, Any]:
    return next(r for r in out["result"] if r["driver_number"] == number)


def positions(out: dict[str, Any]) -> dict[int, Optional[int]]:
    return {r["driver_number"]: r["new_position"] for r in out["result"]}


# --- Fit and analysis --------------------------------------------------------


def test_fit_recovers_known_tyres(dry: strategy.RaceModel) -> None:
    assert dry.supported, dry.reason
    for name in ("MEDIUM", "HARD"):
        row = dry.compounds[name]
        assert row["usable"]
        assert row["degradation_s_per_lap"] == pytest.approx(TYRE[name][1], abs=0.01)
    step = dry.compounds["HARD"]["offset_s"] - dry.compounds["MEDIUM"]["offset_s"]
    assert step == pytest.approx(0.6, abs=0.15)
    assert dry.pit_loss["green_s"] == pytest.approx(PIT_IN + PIT_OUT, abs=0.5)
    assert dry.pit_loss["neutral_source"] == "assumed_share_of_green"


def test_payloads_are_plain_json(dry: strategy.RaceModel) -> None:
    json.dumps(dry.to_dict(), allow_nan=False)
    json.dumps(simulate_strategy(dry, [change(1, "MEDIUM", (24, "HARD"))]), allow_nan=False)
    assert simulate_strategy(dry, [])["category"] == "hypothetical_scenario"


# --- Identity ----------------------------------------------------------------


def test_identity_with_lapped_cars_penalty_and_retirement() -> None:
    race = standard_race()
    race.car(20, 2.6, [("MEDIUM", 22), ("HARD", LAPS)], laps=LAPS - 1, grid=4)
    race.car(21, 2.61, [("MEDIUM", 23), ("HARD", LAPS)], laps=LAPS - 1, grid=5)
    race.car(30, 1.0, [("MEDIUM", 15), ("HARD", LAPS)], laps=28, grid=3)
    first, second = sorted((20, 21), key=lambda n: race.finish[n][1])
    race.message(3000, f"FIA STEWARDS: 30 SECOND TIME PENALTY FOR CAR {first} (D{first}) - SPEEDING")
    race.classify(retired=(30,), penalties={first: 30.0, 2: 8.0})
    model = race.model()
    assert model.supported, model.reason
    official = {r["driver_number"]: r["position"] for r in race.results}
    assert official[second] < official[first]
    everyone = [real(model, d["driver_number"]) for d in model.public["drivers"] if d["editable"]]
    for changes in ([], everyone):
        out = simulate_strategy(model, changes)
        assert out["changed"] is False
        assert positions(out) == official
        assert all(r["position_p10"] == r["position_p90"] == r["real_position"] for r in out["result"])
        assert all(r["laps_completed"] == r["real_laps_completed"] for r in out["result"])
    row = next(d for d in model.public["drivers"] if d["driver_number"] == 30)
    assert not row["editable"] and "Retired" in row["editable_reason"]
    with pytest.raises(StrategyError, match="Retired"):
        simulate_strategy(model, [change(30, "MEDIUM", (10, "HARD"))])


def test_editing_one_driver_leaves_the_clock_of_the_others(dry: strategy.RaceModel) -> None:
    before, after = simulate_strategy(dry, []), simulate_strategy(dry, [change(1, "MEDIUM", (24, "HARD"))])
    for a, b in zip(before["drivers"], after["drivers"]):
        if a["driver_number"] != 1:
            assert a["stints"] == b["stints"] and len(a["laps"]) == len(b["laps"])


def test_same_input_gives_same_output(dry: strategy.RaceModel) -> None:
    edit = [change(3, "MEDIUM", (20, "HARD"), (38, "MEDIUM")), change(1, "MEDIUM", (24, "HARD"))]
    assert simulate_strategy(dry, edit) == simulate_strategy(dry, edit)


# --- Tyres and stops ---------------------------------------------------------


def test_removed_stop_gives_back_its_loss_and_costs_tyre_life(dry: strategy.RaceModel, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(strategy, "PASS_RATE", ((0.0, 1.0), (1.0, 1.0)))
    monkeypatch.setattr(strategy, "PASS_RANGE_S", np.inf)
    # 12/32 two-stop against a 24 one-stop, traffic switched off.
    out = simulate_strategy(dry, [change(1, "MEDIUM", (24, "HARD"))])
    laps = np.arange(1, LAPS + 1)

    def tyre_time(plan: list[tuple[str, int, int]]) -> float:
        return sum(TYRE[c][0] + TYRE[c][1] * (n - a) for c, a, b in plan for n in laps if a <= n <= b)

    expected = tyre_time([("MEDIUM", 1, 24), ("HARD", 25, 50)]) - tyre_time([("MEDIUM", 1, 12), ("HARD", 13, 32), ("MEDIUM", 33, 50)]) - (PIT_IN + PIT_OUT)
    assert result(out, 1)["race_time_change_s"] == pytest.approx(expected, abs=2.5)


def test_kept_stop_keeps_its_own_delay() -> None:
    race = standard_race()
    race.car(40, 0.05, [("MEDIUM", 20), ("HARD", LAPS)], extra={21: 6.0}, grid=-1)
    race.classify()
    model = race.model()
    stop = model.cars[[c.number for c in model.cars].index(40)].stops[0]
    assert stop.loss_in + stop.loss_out == pytest.approx(PIT_IN + PIT_OUT + 6, abs=1)
    moved = result(simulate_strategy(model, [change(40, "MEDIUM", (21, "HARD"))]), 40)
    assert abs(moved["race_time_change_s"]) < 2  # the slow stop moved with it


def add_safety_car(race: Race, first: int, last: int) -> None:
    """Rewrites the lap times so the field queues up between two laps."""
    rows = {(r["driver_number"], r["lap_number"]): r for r in race.laps}
    clock = {n: 0.0 for n in race.finish}
    grid = {n: datetime.fromisoformat(rows[n, 1]["date_start"]).timestamp() - START.timestamp() for n in race.finish}
    clock.update(grid)
    for lap in range(1, LAPS + 1):
        order = []
        for n in race.finish:
            row = rows[n, lap]
            row["date_start"] = stamp(clock[n])
            order.append((clock[n] + row["lap_duration"] + (40.0 if first <= lap <= last else 0.0), n))
        ahead = -np.inf
        if first < lap <= last:  # nobody overtakes, a car leaving the pits goes to the back
            order.sort(key=lambda o: (rows[o[1], lap]["is_pit_out_lap"], clock[o[1]]))
        else:
            order.sort()
        for end, n in order:
            if first < lap <= last:
                end = max(ahead + 0.5, min(o for o, _ in order)) if ahead > -np.inf else end
            ahead = end
            rows[n, lap]["lap_duration"] = end - clock[n]
            clock[n] = end
        if lap == first - 1:
            race.message(min(clock.values()) + 1, "SAFETY CAR DEPLOYED")
        if lap == last - 1:
            race.message(min(clock.values()) + 20, "SAFETY CAR IN THIS LAP")
    race.finish = {n: (LAPS, clock[n]) for n in race.finish}


def test_stop_removed_before_safety_car_gains_less() -> None:
    gained = {}
    for with_sc in (False, True):
        race = standard_race()
        if with_sc:
            add_safety_car(race, 36, 40)
        race.classify()
        model = race.model()
        assert model.supported, model.reason
        assert [w.kind for w in model.windows] == (["SC"] if with_sc else [])
        # Car 3 stops on laps 14 and 34 in reality, both before the SC.
        out = simulate_strategy(model, [change(3, "MEDIUM", (27, "HARD"))])
        real_laps = next(d for d in model.public["drivers"] if d["driver_number"] == 3)["laps"]
        new_laps = next(d for d in out["drivers"] if d["driver_number"] == 3)["laps"]
        gained[with_sc] = real_laps[39]["gap_to_leader_s"] - new_laps[39]["gap_to_leader_s"]
        if with_sc:
            # No pass behind the safety car, except of cars that stop there.
            others = [d["laps"] for d in out["drivers"] if d["driver_number"] in (1, 2, 4, 6, 8, 10)]
            orders = [[l[n]["gap_to_leader_s"] < new_laps[n]["gap_to_leader_s"] for l in others] for n in range(36, 40)]
            assert all(o == orders[0] for o in orders)
            row = sorted(d["laps"][39]["gap_to_leader_s"] for d in out["drivers"])
            place = row.index(new_laps[39]["gap_to_leader_s"])
            assert place > 0 and row[place] - row[place - 1] <= 0.51
    # Without the SC the lead stays, behind it only a place in the queue is left.
    assert gained[False] > 5
    assert abs(gained[True]) < 1


def test_race_ending_under_safety_car_keeps_identity() -> None:
    race = standard_race()
    add_safety_car(race, 47, LAPS + 1)
    race.classify()
    model = race.model()
    assert model.supported, model.reason
    assert model.public["neutralisations"][0]["until_finish"] is True
    assert positions(simulate_strategy(model, [])) == {r["driver_number"]: r["position"] for r in race.results}
    simulate_strategy(model, [change(1, "MEDIUM", (24, "HARD"))])


# --- Traffic and flag --------------------------------------------------------


def test_pass_chance_grows_with_pace() -> None:
    grid = strategy.pass_probability(np.linspace(-5, 5, 101))
    assert np.all(np.diff(grid) >= 0) and grid[0] > 0 and grid[-1] < 1


def laps_behind(gain: float, monkeypatch: pytest.MonkeyPatch) -> int:
    """Laps car 50 (``gain`` s/lap quicker) spends behind car 51 after losing its place.

    Both really stop on lap 20. Stopping two laps later, car 50 loses about 2.5 s
    to the fresh tyres of car 51. The grid gap is set so that it rejoins just behind.
    """
    # Real passes of these two synthetic cars must not open the way.
    monkeypatch.setattr(strategy, "_real_passes", lambda real, pit, n: np.zeros((n + 1, len(real), len(real)), dtype=bool))
    race = standard_race()
    race.car(51, -3.0, [("MEDIUM", 20), ("HARD", LAPS)], grid=0.0, noise=0.0)
    race.car(50, -3.0 - gain, [("MEDIUM", 20), ("HARD", LAPS)], grid=23 * gain - 1.9, noise=0.0)
    race.classify()
    out = simulate_strategy(race.model(), [change(50, "MEDIUM", (22, "HARD"))])
    rows = {d["driver_number"]: d["laps"] for d in out["drivers"]}
    behind = [a["gap_to_leader_s"] > b["gap_to_leader_s"] for a, b in zip(rows[50], rows[51])]
    assert behind[23]  # out-lap done, place lost
    return behind[23:].index(False) if False in behind[23:] else LAPS


def test_small_advantage_passes_after_several_laps(monkeypatch: pytest.MonkeyPatch) -> None:
    small, large = laps_behind(0.5, monkeypatch), laps_behind(1.0, monkeypatch)
    assert 3 <= small <= 8
    assert large < small


def test_equal_pace_does_not_pass_quickly(monkeypatch: pytest.MonkeyPatch) -> None:
    assert laps_behind(0.0, monkeypatch) >= 8


def test_nominal_pass_needs_the_accumulated_chance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(strategy, "PASS_RATE", ((0.0, 0.0), (10.0, 0.0)))
    race = standard_race()
    race.car(50, -3.0, [("MEDIUM", 20), ("HARD", LAPS)], grid=-3.0, noise=0.0)
    race.car(51, -2.7, [("MEDIUM", 20), ("HARD", LAPS)], grid=-1.0, noise=0.0)
    race.classify()
    model = race.model()
    edit = [change(50, "MEDIUM", (18, "HARD"), (36, "HARD"))]
    held = simulate_strategy(model, edit)
    monkeypatch.setattr(strategy, "PASS_RATE", ((0.0, 1.0), (10.0, 1.0)))
    free = simulate_strategy(model, edit)
    gap = next(d for d in held["drivers"] if d["driver_number"] == 50)["laps"][-1]["gap_to_leader_s"]
    assert result(held, 50)["new_position"] == 2
    assert gap == pytest.approx(strategy.FOLLOWING_GAP_S, abs=0.01)
    assert result(free, 50)["new_position"] == 1
    assert result(free, 50)["race_time_change_s"] < result(held, 50)["race_time_change_s"]


def test_new_winner_changes_the_laps_of_lapped_cars() -> None:
    race = standard_race()
    # Lapped by car 60 only: finishes shortly after it, one lap down.
    race.car(60, -2.0, [("MEDIUM", 14), ("HARD", 32), ("MEDIUM", LAPS)], grid=-1)
    slow = Race(seed=5)
    slow.car(61, -0.15, [("MEDIUM", 22), ("HARD", LAPS)], laps=LAPS - 1)
    end = race.finish[60][1]
    shift = end + 3.0 - slow.finish[61][1]
    assert shift > 0
    race.car(61, -0.15 + shift / (LAPS - 1), [("MEDIUM", 22), ("HARD", LAPS)], laps=LAPS - 1)
    race.classify()
    model = race.model()
    assert model.supported, model.reason
    assert result(simulate_strategy(model, []), 61)["laps_completed"] == LAPS - 1
    # Three stops make the winner slower: car 61 now starts its last lap in time.
    out = simulate_strategy(model, [change(60, "MEDIUM", (12, "HARD"), (24, "MEDIUM"), (36, "HARD"))])
    assert result(out, 61)["laps_completed"] == LAPS
    assert any(w["code"] == "estimated_lap" and w["driver_number"] == 61 for w in out["warnings"])


# --- Refusals ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("edit", "text"),
    [
        (change(1, "MEDIUM", (20, "MEDIUM")), "2 different dry compounds"),
        (change(1, "MEDIUM"), "2 different dry compounds"),
        (change(1, "MEDIUM", (20, "INTERMEDIATE")), "not a dry compound"),
        (change(1, "", (20, "HARD")), "not a dry compound"),
        (change(1, "MEDIUM", (30, "HARD"), (20, "MEDIUM")), "ascending order"),
        (change(1, "MEDIUM", (20, "HARD"), (20, "MEDIUM")), "ascending order"),
        (change(1, "MEDIUM", (0, "HARD")), "between lap 1 and lap 49"),
        (change(1, "MEDIUM", (50, "HARD")), "between lap 1 and lap 49"),
        (change(1, "MEDIUM", (20.5, "HARD")), "whole lap number"),  # type: ignore[arg-type]
        (change(1, "MEDIUM", (12, "HARD"), (24, "HARD"), (36, "HARD")), "only 2 are allocated"),
        (change(1, "MEDIUM", (46, "HARD")), "not valid beyond"),
        (change(1, "SOFT", (12, "HARD"), (32, "MEDIUM")), "SOFT was not used enough"),
        (change(99, "MEDIUM", (20, "HARD")), "did not take part"),
    ],
)
def test_invalid_strategies_are_refused(dry: strategy.RaceModel, edit: dict[str, Any], text: str) -> None:
    with pytest.raises(StrategyError, match=text):
        simulate_strategy(dry, [edit])


def test_same_driver_twice_is_refused(dry: strategy.RaceModel) -> None:
    with pytest.raises(StrategyError, match="once per scenario"):
        simulate_strategy(dry, [real(dry, 1), real(dry, 1)])


def test_old_tyres_warn_before_they_are_refused(dry: strategy.RaceModel) -> None:
    seen = dry.compounds["MEDIUM"]["max_observed_age"]
    out = simulate_strategy(dry, [change(1, "MEDIUM", (seen + 3, "HARD"))])
    assert [w["code"] for w in out["warnings"] if w["driver_number"] == 1][:1] == ["tyre_age_extrapolated"]


def test_lusail_limit_counts_earlier_laps_of_the_set() -> None:
    stints = [strategy.Stint("MEDIUM", 1, 25, 3), strategy.Stint("HARD", 26, 50, 0)]
    with pytest.raises(StrategyError, match="28 laps. The limit here is 27"):
        strategy.check_rules("X", stints, False, "Lusail")
    strategy.check_rules("X", stints, False, "Suzuka")


def test_sprint_allocation_and_refitted_set() -> None:
    four = [strategy.Stint("MEDIUM", 1 + 10 * k, 10 + 10 * k, 0) for k in range(4)] + [strategy.Stint("HARD", 41, 50, 0)]
    strategy.check_rules("X", four, True, None)
    with pytest.raises(StrategyError, match="only 3 are allocated"):
        strategy.check_rules("X", four, False, None)
    reused = [strategy.Stint("HARD", 1, 1, 0), strategy.Stint("MEDIUM", 2, 2, 0), strategy.Stint("HARD", 3, 20, 0), strategy.Stint("HARD", 21, 50, 1)]
    strategy.check_rules("X", reused, False, None)


def test_pit_loss_always_has_every_key(dry: strategy.RaceModel) -> None:
    race = Race()
    for i in range(6):
        race.car(i + 1, 0.3 * i, [("MEDIUM", LAPS)], grid=0.3 * i)
    race.classify()
    empty = race.model().to_dict()["pit_loss"]
    assert set(empty) == set(dry.to_dict()["pit_loss"])
    assert empty["green_s"] is empty["green_p10"] is empty["green_p90"] is empty["in_lap_share"] is None


def refuse(model: strategy.RaceModel, text: str) -> None:
    assert not model.supported and text in (model.reason or "")
    assert not any(d["editable"] for d in model.public["drivers"])
    with pytest.raises(StrategyError, match="cannot be simulated"):
        simulate_strategy(model, [])


def test_red_flag_race_is_refused() -> None:
    race = standard_race()
    race.message(2000, "RED FLAG - RACE SUSPENDED")
    race.classify()
    refuse(race.model(), "red flag")


def test_red_flag_infringement_or_one_long_repair_is_not_a_red_flag() -> None:
    race = standard_race()
    race.message(2000, "INCIDENT INVOLVING CAR 6 (D06) NOTED - RED FLAG INFRINGEMENT")
    race.message(6000, "CHEQUERED FLAG", "CHEQUERED")
    race.pit.append({"driver_number": 9, "lap_number": 5, "pit_duration": 777.0})
    race.classify()
    assert race.model().supported


def test_wet_race_is_refused() -> None:
    race = standard_race()
    race.car(70, 1.0, [("INTERMEDIATE", 10), ("HARD", LAPS)])
    race.classify()
    refuse(race.model(), "INTERMEDIATE")


def test_unmeasurable_degradation_is_refused() -> None:
    race = standard_race(tyre={"MEDIUM": (0.0, 0.10), "HARD": (0.6, -0.02)})
    race.classify()
    model = race.model()
    refuse(model, "Fewer than two compounds")
    assert "not measurable" in model.compounds["HARD"]["reason"]


def test_everyone_stopping_together_cannot_be_separated() -> None:
    race = Race()
    for i in range(12):
        race.car(i + 1, 0.3 * i, [("MEDIUM", 22), ("HARD", LAPS)], grid=0.3 * i)
    race.classify()
    refuse(race.model(), "cannot be separated from the fuel effect")


def test_unexplained_official_order_is_refused_and_open_case_is_inferred() -> None:
    def build(open_case: bool) -> strategy.RaceModel:
        race = standard_race()
        race.car(20, 2.6, [("MEDIUM", 22), ("HARD", LAPS)], laps=LAPS - 1, noise=0)
        race.car(21, 2.65, [("MEDIUM", 23), ("HARD", LAPS)], laps=LAPS - 1, noise=0)
        first = min((20, 21), key=lambda n: race.finish[n][1])
        if open_case:
            race.message(4000, f"INCIDENT INVOLVING CAR {first} (D{first}) WILL BE INVESTIGATED AFTER THE RACE - YELLOW FLAG")
        race.classify(penalties={first: 10.0})
        return race.model()

    refuse(build(False), "cannot be rebuilt")
    model = build(True)
    assert model.supported
    assert [d["time_correction_source"] for d in model.public["drivers"] if d["time_correction_s"]] == ["inferred_post_race_penalty"]


def test_missing_lap_times_are_surfaced() -> None:
    race = standard_race()
    race.classify()
    for lap in race.laps:
        if lap["driver_number"] == 5 and lap["lap_number"] in (20, 21):
            lap["date_start"] = lap["lap_duration"] = None
    model = race.model()
    row = next(d for d in model.public["drivers"] if d["driver_number"] == 5)
    assert not row["editable"] and "incomplete" in row["editable_reason"]
    assert any(l["gap_to_leader_s"] is None for l in row["laps"])


def test_wrong_lap_start_time_does_not_bend_the_clock() -> None:
    race = standard_race()
    race.classify()
    clean = race.model().crossing
    lap = next(l for l in race.laps if l["driver_number"] == 5 and l["lap_number"] == 14)
    lap["date_start"] = (datetime.fromisoformat(lap["date_start"]) + timedelta(seconds=60)).isoformat()
    assert np.nanmax(np.abs(race.model().crossing - clean)) < 0.01


# --- OpenF1 stint quirks -----------------------------------------------------


def raw(number: int, compound: str, start: int, end: int, age: int) -> dict[str, Any]:
    return {"stint_number": number, "compound": compound, "lap_start": start, "lap_end": end, "tyre_age_at_start": age}


def test_split_set_behind_safety_car_is_merged() -> None:
    rows = [raw(1, "MEDIUM", 1, 20, 0), raw(2, "HARD", 21, 40, 0), raw(3, "HARD", 41, 45, 20), raw(4, "HARD", 46, 60, 25)]
    stints, passages, issue = normalise_stints(rows, [21, 41, 46], 60)
    assert issue is None
    assert [(s.compound, s.lap_start, s.lap_end) for s in stints] == [("MEDIUM", 1, 20), ("HARD", 21, 60)]
    assert passages == [40, 45]


def test_stint_rows_starting_one_lap_early_follow_the_out_lap() -> None:
    stints, _, issue = normalise_stints([raw(1, "MEDIUM", 1, 19, 0), raw(2, "HARD", 20, 50, 0)], [21], 50)
    assert issue is None
    assert [(s.lap_start, s.lap_end, s.age_at_start) for s in stints] == [(1, 20, 0), (21, 50, 0)]


def test_stops_and_tyre_rows_that_disagree_are_reported() -> None:
    assert "no matching pit stop" in (normalise_stints([raw(1, "SOFT", 1, 1, 0), raw(2, "MEDIUM", 2, 50, 0)], [], 50)[2] or "")
    assert "no matching tyre data" in (normalise_stints([raw(1, "SOFT", 1, 50, 0)], [30], 50)[2] or "")


# --- Regression tests of the review round ------------------------------------


def lap_row(out: dict[str, Any], number: int) -> list[dict[str, Any]]:
    return next(d for d in out["drivers"] if d["driver_number"] == number)["laps"]


def simulated(model: strategy.RaceModel, changes: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    """Crossing times of every draw ``[draw, car, lap]``."""
    seen: dict[str, np.ndarray] = {}
    drive = strategy._run

    def spy(model: Any, plans: Any, cross: np.ndarray, *rest: Any) -> None:
        drive(model, plans, cross, *rest)
        seen["cross"] = cross.copy()

    with monkeypatch.context() as patch:
        patch.setattr(strategy, "_run", spy)
        simulate_strategy(model, changes)
    return seen["cross"]


def safety_car_race() -> strategy.RaceModel:
    race = standard_race()
    add_safety_car(race, 36, 40)
    race.classify()
    return race.model()


def test_extra_stop_behind_safety_car_does_not_beat_cars_that_stay_out() -> None:
    model = safety_car_race()
    for lap in (37, 38, 39):
        for number in (2, 4, 6):  # one-stop cars that stay out during the period
            edit = real(model, number)
            edit["stops"] = sorted([*edit["stops"], {"lap": lap, "compound": "MEDIUM"}], key=lambda s: s["lap"])
            row = result(simulate_strategy(model, [edit]), number)
            assert row["position_p10"] >= row["real_position"], (number, lap)


def test_safety_car_lap_time_comes_from_cars_at_the_same_place() -> None:
    starts, seconds = np.array([0.0, 2.0, 60.0]), np.array([160.0, 164.0, 100.0])
    assert strategy._lap_at(np.array([1.0]), starts, seconds)[0] == pytest.approx(162.0)
    assert np.isnan(strategy._lap_at(np.array([200.0]), starts, seconds)[0])


def test_pit_stop_of_a_car_with_bad_tyre_data_is_still_known() -> None:
    race = standard_race()
    for row in race.stints:  # tyre rows of car 3 no longer fit its stops
        if row["driver_number"] == 3 and row["stint_number"] == 2:
            row["lap_start"] = 5
    race.classify()
    model = race.model()
    i = next(i for i, c in enumerate(model.cars) if c.number == 3)
    assert model.cars[i].tyre_issue and 14 not in [s.lap for s in model.cars[i].stops]
    assert model.pit[i, 14] and model.pit[i, 15] and model.pit[i, 34]


def test_pit_row_with_a_wrong_lap_number_follows_its_time_stamp() -> None:
    race = standard_race()
    race.classify()
    before = race.model()
    out_lap = next(l for l in race.laps if l["driver_number"] == 2 and l["is_pit_out_lap"])
    row = next(p for p in race.pit if p["driver_number"] == 2)
    right = row["lap_number"]
    exit_time = datetime.fromisoformat(out_lap["date_start"]) + timedelta(seconds=20)
    row.update(lap_number=30, date=exit_time.isoformat())
    model = race.model()
    i = next(i for i, c in enumerate(model.cars) if c.number == 2)
    assert model.cars[i].pit_laps == [right]
    assert np.array_equal(model.pit, before.pit)


def test_car_in_trouble_under_vsc_does_not_hold_anyone_up() -> None:
    def build(crawl: float) -> strategy.RaceModel:
        race = standard_race()
        rows = {(l["driver_number"], l["lap_number"]): l for l in race.laps}
        starts = {n: datetime.fromisoformat(rows[n, 41]["date_start"]).timestamp() - START.timestamp() for n in race.finish}
        begin = min(starts.values()) + 40
        for n, start in starts.items():
            # Three tenths of the time inside the 60 s period are lost.
            normal_end = start + rows[n, 41]["lap_duration"]
            lost = 0.3 * (min(normal_end + 20, begin + 60) - max(start, begin)) + (crawl if n == 5 else 0.0)
            rows[n, 41]["lap_duration"] += lost
            for lap in range(42, LAPS + 1):
                rows[n, lap]["date_start"] = (datetime.fromisoformat(rows[n, lap]["date_start"]) + timedelta(seconds=lost)).isoformat()
            race.finish[n] = (LAPS, race.finish[n][1] + lost)
        race.message(begin, "VSC DEPLOYED")
        race.message(begin + 60 - strategy.VSC_ENDING_DELAY_S, "VSC ENDING")
        race.classify()
        return race.model()

    normal, crawling = build(0.0), build(30.0)
    i = next(i for i, c in enumerate(crawling.cars) if c.number == 5)
    assert crawling.neutral[i, 41]
    assert crawling.trouble[i, 41]
    # The slowdown of the period itself is not trouble (out-laps are passable anyway).
    assert not (normal.trouble[:, 41] & ~normal.pit[:, 41]).any()


def test_stops_are_matched_in_order_to_the_nearest_lap() -> None:
    match = strategy._match_stops
    assert match([10, 15, 31], [15, 31]) == [None, 0, 1]
    assert match([10, 15, 32], [15, 31]) == [None, 0, 1]
    assert match([10, 16, 31], [15, 31]) == [None, 0, 1]
    assert match([10, 16, 32], [15, 31]) == [None, 0, 1]
    assert match([17], [15, 31]) == [0]
    assert match([15 + strategy.MATCH_MAX_LAPS + 1], [15]) == [None]
    assert match([14, 31, 40], [15, 31]) == [0, 1, None]


def test_order_of_changes_does_not_matter(dry: strategy.RaceModel) -> None:
    edits = [change(3, "MEDIUM", (20, "HARD"), (38, "MEDIUM")), change(1, "MEDIUM", (24, "HARD")), change(6, "MEDIUM", (25, "HARD"))]
    first, second = simulate_strategy(dry, edits), simulate_strategy(dry, edits[::-1])
    assert first["result"] == second["result"] and first["drivers"] == second["drivers"]
    assert sorted(map(str, first["warnings"])) == sorted(map(str, second["warnings"]))


def test_random_numbers_of_a_driver_do_not_depend_on_other_edits(dry: strategy.RaceModel) -> None:
    alone = strategy._plan(dry, change(1, "MEDIUM", (24, "HARD")), [])
    a = strategy._deltas(dry, alone)
    strategy._deltas(dry, strategy._plan(dry, change(3, "MEDIUM", (20, "HARD")), []))
    b = strategy._deltas(dry, strategy._plan(dry, change(1, "MEDIUM", (24, "HARD")), []))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def penalty_model() -> strategy.RaceModel:
    race = standard_race()
    race.car(40, 0.05, [("MEDIUM", 12), ("HARD", 30), ("MEDIUM", LAPS)], extra={31: 5.0}, grid=-1)
    race.message(2000, "FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 40 (D40) - TRACK LIMITS")
    served = next(datetime.fromisoformat(l["date_start"]) for l in race.laps if l["driver_number"] == 40 and l["lap_number"] == 34)
    race.message(served.timestamp() - START.timestamp(), "FIA STEWARDS: PENALTY SERVED - 5 SECOND TIME PENALTY FOR CAR 40 (D40) - TRACK LIMITS")
    race.classify()
    return race.model()


def test_served_penalty_survives_every_strategy() -> None:
    model = penalty_model()
    car = next(c for c in model.cars if c.number == 40)
    assert [s.penalty_s for s in car.stops] == [0.0, 5.0]
    without = [strategy.Stop(s.lap, s.status, s.loss_in, s.loss_out - s.penalty_s) for s in car.stops]
    for stops in ([(12, "HARD")], [(26, "HARD")], [(12, "HARD"), (32, "MEDIUM")], [(12, "HARD"), (43, "MEDIUM")], [(20, "HARD"), (30, "MEDIUM")]):
        totals = []
        for kept in (car.stops, without):
            car.stops, original = kept, car.stops
            plan = strategy._plan(model, change(40, "MEDIUM", *stops), [])
            fixed, green, _ = strategy._deltas(model, plan)
            totals.append(fixed[0].sum() + green[0].sum() + plan.owed)
            car.stops = original
        # With and without the penalty in reality: a kept or moved one cancels
        # out, a removed stop must not refund it. Both mean no difference.
        assert totals[0] == pytest.approx(totals[1], abs=1e-6), stops
    keys = {a["key"] for a in model.to_dict()["assumptions"]}
    assert {"served_penalties", "repairs", "moved_stops"} <= keys


def test_no_edit_keeps_the_real_flag_when_a_lapped_car_has_a_quick_last_lap() -> None:
    race = standard_race()
    race.car(61, 1.9, [("MEDIUM", 22), ("HARD", LAPS)], laps=LAPS - 1)
    last = next(l for l in race.laps if l["driver_number"] == 61 and l["lap_number"] == LAPS - 1)
    begin = datetime.fromisoformat(last["date_start"]).timestamp() - START.timestamp()
    winner = min(t for n, (laps, t) in race.finish.items() if laps == LAPS)
    # Repeating this very short lap would complete the distance before the winner.
    last["lap_duration"] = (winner - begin) / 2 - 1
    race.finish[61] = (LAPS - 1, begin + last["lap_duration"])
    race.classify()
    model = race.model()
    assert model.supported, model.reason
    out = simulate_strategy(model, [])
    assert out["warnings"] == []
    counts = np.array([c.laps for c in model.cars])
    everyone = np.ones(len(counts), dtype=bool)
    assert strategy._finish(model.crossing, counts, everyone, LAPS, everyone, None)[2] == pytest.approx(winner, abs=0.01)
    edited = simulate_strategy(model, [change(2, "MEDIUM", (20, "HARD"))])
    assert not any(w["code"] == "estimated_lap" for w in edited["warnings"])


def test_car_catching_the_queue_is_not_faster_than_catch_up_pace(monkeypatch: pytest.MonkeyPatch) -> None:
    model = safety_car_race()
    edit = real(model, 9)
    edit["stops"] = sorted([*edit["stops"], {"lap": 36, "compound": "HARD"}], key=lambda s: s["lap"])
    i = next(i for i, c in enumerate(model.cars) if c.number == 9)
    lap_time = np.diff(model.crossing, axis=1, prepend=np.nan)
    limit = strategy._catch_up_laps(model, lap_time)[i]
    assert limit > np.nanmedian(lap_time[i, 2:35])
    laps = np.diff(simulated(model, [edit], monkeypatch)[:, i], axis=1)[:, 37:40]
    assert laps.min() >= min(limit, lap_time[i, 38:41].min()) - 1e-6


def track_position(rate: float, monkeypatch: pytest.MonkeyPatch) -> tuple[strategy.RaceModel, dict[str, Any], np.ndarray]:
    """Car 51 undercuts car 50, which is equally quick and stays on its real strategy."""
    monkeypatch.setattr(strategy, "PASS_RATE", ((0.0, rate), (10.0, rate)))
    monkeypatch.setattr(strategy, "_real_passes", lambda real, pit, n: np.zeros((n + 1, len(real), len(real)), dtype=bool))
    race = standard_race()
    race.car(50, -3.0, [("MEDIUM", 24), ("HARD", LAPS)], grid=0.0, noise=0.0)
    race.car(51, -3.0, [("MEDIUM", 24), ("HARD", LAPS)], grid=1.5, noise=0.0)
    race.classify()
    model = race.model()
    edit = [change(51, "MEDIUM", (20, "HARD"))]
    return model, simulate_strategy(model, edit), simulated(model, edit, monkeypatch)


def test_unedited_car_has_to_pass_an_edited_one(monkeypatch: pytest.MonkeyPatch) -> None:
    model, held, cross = track_position(0.0, monkeypatch)
    index = {c.number: i for i, c in enumerate(model.cars)}
    assert result(held, 51)["real_position"] == 2 and result(held, 51)["new_position"] == 1
    assert result(held, 50)["edited"] is False and result(held, 50)["race_time_change_s"] is None
    behind = cross[:, index[50], 26:] - cross[:, index[51], 26:]
    assert behind.min() >= min(strategy.FOLLOWING_GAP_S, 1.0) - 1e-6
    # Nobody else is near: their real times stay exactly as they were.
    for number, i in index.items():
        if number not in (50, 51):
            assert np.array_equal(cross[:, i], np.broadcast_to(model.crossing[i], cross[:, i].shape), equal_nan=True)
    assert np.nanmin(cross[:, index[50]] - model.crossing[index[50]]) >= 0


def test_unedited_car_loses_no_time_when_it_can_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    model, _, cross = track_position(1.0, monkeypatch)
    i = next(i for i, c in enumerate(model.cars) if c.number == 50)
    assert np.array_equal(cross[:, i], np.broadcast_to(model.crossing[i], cross[:, i].shape))


def test_nominal_run_lies_inside_its_own_range(dry: strategy.RaceModel) -> None:
    checked = 0
    for number in range(1, 11):
        for shift in (-3, 2, 4):
            edit = real(dry, number)
            edit["stops"][0]["lap"] += shift
            try:
                row = result(simulate_strategy(dry, [edit]), number)
            except StrategyError:
                continue
            assert row["race_time_change_p10"] <= row["race_time_change_s"] <= row["race_time_change_p90"]
            assert row["position_p10"] <= row["new_position"] <= row["position_p90"]
            checked += 1
    assert checked > 20


def test_nominal_run_is_one_consistent_draw(dry: strategy.RaceModel, monkeypatch: pytest.MonkeyPatch) -> None:
    edit = [change(1, "MEDIUM", (24, "HARD")), change(3, "MEDIUM", (20, "HARD"), (38, "MEDIUM"))]
    cross, out = simulated(dry, edit, monkeypatch), simulate_strategy(dry, edit)
    finish = {r["driver_number"]: r["gap_to_winner_s"] for r in out["result"]}
    gaps = cross[:, :, LAPS] - np.nanmin(cross[:, :, LAPS], axis=1, keepdims=True)
    shown = np.array([lap_row(out, c.number)[-1]["gap_to_leader_s"] for c in dry.cars])
    assert (np.abs(gaps - shown).max(axis=1) < 1e-3).any()
    assert all(finish[c.number] == pytest.approx(g, abs=2e-3) for c, g in zip(dry.cars, shown))


def test_nobody_gets_ahead_of_the_safety_car_on_pit_laps(monkeypatch: pytest.MonkeyPatch) -> None:
    model = safety_car_race()
    leader = np.nanmin(model.crossing, axis=0)
    i = next(i for i, c in enumerate(model.cars) if c.number == 1)
    # Without its stop on lap 32 the car leads by far. It then stops in the queue.
    cross = simulated(model, [change(1, "MEDIUM", (12, "HARD"), (37, "MEDIUM"))], monkeypatch)
    assert (cross[:, i, 37:41] >= leader[37:41] - 1e-6).all()


def test_joining_the_queue_does_not_restore_a_large_old_gap() -> None:
    # Car 1 is 5 s behind car 0, in reality it was 90 s behind.
    previous, now = np.array([[0.0, 4.0]]), np.array([[150.0, 240.0]])
    joined = strategy._join_queue(
        np.array([155.0]), np.array([1]), 1, previous, now, np.zeros((2, 3), dtype=bool), np.array([[90.0, 0.0]]), np.array([0.0, 150.0]),
    )
    assert joined[0] == pytest.approx(155.0)
