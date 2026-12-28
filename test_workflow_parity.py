"""
Breakout-condition parity guard (CI).

Guarantee: EVERY workflow run -- daily scanner, full scanner, 5y backtest,
pullback alert/backtest, touch+PDC alert/backtest -- evaluates the SAME
Phase-1 breakout condition, single-sourced from scanner.py.

Three layers of enforcement:
  1. scanner.py is the ONLY implementation of the Phase-1 anchor window
     (min 90 days, no upper cap) and no stale 180d cap remains anywhere.
  2. Every workflow-invoked strategy script imports its breakout condition
     from scanner.py (directly or via its engine module); workflows may not
     run unaudited scripts.
  3. Behavioural parity: the same synthetic chart (anchor pivot 250 trading
     days old -- beyond the old 180d cap) must produce the identical
     Phase1+2+3 verdict in scanner.py, pullback_5phase.enumerate_5phase_breakouts
     and the backtest_5phase_touch_pdc engine used by the live alert.

Run:  python3 test_workflow_parity.py   (or via pytest)
"""
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from scanner import _is_phase3_breakout_bar, prepare_df  # noqa: E402

# Strategy scripts invoked directly by a workflow that MUST derive their
# breakout from scanner.py.  Pure plumbing (alert_sender.py) is excluded.
WORKFLOW_STRATEGY_SCRIPTS = {
    "daily_scanner.py",            # daily_scanner.yml          -> scan_5phase / check_today_events
    "full_scanner.py",             # full_scanner.yml           -> check_today_events
    "backtest_5y.py",              # backtest_5y.yml            -> scan_5phase
    "pullback_5phase.py",          # pullback_5phase_backtest.yml -> enumerate -> scanner
    "backtest_5phase_touch_pdc.py",  # backtest_5phase_touch_pdc.yml -> scanner
}
# Alert-workflow companions reach scanner through these engine modules:
COMPANIONS = {
    "pullback_5phase_alert.py": "from pullback_5phase import",
    "touch_pdc_5phase_alert.py": "from backtest_5phase_touch_pdc import",
}
# All scripts a workflow is allowed to run (strategy + companions + plumbing).
ALLOWED_WORKFLOW_SCRIPTS = (
    WORKFLOW_STRATEGY_SCRIPTS
    | set(COMPANIONS)
    | {"alert_sender.py"}
)


# ---------------------------------------------------------------------------
# Synthetic chart: flat 99-101 range; unique pivot High 130.0 exactly 250
# trading days before the breakout bar (the old code capped anchor age at
# 180d and could never see this); 10 dry days in the last-90 window;
# Phase-3 breakout bar (Close 132 > 130, VolRatio ~5x, > EMA50); 4a rally.
# ---------------------------------------------------------------------------
def _make_old_anchor_df(n=400):
    i = n - 10
    anchor_idx = i - 250
    assert anchor_idx > 0
    high = np.full(n, 101.0)
    low = np.full(n, 99.0)
    close = np.full(n, 100.0)
    open_ = np.full(n, 100.0)
    vol = np.full(n, 1_000_000.0)
    # 10 isolated dry days (VolRatio < 0.5) inside the last-90 window
    for k in range(i - 90, i - 60, 3):
        vol[k] = 100_000.0
    df = pd.DataFrame({
        "Date": pd.bdate_range("2023-01-02", periods=n),
        "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": vol,
    })
    df.loc[anchor_idx, "High"] = 130.0
    df.loc[anchor_idx, "Close"] = 129.0
    df.loc[i, "Open"] = 128.0
    df.loc[i, "High"] = 132.5
    df.loc[i, "Low"] = 127.5
    df.loc[i, "Close"] = 132.0
    df.loc[i, "Volume"] = 5_000_000.0
    for k in range(1, 4):
        df.loc[i + k, "High"] = 136.0
        df.loc[i + k, "Close"] = 134.0
    return df, i


# ---------------------------------------------------------------- 1. source --
def test_scanner_is_the_only_anchor_implementation():
    src = (REPO / "scanner.py").read_text()
    # the every-90d+-level anchor must exist in BOTH helpers (confirmed + today)
    assert src.count("band = df.iloc[0:i-90]") == 2, (
        "scanner.py must implement the 90d+ level band exactly twice "
        "(_check_breakout_confirmed + _is_phase3_breakout_bar)")
    assert src.count("bmask = (band['High'] > last90_max) & (band['High'] < close_b)") == 2, (
        "the freshness-band anchor rule (deepest 90d+ high cleared by the close, "
        "unbroken by CLOSE for 90d) must appear in both helpers")
    assert src.count("if days_since < 90:") == 2, (
        "anchor-age gate (min 90d) must appear in both helpers")
    # the 180d cap must be gone from the engine entirely
    assert not re.search(r"days_since\s*>\s*180", src), "180d age cap still present"
    assert not re.search(r"i\s*-\s*180", src), "old [i-180:i-90] window still present"
    assert "anchor_window = df.iloc[0:i-90]" not in src, (
        "stale plain-max anchor form still present (must be the freshness-band rule)")


def test_no_module_reimplements_the_anchor_window():
    offenders = []
    for py in sorted(REPO.glob("*.py")):
        if py.name == "scanner.py" or py.name.startswith("test_"):
            continue
        src = py.read_text()
        if re.search(r"iloc\[\s*i\s*-\s*180", src) or \
                re.search(r"days_since\s*[<>]=?\s*180", src):
            offenders.append(py.name)
    assert not offenders, (
        f"Phase-1 anchor logic duplicated outside scanner.py: {offenders}")


def test_all_workflow_strategy_scripts_import_scanner():
    for name in sorted(WORKFLOW_STRATEGY_SCRIPTS):
        src = (REPO / name).read_text()
        assert re.search(r"from scanner import|^import scanner\b", src, re.M), (
            f"{name} (run by a workflow) must import its breakout condition "
            f"from scanner.py -- no private copies allowed")
    for name, marker in COMPANIONS.items():
        src = (REPO / name).read_text()
        assert marker in src, (
            f"{name} must reach the breakout condition via its engine module "
            f"('{marker} ...'), which imports scanner.py")
    assert "_is_phase3_breakout_bar" in (REPO / "pullback_5phase.py").read_text()
    assert "_is_phase3_breakout_bar" in (REPO / "backtest_5phase_touch_pdc.py").read_text()


def test_workflows_only_run_audited_scripts():
    wf_scripts = set()
    for yml in sorted((REPO / ".github" / "workflows").glob("*.yml")):
        wf_scripts |= set(re.findall(r"python ([A-Za-z0-9_]+\.py)", yml.read_text()))
    unexpected = wf_scripts - ALLOWED_WORKFLOW_SCRIPTS
    assert not unexpected, f"workflow runs unaudited script(s): {sorted(unexpected)}"
    missing = ALLOWED_WORKFLOW_SCRIPTS - wf_scripts
    assert not missing, f"audited script(s) never invoked by any workflow: {sorted(missing)}"


def test_workflow_templates_match_live_workflows():
    for tpl in sorted((REPO / "workflow_templates").glob("*.yml")):
        live = REPO / ".github" / "workflows" / tpl.name
        assert live.exists(), f"template {tpl.name} has no live counterpart"
        assert tpl.read_text() == live.read_text(), (
            f"workflow_templates/{tpl.name} drifted from .github/workflows/{tpl.name}")


def test_anchor_history_floor_shared_by_all_backtests():
    """With the Phase-1 anchor age uncapped, loaded history depth IS the
    effective max anchor age. Every backtest engine must load from the same
    scanner.ANCHOR_HISTORY_FLOOR so the breakout condition is identical in
    every workflow run."""
    import scanner as scanner_mod
    assert scanner_mod.ANCHOR_HISTORY_FLOOR == "2019-06-01"
    pb = (REPO / "pullback_5phase.py").read_text()
    assert "ANCHOR_HISTORY_FLOOR" in pb, "pullback backtest must use the shared floor"
    assert 'since="2019-06-01"' not in pb, "pullback backtest has a private floor literal"
    tp = (REPO / "backtest_5phase_touch_pdc.py").read_text()
    assert "ANCHOR_HISTORY_FLOOR" in tp, "touch+PDC backtest must use the shared floor"
    assert "WARMUP_CALENDAR_DAYS" not in tp, "touch+PDC backtest still bounds anchor age via a window-relative warmup"
    for name in ("optimize_5phase_touch_pdc.py", "optimize_5phase_edge_risk.py"):
        src = (REPO / name).read_text()
        assert "ANCHOR_HISTORY_FLOOR" in src, f"{name} must use the shared floor"
        assert "Timedelta(days=550)" not in src, f"{name} still bounds anchor age at 550 days"
    fy = (REPO / "backtest_5y.py").read_text()
    assert "start_date=ANCHOR_HISTORY_FLOOR" in fy, "5y backtest must download history from the shared floor"
    assert "signal_start_ts" in fy, "5y backtest must keep the 5Y report window when loading deeper history"


def test_5y_backtest_never_silently_publishes_stale_sample():
    """sample_1291_trades.csv holds OLD 90-180d-rule trades. The 5y backtest
    must fail loudly on an empty live scan instead of publishing it as a
    fresh report; publishing is opt-in via ALLOW_STALE_SAMPLE=1."""
    src = (REPO / "backtest_5y.py").read_text()
    assert "ALLOW_STALE_SAMPLE" in src, "stale-sample fallback must be env-gated"
    assert "sys.exit(2)" in src, "empty live scan must fail loudly by default"
    yml = (REPO / ".github" / "workflows" / "backtest_5y.yml").read_text()
    assert "allow_stale_sample" in yml, "workflow must expose the opt-in input"
    assert "ALLOW_STALE_SAMPLE: ${{" in yml, "workflow must map the input to the env flag"


# ------------------------------------------------------------ 2. behaviour --
def test_live_scanners_see_5y_history():
    """With the Phase-1 anchor age uncapped, the LIVE discovery window is the
    max live anchor age. All live scanners (daily, full, pullback alert,
    touch+PDC alert) must load >= 5 years via the shared LOOKBACK_YEARS, with
    no private 2y literals."""
    import daily_scanner
    assert daily_scanner.LOOKBACK_YEARS >= 5, (
        "live scanners must load >= 5y so deep anchors are visible live")
    assert "LOOKBACK_YEARS" in (REPO / "full_scanner.py").read_text()
    pb = (REPO / "pullback_5phase_alert.py").read_text()
    tp = (REPO / "touch_pdc_5phase_alert.py").read_text()
    assert "LOOKBACK_YEARS" in pb and "LOOKBACK_YEARS" in tp, (
        "alert scanners must derive their live history window from daily_scanner.LOOKBACK_YEARS")
    assert "2 * 365" not in pb, "pullback alert still has a private 2y window literal"
    assert "days=730" not in tp, "touch+PDC alert still has a private 2y window literal"


def test_pullback_enumeration_parity_with_scanner():
    """pullback_5phase.enumerate_5phase_breakouts (pullback alert+backtest
    workflows) must return exactly what scanner._is_phase3_breakout_bar
    (daily/full scanner workflows) sees -- here, a breakout over an anchor
    250 trading days old (impossible under the removed 180d cap)."""
    from pullback_5phase import enumerate_5phase_breakouts

    df, i = _make_old_anchor_df()
    prep = prepare_df(df)
    bo = _is_phase3_breakout_bar(prep, i)
    assert bo is not None and bo["days_since"] == 250 and bo["anchor_high"] == 130.0

    evs = enumerate_5phase_breakouts("TEST", df, None, 8, 1.5)
    assert evs, "pullback enumeration must find the same breakout as scanner"
    assert len(evs) == 1, f"expected exactly 1 breakout, got {len(evs)}"
    ev = evs[0]
    assert ev.days_since == 250 == bo["days_since"]
    assert ev.anchor_high == 130.0 == bo["anchor_high"]
    assert int(pd.Timestamp(ev.session).value) == int(pd.Timestamp(bo["breakout_date"]).value)


def test_touch_pdc_engine_parity_with_scanner():
    """backtest_5phase_touch_pdc (touch+PDC alert/backtest workflows) must
    count the identical Phase1+2+3 breakout from scanner.py."""
    from backtest_5phase_touch_pdc import TouchPdcParams, backtest_symbol_5phase_touch_pdc

    df, _ = _make_old_anchor_df()
    params = replace(
        TouchPdcParams(),
        dry_thresh=8, vol_break=1.5,
        min_signal_price=0, min_price=0, max_price=0,
        max_dry90=None, allowed_breakout_dows=None,
    )
    funnel = {}
    trades = backtest_symbol_5phase_touch_pdc("TEST", "Test Ltd", df,
                                              params=params, funnel=funnel)
    assert funnel.get("breakouts") == 1, (
        f"engine must see exactly the scanner's breakout, funnel={funnel}")
    assert not trades, "flat follow-through must not complete a PDC entry"


if __name__ == "__main__":
    test_scanner_is_the_only_anchor_implementation()
    test_no_module_reimplements_the_anchor_window()
    test_all_workflow_strategy_scripts_import_scanner()
    test_workflows_only_run_audited_scripts()
    test_workflow_templates_match_live_workflows()
    test_anchor_history_floor_shared_by_all_backtests()
    test_5y_backtest_never_silently_publishes_stale_sample()
    test_live_scanners_see_5y_history()
    test_pullback_enumeration_parity_with_scanner()
    test_touch_pdc_engine_parity_with_scanner()
    print("\nAll 10 workflow-parity tests passed.")
