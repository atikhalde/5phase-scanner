#!/usr/bin/env python3
"""PDF report for the 5-Phase + 2-3 Candle Pullback backtest.

Multi-section research report modelled on the weekly V2 Precision report:
cover dashboard (KPI grid + equity/drawdown), optimization waterfall,
ablation, TP/SL/runner sweeps, entry-filter threshold sweeps, feature
slices, temporal stability, forward horizons, MFE/MAE excursions, live
setups, per-symbol summary, full trade register and methodology.

Charts are optional (matplotlib); tables always render.
"""

from __future__ import annotations

import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

DEFAULT_CAPITAL = 100000.0

INK = colors.HexColor("#1a1a1a")
HEAD = colors.HexColor("#3d4d5c")
BEST = colors.HexColor("#dff0d8")
ZEBRA = colors.HexColor("#f5f7f9")
GRID = colors.HexColor("#b8c2cc")
ACCENT = colors.HexColor("#1f4e79")
NEG = colors.HexColor("#b00020")
POS = colors.HexColor("#0b6623")
BOXBG = colors.HexColor("#eef3f8")


# --------------------------------------------------------------------------- #
#  Small formatting helpers
# --------------------------------------------------------------------------- #
def _pct(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _f(x: Any, nd: int = 2, default: str = "--") -> str:
    """Plain number (prices and counts), or `default` when missing."""
    if x is None:
        return default
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isinf(v):
        return "∞" if v > 0 else "-∞"
    if math.isnan(v):
        return default
    return f"{v:,.{nd}f}"


def _ratio(x: Any, nd: int = 2) -> str:
    """Ratio metric where 999 is the JSON stand-in for infinity (PF, payoff)."""
    v = _pct(x)
    if v <= 0:
        return "0.00"
    if v >= 999.0:
        return "∞"
    return f"{v:,.{nd}f}"


def _sp(x: Any, nd: int = 2, default: str = "--") -> str:
    """Signed percentage of a pre-computed percentage value."""
    if x is None:
        return default
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:+.{nd}f}%"


def _rs(x: Any) -> str:
    v = _pct(x)
    return f"{v:+,.0f}"


_REASON = {"pb_low_close": "pb_low", "trail_stop": "trail", "stop_gap": "gap",
           "both_stop": "both", "time": "time", "stop": "stop", "target": "target",
           "stall_exit": "stall", "trail_close": "trail_c"}


def _reason(x: Any) -> str:
    s = str(x or "")
    return _REASON.get(s, s[:9])


def _esc(s: Any) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _cell(v: Any, style) -> Any:
    """Paragraph for long labels, plain string otherwise."""
    s = str(v)
    return Paragraph(_esc(s), style) if len(s) > 22 else s


# --------------------------------------------------------------------------- #
#  Document chrome
# --------------------------------------------------------------------------- #
class _Ctx:
    """Header/footer context shared by the page callbacks."""

    def __init__(self, title: str, subtitle: str, footer: str):
        self.title = title
        self.subtitle = subtitle
        self.footer = footer
        self.page = 0


def _chrome(canvas, doc, ctx: _Ctx) -> None:
    ctx.page += 1
    w, h = A4
    canvas.saveState()
    # header
    canvas.setFillColor(HEAD)
    canvas.rect(0, h - 15 * mm, w, 15 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 7.6)
    canvas.drawString(14 * mm, h - 9.4 * mm, ctx.title)
    canvas.setFont("Helvetica", 7.2)
    canvas.drawRightString(w - 14 * mm, h - 9.4 * mm, ctx.subtitle)
    # footer
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.4)
    canvas.line(14 * mm, 12 * mm, w - 14 * mm, 12 * mm)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.setFont("Helvetica", 6.6)
    canvas.drawString(14 * mm, 7.6 * mm, ctx.footer)
    canvas.setFont("Helvetica-Bold", 7.2)
    canvas.drawRightString(w - 14 * mm, 7.6 * mm, f"Page {ctx.page}")
    canvas.restoreState()


def _styles():
    ss = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold",
                                fontSize=17, leading=20, alignment=0, textColor=INK,
                                spaceAfter=2),
        "Sub": ParagraphStyle("s", parent=ss["Normal"], fontName="Helvetica", fontSize=7.6,
                              leading=10, textColor=colors.HexColor("#333333")),
        "H1": ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold",
                             fontSize=11.5, leading=13.5, textColor=ACCENT,
                             spaceBefore=9, spaceAfter=5, keepWithNext=True),
        "H2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold",
                             fontSize=9.2, leading=11, textColor=INK,
                             spaceBefore=7, spaceAfter=3.5, keepWithNext=True),
        "Normal": ParagraphStyle("n", parent=ss["Normal"], fontName="Helvetica",
                                 fontSize=7.8, leading=10.2, textColor=INK),
        "Small": ParagraphStyle("sm", parent=ss["Normal"], fontName="Helvetica",
                                fontSize=6.6, leading=8.6, textColor=colors.HexColor("#444444")),
        "Cell": ParagraphStyle("c", parent=ss["Normal"], fontName="Helvetica",
                               fontSize=6.4, leading=7.4, textColor=INK),
        "BoxH": ParagraphStyle("bh", parent=ss["Normal"], fontName="Helvetica-Bold",
                               fontSize=7.2, leading=9, textColor=colors.white),
        "Box": ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica",
                              fontSize=6.5, leading=8.2, textColor=INK),
    }


# --------------------------------------------------------------------------- #
#  Table factory
# --------------------------------------------------------------------------- #
def _mk_table(headers: list[str], rows: list[list[Any]], widths: list[float],
              styles, best_idx: int | None = None, font_size: float = 6.4,
              align_left: tuple[int, ...] = (0,)) -> Table:
    """Every cell is a Paragraph so long values wrap instead of bleeding into
    the neighbouring column (plain strings are not clipped by reportlab)."""
    from reportlab.lib.enums import TA_LEFT, TA_RIGHT

    head_st = ParagraphStyle("hd", parent=styles["Cell"], textColor=colors.white,
                             fontSize=font_size, leading=font_size + 1.2, alignment=TA_LEFT)
    left_st = ParagraphStyle("cl", parent=styles["Cell"], fontSize=font_size,
                             leading=font_size + 1.2, alignment=TA_LEFT)
    right_st = ParagraphStyle("cr", parent=styles["Cell"], fontSize=font_size,
                              leading=font_size + 1.2, alignment=TA_RIGHT)
    data: list[list[Any]] = [[Paragraph(f"<b>{_esc(h)}</b>", head_st) for h in headers]]
    for r in rows:
        out: list[Any] = []
        for i, v in enumerate(r):
            st = left_st if i in align_left else right_st
            out.append(Paragraph(_esc(v), st))
        data.append(out)
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4a5663")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 1.3),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.25, GRID),
        ("TOPPADDING", (0, 0), (-1, -1), 1.7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.7),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.6),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            cmds.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    if best_idx is not None and 0 < best_idx < len(data):
        cmds.append(("BACKGROUND", (0, best_idx), (-1, best_idx), BEST))
    t.setStyle(TableStyle(cmds))
    return t


def _best_index(rows: list[dict[str, Any]], min_n: int = 15, key: str = "expectancy_net") -> int | None:
    """Row index (1-based, header offset) of the top-expectancy config with N >= min_n."""
    best, best_i = None, None
    for i, r in enumerate(rows, start=1):
        n = int(r.get("n_closed") or 0)
        if n < min_n:
            continue
        v = _pct(r.get(key))
        if best is None or v > best:
            best, best_i = v, i
    if best_i is None:  # relax the sample floor rather than lose the highlight
        for i, r in enumerate(rows, start=1):
            if int(r.get("n_closed") or 0) >= 5:
                v = _pct(r.get(key))
                if best is None or v > best:
                    best, best_i = v, i
    return best_i


# Standard metric columns used by every study table.
METRIC_HEADERS = ["Slice / Filter", "Trades", "Win%", "BE Win%", "Edge", "Exp%", "Exp(R)",
                  "AvgWin%", "AvgLoss%", "Payoff", "PF", "TP Hit%", "SL Hit%", "Med Hold",
                  "IS ≤23", "OOS ≥24"]
METRIC_WIDTHS = [103, 26, 25, 26, 27, 28, 27, 29, 29, 26, 25, 27, 26, 25, 28, 28]


def _metric_row(r: dict[str, Any]) -> list[Any]:
    n = int(r.get("n_closed") or 0)
    if n == 0:
        return [r.get("label", ""), 0] + ["--"] * (len(METRIC_HEADERS) - 2)
    return [
        r.get("label", ""), n,
        f"{_pct(r.get('win_rate')):.1f}%",
        f"{_pct(r.get('be_win_rate')):.1f}%",
        f"{_pct(r.get('edge_pts')):+.1f}p",
        _sp(r.get("expectancy_net")),
        f"{_pct(r.get('expectancy_r')):+.2f}R",
        _sp(r.get("avg_win")),
        _sp(r.get("avg_loss")),
        _ratio(r.get("payoff"), 2),
        _ratio(r.get("profit_factor"), 2),
        f"{_pct(r.get('tp_hit_pct')):.1f}%",
        f"{_pct(r.get('sl_hit_pct')):.1f}%",
        f"{_pct(r.get('median_hold'), 0):.0f}d",
        _sp(r.get("is_exp")),
        _sp(r.get("oos_exp")),
    ]


def _metric_block(title: str, rows: list[dict[str, Any]], styles, note: str | None = None,
                  best: int | None = None) -> list[Any]:
    out: list[Any] = [Paragraph(_esc(title), styles["H2"])]
    if note:
        out.append(Paragraph(_esc(note), styles["Small"]))
        out.append(Spacer(1, 1.5))
    if not rows:
        out.append(Paragraph("no qualifying setups", styles["Small"]))
        return out
    t = _mk_table(METRIC_HEADERS, [_metric_row(r) for r in rows], METRIC_WIDTHS, styles,
                  best_idx=_best_index(rows) if best is None else best, font_size=5.6)
    out.append(t)
    out.append(Spacer(1, 4))
    return out


# --------------------------------------------------------------------------- #
#  Charts
# --------------------------------------------------------------------------- #
def _equity_chart(portfolio: dict[str, Any], path: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    eq = portfolio.get("equal") or []
    rk = portfolio.get("risk") or []
    if not eq:
        return None
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.4, 4.5), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.1], "hspace": 0.08})
    x = list(range(1, len(eq) + 1))
    ax1.plot(x, [v / 1e5 for v in eq], color="#1f4e79", lw=1.5,
             label=f"Equal-Slot 5x1L (Rs {portfolio.get('equal_final', 0)/1e5:.2f}L | "
                   f"CAGR {portfolio.get('equal_cagr', 0):+.1f}% | DD {portfolio.get('equal_dd', 0):.1f}%)")
    ax1.plot(x, [v / 1e5 for v in rk], color="#2e8b57", lw=1.4, ls="-.",
             label=f"Risk-Sized 1.25%R (Rs {portfolio.get('risk_final', 0)/1e5:.2f}L | "
                   f"CAGR {portfolio.get('risk_cagr', 0):+.1f}% | DD {portfolio.get('risk_dd', 0):.1f}%)")
    ax1.axhline(portfolio.get("start", 5e5) / 1e5, color="#999999", lw=0.8, ls=":")
    ax1.set_ylabel("Rs Lakhs", fontsize=8)
    ax1.legend(fontsize=6.8, loc="upper left", framealpha=0.9)
    ax1.grid(alpha=0.25, lw=0.6)
    ax1.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    dd = portfolio.get("dd_equal") or []
    dd2 = portfolio.get("dd_risk") or []
    ax2.fill_between(x, dd, 0, color="#c0392b", alpha=0.35, lw=0)
    ax2.plot(x, dd2, color="#7f8c8d", lw=0.8, ls="-")
    ax2.set_ylabel("DD %", fontsize=8)
    ax2.set_xlabel("Resolved trade sequence", fontsize=8)
    ax2.grid(alpha=0.25, lw=0.6)
    ax2.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def _dist_chart(df: pd.DataFrame, path: Path) -> Path | None:
    closed = df[df["status"] == "closed"].dropna(subset=["net_pct"]) if "status" in df else df
    if closed.empty:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 2.5))
    nets = closed["net_pct"].astype(float)
    ax1.hist(nets, bins=min(14, max(5, len(nets) // 2)), color="#1f4e79", alpha=0.85, edgecolor="white")
    ax1.axvline(0, color="#333333", lw=0.9)
    ax1.axvline(float(nets.mean()), color="#c0392b", lw=1.1, ls="--",
                label=f"mean {nets.mean():+.2f}%")
    ax1.set_title("Net return per trade (%)", fontsize=8)
    ax1.legend(fontsize=6.5)
    ax1.grid(alpha=0.2, lw=0.6)
    ax1.tick_params(labelsize=6.5)
    rs = closed["r_multiple"].astype(float).dropna() if "r_multiple" in closed else pd.Series(dtype=float)
    if len(rs):
        ax2.hist(rs, bins=min(14, max(5, len(rs) // 2)), color="#2e8b57", alpha=0.85, edgecolor="white")
        ax2.axvline(0, color="#333333", lw=0.9)
        ax2.axvline(float(rs.mean()), color="#c0392b", lw=1.1, ls="--",
                    label=f"mean {rs.mean():+.2f}R")
        ax2.legend(fontsize=6.5)
    ax2.set_title("R-multiple per trade", fontsize=8)
    ax2.grid(alpha=0.2, lw=0.6)
    ax2.tick_params(labelsize=6.5)
    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path



def _kpi_from_df(df: pd.DataFrame, capital: float) -> dict[str, Any]:
    """Rebuild the headline KPI block straight from the trade register."""
    if "status" not in df:
        return {}
    closed = df[df["status"] == "closed"].dropna(subset=["net_pct"])
    if closed.empty:
        return {"n_closed": 0, "n_active": int((df["status"] == "active").sum())}
    nets = [float(v) for v in closed["net_pct"]]
    wins = [v for v in nets if v > 0]
    losses = [v for v in nets if v <= 0]
    aw = statistics.fmean(wins) if wins else 0.0
    al = statistics.fmean(losses) if losses else 0.0
    payoff = aw / abs(al) if al else 0.0
    pf = sum(wins) / abs(sum(losses)) if losses else 999.0
    rs = [float(v) for v in closed.get("r_multiple", pd.Series(dtype=float)).dropna()]
    yrs = closed["entry_session"].astype(str).str[:4].astype(int)
    is_nets = [float(v) for v, y in zip(nets, yrs) if y <= 2023]
    oos_nets = [float(v) for v, y in zip(nets, yrs) if y >= 2024]
    risks = [float(v) for v in closed.get("risk_pct", pd.Series(dtype=float)).dropna()]
    bw = bl = cw = cl = 0
    for v in [float(x) for x in closed.sort_values("exit_session")["net_pct"]]:
        if v > 0:
            cw += 1
            cl = 0
            bw = max(bw, cw)
        else:
            cl += 1
            cw = 0
            bl = max(bl, cl)
    from pullback_5phase import _risk_stats, portfolio_curves  # local import: avoid a cycle at import time
    stats = _risk_stats(nets)

    class _T:  # minimal duck-type for portfolio_curves
        def __init__(self, r):
            self.status = "closed"
            self.net_pct = float(r["net_pct"])
            self.risk_pct = float(r.get("risk_pct") or 1.0)
            self.exit_session = str(r.get("exit_session") or "")
            self.entry_session = str(r.get("entry_session") or "")
            self.symbol = str(r.get("symbol") or "")

    port = portfolio_curves([_T(r) for _, r in closed.iterrows()], capital)
    return {
        "n_closed": len(nets), "n_active": int((df["status"] == "active").sum()),
        "win_rate": len(wins) / len(nets) * 100.0, "avg_win": aw, "avg_loss": al,
        "expectancy_net": statistics.fmean(nets),
        "expectancy_r": statistics.fmean(rs) if rs else 0.0,
        "profit_factor": pf, "payoff": payoff,
        "median_hold": statistics.median(float(v) for v in closed["sessions_held"]) if "sessions_held" in closed else 0.0,
        "is_exp": statistics.fmean(is_nets) if is_nets else 0.0,
        "oos_exp": statistics.fmean(oos_nets) if oos_nets else 0.0,
        "avg_risk_pct": statistics.fmean(risks) if risks else 0.0,
        "big_15_pct": sum(1 for v in nets if v >= 15.0) / len(nets) * 100.0,
        "big_25_pct": sum(1 for v in nets if v >= 25.0) / len(nets) * 100.0,
        "loss_gt5_pct": sum(1 for v in nets if v <= -5.0) / len(nets) * 100.0,
        "total_pnl": sum(capital * v / 100.0 for v in nets),
        "avg_pnl": sum(capital * v / 100.0 for v in nets) / len(nets),
        "streaks": (bw, bl), "portfolio": port, **stats,
    }


# --------------------------------------------------------------------------- #
#  Main builder
# --------------------------------------------------------------------------- #
def build_pullback_pdf(df: pd.DataFrame, out_path: str | Path,
                       params_meta: dict[str, Any] | None = None,
                       summary_meta: dict[str, Any] | None = None,
                       optimization_grids: dict[str, Any] | None = None,
                       capital: float = DEFAULT_CAPITAL,
                       study: dict[str, Any] | None = None) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params_meta = params_meta or {}
    summary_meta = summary_meta or {}
    grids = optimization_grids or {}
    study = study or {}
    styles = _styles()
    kpi = dict(study.get("kpi") or {}) or _kpi_from_df(df, capital)

    closed_df = df[df["status"] == "closed"].dropna(subset=["net_pct"]) if "status" in df else df
    active_df = df[df["status"] == "active"] if "status" in df else df.iloc[0:0]
    nets = [float(v) for v in closed_df["net_pct"].astype(float)] if len(closed_df) else []

    preset = str(params_meta.get("preset_name", "v2_exact")).upper()
    n_sym = summary_meta.get("n_symbols", 0)
    n_ev = summary_meta.get("n_events", 0)
    entry_bars = params_meta.get("entry_bars") or [2, 3]
    bars_s = ", ".join(str(int(b)) for b in entry_bars)

    win_rate = _pct(kpi.get("win_rate")) if kpi else (100.0 * sum(1 for v in nets if v > 0) / len(nets) if nets else 0.0)
    exp_net = _pct(kpi.get("expectancy_net")) if kpi else (statistics.fmean(nets) if nets else 0.0)
    exp_r = _pct(kpi.get("expectancy_r")) if kpi else 0.0
    pf = _pct(kpi.get("profit_factor")) if kpi else 0.0
    payoff = _pct(kpi.get("payoff")) if kpi else 0.0
    aw = _pct(kpi.get("avg_win")) if kpi else 0.0
    al = _pct(kpi.get("avg_loss")) if kpi else 0.0
    be_wr = (1.0 / (1.0 + payoff) * 100.0) if payoff > 0 and math.isfinite(payoff) else 0.0
    best_net = max(nets) if nets else 0.0
    worst_net = min(nets) if nets else 0.0
    med_hold = _pct(kpi.get("median_hold")) if kpi else 0.0
    is_exp = _pct(kpi.get("is_exp")) if kpi else 0.0
    oos_exp = _pct(kpi.get("oos_exp")) if kpi else 0.0
    avg_risk = _pct(kpi.get("avg_risk_pct")) if kpi else 0.0
    big15 = _pct(kpi.get("big_15_pct")) if kpi else 0.0
    big25 = _pct(kpi.get("big_25_pct")) if kpi else 0.0
    loss5 = _pct(kpi.get("loss_gt5_pct")) if kpi else 0.0
    tstat = _pct(kpi.get("tstat")) if kpi else 0.0
    skew = _pct(kpi.get("skew")) if kpi else 0.0
    kurt = _pct(kpi.get("kurt")) if kpi else 0.0
    sharpe = _pct(kpi.get("sharpe")) if kpi else 0.0
    sortino = _pct(kpi.get("sortino")) if kpi else 0.0
    pf_fixed = _pct(kpi.get("total_pnl")) if kpi else 0.0
    avg_pnl = _pct(kpi.get("avg_pnl")) if kpi else 0.0
    streaks = kpi.get("streaks") or (0, 0)
    portfolio = kpi.get("portfolio") or {}
    sym_traded = int(closed_df["symbol"].nunique()) if len(closed_df) else 0

    ctx = _Ctx(
        title="5-PHASE BREAKOUT · 2-3 CANDLE PULLBACK — V2 BACKTEST & OPTIMIZATION",
        subtitle=f"Preset {preset} | {len(closed_df)} resolved + {len(active_df)} active | "
                 f"{n_sym:,} symbols | {n_ev:,} cycles",
        footer="Point-in-Time Research · 5-phase Phase1-3 anchor + weekly-ported 2-3 candle pullback · "
               "Gap-aware conservative fills net of 0.22% round-trip cost",
    )

    story: list[Any] = []

    # ---------------------------------------------------------------- cover
    story.append(Paragraph(
        f"5-PHASE BREAKOUT (2-3 CANDLE PULLBACK) — BACKTEST &amp; OPTIMIZATION REPORT [{preset}]",
        styles["Title"]))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%d-%b-%Y %H:%M')} &nbsp;·&nbsp; "
        f"Universe scanned: <b>{n_sym:,}</b> symbols &nbsp;·&nbsp; "
        f"<b>{n_ev:,}</b> 5-phase breakout cycles &nbsp;·&nbsp; "
        f"Setups: <b>{len(closed_df)} resolved + {len(active_df)} active</b> &nbsp;·&nbsp; "
        f"Sizing: Rs {capital:,.0f}/trade &nbsp;·&nbsp; Round-Trip Cost: "
        f"{_f(params_meta.get('round_trip_cost_pct'), 2)}%",
        styles["Sub"]))
    story.append(Spacer(1, 6))

    # config box (4 quadrants)
    cfg = [
        ("Stage-1 &amp; Entry Point",
         f"5-phase Phase1-3 gate (anchor = deepest 90d+ high cleared by close & 90d-fresh, "
         f"Dry90 ≥ {params_meta.get('dry_thresh', 8)}, "
         f"Vol ≥ {params_meta.get('vol_break', 1.5)}×, Close &gt; EMA50) → mode={params_meta.get('entry_mode', 'turn')} "
         f"strictly on candles ({bars_s}) (green close, CLV ≥ {_f(params_meta.get('min_turn_clv'), 2)}, "
         f"TurnVol ≥ {_f(params_meta.get('min_turn_vol_ratio'), 2)}× PB Vol)"),
        ("Conviction &amp; Regime",
         (f"Rally &gt; breakout ×{_f(params_meta.get('rally_mult'), 2)} "
          f"({'by entry' if params_meta.get('require_rally_by_entry', True) else 'within 7d'}), "
          if params_meta.get('require_rally', True) else "No Phase-4a rally rule (weekly V2), ")
         + f"52W required={bool(params_meta.get('require_52w'))}, "
         f"Breadth &gt;EMA50 ≥ {_f(params_meta.get('min_market_breadth_pct'), 0)}%, "
         f"ATR% in [{_f(params_meta.get('min_atr_pct'), 1)}%, {_f(params_meta.get('max_atr_pct'), 1)}%], "
         f"PB depth ≤ {_f(params_meta.get('max_pullback_atr'), 1)}× ATR, "
         f"PB Vol ≤ {_f(params_meta.get('max_pb_vol_ratio'), 2)}× breakout, "
         f"undercut ≤ {_f(params_meta.get('max_undercut_anchor_pct'), 1)}%"),
        ("Small-Loss SL",
         f"tight_struct (ATR×{_f(params_meta.get('stop_atr_mult'), 2)}, max_risk ≤ "
         f"{_f(params_meta.get('max_risk_pct'), 1)}%, Close&lt;PB={bool(params_meta.get('close_below_pb_low_exit'))}, "
         f"Stall={int(params_meta.get('stall_bars') or 0)}d)"),
        ("Big-Winner Exit",
         f"{int(_pct(params_meta.get('scale_out_weight')) * 100)}% @ +{_f(params_meta.get('scale_out_r'), 2)}R "
         f"(runner SL → {_f(params_meta.get('post_scale_stop_r'), 2)}R) + "
         f"{int(100 - _pct(params_meta.get('scale_out_weight')) * 100)}% Chandelier "
         f"({_f(params_meta.get('chandelier_atr_mult'), 1)}× ATR after +"
         f"{_f(params_meta.get('trail_activate_r'), 1)}R, {int(params_meta.get('time_stop_sessions') or 0)}d cap)"),
    ]
    cw = [42 * mm, 42 * mm, 42 * mm, 42 * mm]
    box = Table(
        [[Paragraph(t, styles["BoxH"]) for t, _ in cfg],
         [Paragraph(v, styles["Box"]) for _, v in cfg]],
        colWidths=cw, hAlign="LEFT")
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("BACKGROUND", (0, 1), (-1, 1), BOXBG),
        ("BOX", (0, 0), (-1, -1), 0.4, ACCENT),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.4),
    ]))
    story.append(box)
    story.append(Spacer(1, 7))

    # ------------------------------------------------------- 1. KPI dashboard
    story.append(Paragraph("1. PORTFOLIO KPIs, WIN-RATE ACCURACY, BIG WINNERS &amp; SMALL-LOSS DASHBOARD",
                           styles["H1"]))
    kpi_pairs = [
        ("Resolved / Active", f"{len(closed_df)} / {len(active_df)}",
         "Win Rate (Accuracy)", f"{win_rate:.2f}%"),
        ("Net Expectancy", f"{exp_net:+.2f}% ({exp_r:+.2f}R)",
         "Break-Even Win%", f"{be_wr:.2f}% (Edge {win_rate - be_wr:+.2f} pts)"),
        ("Profit Factor / Payoff", f"{_ratio(pf, 2)} / {_ratio(payoff, 2)}x",
         "IS (≤23) vs OOS (≥24)", f"{is_exp:+.2f}% vs {oos_exp:+.2f}%"),
        ("Big Winners (≥15% / ≥25%)", f"{big15:.1f}% / {big25:.1f}% (Best {best_net:+.1f}%)",
         "Avg Win / Avg Loss", f"{aw:+.2f}% / {al:+.2f}%"),
        ("Small-Loss Control", f"1R={avg_risk:.2f}% | Worst {worst_net:.2f}% | ≤-5%: {loss5:.1f}%",
         "t-stat / Skew / Kurt", f"{tstat:.2f} / {skew:+.2f} / {kurt:+.2f}"),
        ("Sharpe / Sortino (approx)", f"{sharpe:.2f} / {sortino:.2f}",
         "Win / Loss Streak", f"{streaks[0]}W / {streaks[1]}L (Med {med_hold:.0f}d)"),
        ("Fixed Net PnL (1L/tr)", f"Rs {pf_fixed:+,.0f} (avg Rs {avg_pnl:+,.0f})",
         "Symbols Traded", f"{sym_traded}"),
        ("Equal-Slot (5×1L) Eq",
         f"Rs {_pct(portfolio.get('equal_final')):,.0f} (CAGR {_pct(portfolio.get('equal_cagr')):+.1f}%, "
         f"DD {_pct(portfolio.get('equal_dd')):.1f}%)",
         "Risk-Sized (1.25%R) Eq",
         f"Rs {_pct(portfolio.get('risk_final')):,.0f} (CAGR {_pct(portfolio.get('risk_cagr')):+.1f}%, "
         f"DD {_pct(portfolio.get('risk_dd')):.1f}%)"),
    ]
    kdata = [[Paragraph(f"<b>{_esc(a)}</b>", styles["Cell"]), b,
              Paragraph(f"<b>{_esc(c)}</b>", styles["Cell"]), d] for a, b, c, d in kpi_pairs]
    ktab = Table(kdata, colWidths=[42 * mm, 44 * mm, 42 * mm, 44 * mm], hAlign="LEFT")
    ktab.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 6.5),
        ("LEADING", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("ALIGN", (3, 0), (3, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.3, GRID),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8edf2")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#e8edf2")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(ktab)
    story.append(Spacer(1, 6))

    # equity chart
    chart_dir = out_path.parent
    eq_path = _equity_chart(portfolio, chart_dir / "_pb_equity.png") if portfolio.get("equal") else None
    if eq_path and eq_path.exists():
        story.append(Paragraph(
            f"Compounded Swing Portfolio Equity &amp; Underwater Drawdown "
            f"(initial Rs {_pct(portfolio.get('start')):,.0f}, 5 max concurrent slots)", styles["H2"]))
        story.append(Image(str(eq_path), width=182 * mm, height=87 * mm))

    # --------------------------------------------- 1.1 headline read (plain English)
    exits = (closed_df["exit_reason"].value_counts().to_dict()
             if "exit_reason" in getattr(closed_df, "columns", []) else {})
    exit_bits = " · ".join(f"{_reason(k)} {v}" for k, v in
                           sorted(exits.items(), key=lambda kv: -kv[1])[:4]) if exits else "n/a"
    wf_rows = {str(r.get("label", ""))[:2]: r for r in (study.get("waterfall") or [])}
    s5_worst = _pct((wf_rows.get("S5") or {}).get("worst_net"))
    s4_worst = _pct((wf_rows.get("S4") or {}).get("worst_net"))
    s4_loss = _pct((wf_rows.get("S4") or {}).get("avg_loss"))
    bullets = [
        f"<b>The edge is accuracy, not forecasting.</b> {win_rate:.1f}% of the {len(closed_df)} resolved "
        f"setups reached a good exit against a {be_wr:.1f}% break-even bar implied by the "
        f"{_ratio(payoff, 2)}x payoff, so the average trade is {exp_net:+.2f}% "
        f"({exp_r:+.2f}R) net of {_f(params_meta.get('round_trip_cost_pct'), 2)}% round-trip cost.",
        f"<b>Downside is engineered, upside is left open.</b> Worst trade {worst_net:+.2f}% and average "
        f"loss {al:+.2f}% (both capped by the tight-structure SL), while the top "
        f"{big15:.1f}% of trades ran ≥+15% and the biggest made {best_net:+.2f}%. Exits were "
        f"{exit_bits}; median hold {med_hold:.0f} sessions.",
        f"<b>What is proven and what is not.</b> In-sample (≤2023) expectancy is {is_exp:+.2f}% but "
        f"2024-onward is only {oos_exp:+.2f}% with a t-stat of {tstat:.2f} on N={len(closed_df)} — "
        f"directionally sound, statistically thin. Treat position size as exploratory, not a promise.",
    ]
    if s4_worst and s5_worst:
        bullets[1] += (f" The small-loss SL step is what did it: average loss went {s4_loss:+.2f}% → "
                       f"{al:+.2f}% and the worst trade {s4_worst:+.2f}% → {s5_worst:+.2f}% (see S4→S5, page 2).")
    hdata = [[Paragraph("<b>1.1 Headline read</b> — the whole study in three sentences", styles["H2"])]]
    hdata += [[Paragraph(f"• {b}", styles["Small"])] for b in bullets]
    htab = Table(hdata, colWidths=[182 * mm], hAlign="LEFT")
    htab.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.6, ACCENT),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f8fb")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(Spacer(1, 7))
    story.append(htab)
    story.append(PageBreak())

    # --------------------------------------------------- 2. Waterfall + laws
    story.append(Paragraph("2. V1 → V2 FORENSIC WATERFALL &amp; EXACT BAR-BY-BAR OPTIMIZATION GRIDS",
                           styles["H1"]))
    story.append(Paragraph(
        "Every table below runs exact bar-by-bar simulations across the identical set of 5-phase "
        "breakout cycles (net of the configured round-trip cost, gap-aware conservative stop priority). "
        "<b>Green</b> marks the top-expectancy configuration with N ≥ 15. Steps marked <b>†</b> leave the "
        "Phase-4a rally window open for 7 sessions, so they look ahead and are attribution-only — from "
        "S4 onward the rally must confirm by the entry bar and the numbers are live-honest.", styles["Small"]))
    story.append(Spacer(1, 3))

    wf = study.get("waterfall") or []
    if wf:
        story.append(Paragraph("2.0 Step-by-step optimization attribution: V1 baseline → V2 precision model",
                               styles["H2"]))
        story.append(_mk_table(METRIC_HEADERS, [_metric_row(r) for r in wf], METRIC_WIDTHS,
                               styles, best_idx=None, font_size=5.6))
        story.append(Spacer(1, 4))

    abl = study.get("ablation") or grids.get("ablation") or []
    if abl:
        story += _metric_block("2.1 Entry mode × stop mode × conviction ablation (same breakout cycles)", abl, styles)

    tp = study.get("tp_sweep") or []
    if tp:
        story += _metric_block(
            "2.2 Take-profit & asymmetric Chandelier runner sweep", tp, styles,
            note=f"Single-lot and two-tranche exits on the same small-loss SL "
                 f"({len(tp)} configurations).")

    sl = study.get("sl_sweep") or []
    if sl:
        story += _metric_block("2.3 Stop-loss & small-loss structural protection sweep", sl, styles)

    rn = study.get("runner_sweep") or []
    if rn:
        story += _metric_block("2.4 Runner protection vs breakeven choke sensitivity", rn, styles)

    # -------------------------------------------- 3. entry filter threshold sweeps
    story.append(Paragraph("3. ENTRY FILTER THRESHOLD SWEEPS &amp; FEATURE SLICING (OPTIMIZATION TOOLKIT)",
                           styles["H1"]))
    story.append(Paragraph(
        "3.1–3.10 slice the <b>causal V1 base</b> sample (k=2,3 turn entries with the rally confirmed "
        "by the entry bar, before the V2 conviction filters) so each bucket rests on a wider sample; "
        "3.11–3.18 re-run the full engine with one threshold moved at a time; 3.18 is the "
        "breakout-low floor tolerance ported from the weekly repo\u2019s <i>v2_buffered</i> preset.", styles["Small"]))
    story.append(Spacer(1, 3))
    slices = study.get("slices") or {}
    for name, rows in slices.items():
        story += _metric_block(name, rows, styles)
    thresholds = study.get("thresholds") or {}
    for name, rows in thresholds.items():
        story += _metric_block(name, rows, styles)


    # ------------------------------------------------- 4. temporal & excursions
    story.append(Paragraph("4. TEMPORAL STABILITY, SEASONALITY, EXIT PATHS &amp; MFE/MAE EXCURSIONS",
                           styles["H1"]))
    temporal = study.get("temporal") or {}
    for name, rows in temporal.items():
        story += _metric_block(name, rows, styles)

    hz = study.get("horizons") or []
    if hz:
        story.append(Paragraph("4.3 Fixed-horizon forward returns (net, from entry close)", styles["H2"]))
        hdr = ["Horizon", "Setups", "Win%", "Mean Net%", "Median Net%", "P25%", "P75%", "Best%", "Worst%"]
        rows = [[h["label"], h["n"], f"{h['win_rate']:.1f}%", _sp(h["mean"]), _sp(h["median"]),
                 _sp(h["p25"]), _sp(h["p75"]), _sp(h["best"]), _sp(h["worst"])] for h in hz]
        story.append(_mk_table(hdr, rows, [30 * mm, 16 * mm, 16 * mm, 21 * mm, 23 * mm, 18 * mm, 18 * mm, 18 * mm, 18 * mm],
                               styles, align_left=(0,)))
        story.append(Spacer(1, 4))

    exc = study.get("excursions") or []
    if exc:
        story.append(Paragraph("4.4 Excursion distribution (MFE / MAE by cohort)", styles["H2"]))
        hdr = ["Excursion", "Cohort", "n", "P10", "P25", "Median", "Mean", "P75", "P90"]
        rows = [[e["label"], e["cohort"], e["n"], _sp(e["p10"]), _sp(e["p25"]),
                 _sp(e["median"]), _sp(e["mean"]), _sp(e["p75"]), _sp(e["p90"])] for e in exc]
        story.append(_mk_table(hdr, rows, [40 * mm, 26 * mm, 12 * mm, 17 * mm, 17 * mm, 18 * mm, 18 * mm, 17 * mm, 17 * mm],
                               styles, align_left=(0, 1)))

    # ------------------------------------- 5. active setups, winners, symbols
    story.append(Paragraph("5. ACTIVE / LIVE SETUPS AT CUTOFF, TOP WINNERS &amp; SYMBOL SUMMARY", styles["H1"]))
    story.append(Paragraph("5.1 Active / open setups at dataset cutoff (tranche-1 marked *)", styles["H2"]))
    if len(active_df):
        hdr = ["Symbol", "Breakout", "Entry Date", "Bar", "Anchor", "Entry (Rs)", "SL (Rs)", "Risk%",
               "TP1*", "CLV", "PB Vol", "RVOL", "Plan"]
        rows = []
        for _, r in active_df.sort_values("entry_session").iterrows():
            rdist = max(_pct(r.get("entry")) - _pct(r.get("stop")), 1e-9)
            rows.append([
                r.get("symbol"), str(r.get("breakout_session"))[:10], str(r.get("entry_session"))[:10],
                f"+{int(_pct(r.get('candle_num')))}", _f(r.get("anchor_high"), 1),
                _f(r.get("entry")), _f(r.get("stop")), f"-{_pct(r.get('risk_pct')):.2f}%",
                _f(_pct(r.get("entry")) + 1.4 * rdist),
                _f(r.get("turn_clv"), 2), f"{_f(r.get('pb_vol_ratio'), 2)}x",
                f"{_f(r.get('brk_rvol'), 2)}x", "35%@1.4R + Chand",
            ])
        story.append(_mk_table(hdr, rows, [18 * mm, 15 * mm, 16 * mm, 8 * mm, 14 * mm, 16 * mm, 16 * mm,
                                           12 * mm, 15 * mm, 10 * mm, 11 * mm, 11 * mm, 18 * mm],
                               styles, align_left=(0,)))
    else:
        story.append(Paragraph("No open setups at the cutoff date.", styles["Small"]))
    story.append(Spacer(1, 4))

    if len(closed_df):
        story.append(Paragraph("5.2 Top winners (blended net%)", styles["H2"]))
        top = closed_df.sort_values("net_pct", ascending=False).head(10)
        hdr = ["Entry Date", "Symbol", "Bar", "Entry", "SL", "Exit Date", "Exit", "Reason", "Days",
               "Net%", "R", "Net Rs", "MFE%"]
        rows = [[str(r.get("entry_session"))[:10], r.get("symbol"), f"+{int(_pct(r.get('candle_num')))}",
                 _f(r.get("entry")), _f(r.get("stop")), str(r.get("exit_session"))[:10],
                 _f(r.get("exit_price")), str(r.get("exit_reason"))[:11],
                 int(_pct(r.get("sessions_held"))), _sp(r.get("net_pct")), f"{_pct(r.get('r_multiple')):+.2f}R",
                 _rs(capital * _pct(r.get("net_pct")) / 100.0),
                 _sp(r.get("mfe_pct"))] for _, r in top.iterrows()]
        story.append(_mk_table(hdr, rows, [19 * mm, 19 * mm, 8 * mm, 14 * mm, 15 * mm, 19 * mm, 14 * mm,
                                           17 * mm, 7 * mm, 13 * mm, 11 * mm, 13 * mm, 13 * mm],
                               styles, align_left=(1,)))

        story.append(Paragraph("5.3 Worst losers (blended net%)", styles["H2"]))
        bot = closed_df.sort_values("net_pct").head(8)
        rows = [[str(r.get("entry_session"))[:10], r.get("symbol"), f"+{int(_pct(r.get('candle_num')))}",
                 _f(r.get("entry")), _f(r.get("stop")), str(r.get("exit_session"))[:10],
                 _f(r.get("exit_price")), str(r.get("exit_reason"))[:11],
                 int(_pct(r.get("sessions_held"))), _sp(r.get("net_pct")), f"{_pct(r.get('r_multiple')):+.2f}R",
                 _rs(capital * _pct(r.get("net_pct")) / 100.0), _sp(r.get("mae_pct"))]
                for _, r in bot.iterrows()]
        story.append(_mk_table(hdr, rows, [19 * mm, 19 * mm, 8 * mm, 14 * mm, 15 * mm, 19 * mm, 14 * mm,
                                           17 * mm, 7 * mm, 13 * mm, 11 * mm, 13 * mm, 13 * mm],
                               styles, align_left=(1,)))

    dist_path = _dist_chart(df, chart_dir / "_pb_dist.png")
    if dist_path and dist_path.exists():
        story.append(Paragraph("5.4 Return &amp; R-multiple distributions", styles["H2"]))
        story.append(Image(str(dist_path), width=182 * mm, height=48 * mm))

    symbols = study.get("symbols") or []
    if symbols:
        story.append(Paragraph("5.5 Per-symbol summary (ranked by net PnL)", styles["H2"]))
        hdr = ["Symbol", "Trades", "Wins", "Win%", "Avg Net%", "Avg R", "Net PnL (Rs)", "First Entry", "Last Entry"]
        rows = [[s["symbol"], s["n"], s["wins"], f"{s['win_rate']:.0f}%", _sp(s["avg_net"]),
                 f"{s['avg_r']:+.2f}R", f"{s['pnl']:+,.0f}", s["first"], s["last"]] for s in symbols]
        t = _mk_table(hdr, rows, [24 * mm, 13 * mm, 12 * mm, 13 * mm, 17 * mm, 15 * mm, 22 * mm,
                                  20 * mm, 20 * mm], styles, align_left=(0,))
        story.append(t)
        story.append(PageBreak())

    # ------------------------------------------------------- 6. trade register
    story.append(Paragraph("6. COMPLETE TRADE REGISTER", styles["H1"]))
    story.append(Paragraph(
        f"All {len(closed_df)} resolved setups in chronological entry-date order. Part 6.1 covers "
        f"execution and outcome; part 6.2 covers entry-quality metrics for the same rows.",
        styles["Small"]))
    story.append(Spacer(1, 2))

    if len(closed_df):
        story.append(Paragraph("6.1 Execution &amp; outcome", styles["H2"]))
        reg = closed_df.sort_values("entry_session")
        hdr = ["#", "Brk Date", "Entry Date", "Symbol", "Bar", "Anchor", "Entry", "SL", "SL%",
               "TP1*", "Exit Date", "Exit", "Reason", "Days", "Net%", "R", "Net Rs"]
        rows = []
        for i, (_, r) in enumerate(reg.iterrows(), start=1):
            rdist = max(_pct(r.get("entry")) - _pct(r.get("stop")), 1e-9)
            rows.append([
                i, str(r.get("breakout_session"))[:10], str(r.get("entry_session"))[:10],
                r.get("symbol"), f"+{int(_pct(r.get('candle_num')))}", _f(r.get("anchor_high"), 1),
                _f(r.get("entry")), _f(r.get("stop")), f"-{_pct(r.get('risk_pct')):.1f}%",
                _f(_pct(r.get("entry")) + 1.4 * rdist), str(r.get("exit_session"))[:10],
                _f(r.get("exit_price")), _reason(r.get("exit_reason")),
                int(_pct(r.get("sessions_held"))), _sp(r.get("net_pct")),
                f"{_pct(r.get('r_multiple')):+.2f}R",
                f"{capital * _pct(r.get('net_pct')) / 100.0:+,.0f}",
            ])
        story.append(_mk_table(hdr, rows, [6 * mm, 13 * mm, 13 * mm, 16 * mm, 7 * mm, 11 * mm, 12 * mm,
                                           12 * mm, 9 * mm, 11 * mm, 13 * mm, 12 * mm, 11 * mm, 7 * mm,
                                           10 * mm, 10 * mm, 11 * mm], styles, font_size=5.4,
                               align_left=(3,)))

        story.append(Paragraph("6.2 Entry-quality metrics", styles["H2"]))
        hdr = ["#", "Symbol", "Entry Date", "CLV", "ATR%", "Depth (ATR)", "PB Vol", "Turn Vol",
               "RVOL", "Undercut", "Anchor Age", "MFE%", "MAE%", "MFE R", "MAE R"]
        rows = []
        for i, (_, r) in enumerate(reg.iterrows(), start=1):
            rows.append([
                i, r.get("symbol"), str(r.get("entry_session"))[:10],
                _f(r.get("turn_clv"), 2), _f(r.get("atr_pct"), 2), _f(r.get("pb_depth_atr"), 2),
                f"{_f(r.get('pb_vol_ratio'), 2)}x", f"{_f(r.get('turn_vol_ratio'), 2)}x",
                f"{_f(r.get('brk_rvol'), 1)}x", _sp(r.get("vs_anchor_low_pct"), 1),
                int(_pct(r.get("days_since"))), _sp(r.get("mfe_pct"), 1), _sp(r.get("mae_pct"), 1),
                f"{_pct(r.get('mfe_r')):+.2f}R", f"{_pct(r.get('mae_r')):+.2f}R",
            ])
        story.append(_mk_table(hdr, rows, [6 * mm, 19 * mm, 18 * mm, 10 * mm, 11 * mm, 12 * mm, 11 * mm,
                                           11 * mm, 11 * mm, 12 * mm, 10 * mm, 11 * mm, 11 * mm, 11 * mm, 11 * mm],
                               styles, font_size=5.5, align_left=(1,)))
    else:
        story.append(Paragraph("No resolved setups to register.", styles["Small"]))
    story.append(PageBreak())

    # --------------------------------------------------------- 7. methodology
    story.append(Paragraph("7. POINT-IN-TIME METHODOLOGY, V2 EXECUTION RULES &amp; HONEST CAVEATS",
                           styles["H1"]))
    method = [
        ("1. Stage-1 anchor reuses the live 5-phase gate.",
         "Breakout enumeration calls the same Phase1 anchor scan (every 90d+ level breakout: the "
         "deepest high 90+ trading days old that the breakout close clears and that no close "
         "reached in the last 90 sessions, Dry90 ≥ threshold) and the "
         "Phase-3 trigger "
         "(Close > Anchor, VolRatio > threshold, Close > EMA50) that the live scanner uses. No "
         "re-derivation, so the backtest cannot drift from the alert."),
        ("2. Strict causality on indicators.",
         "ATR(14) (Wilder RMA), EMA(10/20/30/50) and the 20-day volume mean use only closes up to the "
         "decision session. The Phase-4a rally is required to confirm <b>by</b> the entry bar "
         "(high > breakout high × multiplier), so no future bar can create an entry. Trade walking "
         "starts strictly on entry_idx + 1."),
        ("3. Conservative gap-aware multi-tranche resolution.",
         "Sessions opening at or below the active stop fill at the open (stop_gap). Wide-range bars "
         "that touch both the stop and the TP1/target on the same day resolve conservatively as a "
         "stop (both_stop). Chandelier stops (highest high − mult × ATR14) ratchet at session close "
         "for subsequent sessions only."),
        ("4. Asymmetric runner mathematics.",
         f"Scaling {int(_pct(params_meta.get('scale_out_weight')) * 100)}% at "
         f"+{_f(params_meta.get('scale_out_r'), 2)}R banks +"
         f"{_pct(params_meta.get('scale_out_weight')) * _pct(params_meta.get('scale_out_r')):.2f}R, and placing "
         f"the remaining runner stop at {_f(params_meta.get('post_scale_stop_r'), 2)}R caps the worst-case "
         f"runner give-back at "
         f"{(1 - _pct(params_meta.get('scale_out_weight'))) * abs(_pct(params_meta.get('post_scale_stop_r'))):.3f}R, "
         "so every TP1 touch is a net protected gain while multi-month runners keep structural room."),
        ("5. Realistic caveats.",
         "(a) Turn-candle entries are modelled at the closing price and in practice execute near the "
         "15:20–15:30 IST close, so real slippage is higher on fast turn bars. (b) The sample is small "
         "relative to the number of filters tested — treat the sweep tables as hypothesis generators, "
         "not proof. (c) A flat round-trip cost is deducted on every closed trade, but impact, borrow "
         "and liquidity constraints on small caps are not separately modelled. (d) In-sample (≤2023) vs "
         "out-of-sample (≥2024) is split by entry year and is the single most important column to read. "
         "(e) This is research, not investment advice."),
    ]
    for h, b in method:
        story.append(Paragraph(f"<b>{h}</b> {b}", styles["Normal"]))
        story.append(Spacer(1, 3))

    doc = SimpleDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=14 * mm, rightMargin=14 * mm,
        topMargin=19 * mm, bottomMargin=15 * mm,
        title=f"5-Phase Pullback V2 Backtest [{preset}]",
        author="5phase-scanner", subject="2-3 candle pullback research report")
    doc.build(story, onFirstPage=lambda c, d: _chrome(c, d, ctx),
              onLaterPages=lambda c, d: _chrome(c, d, ctx))

    for tmp in (chart_dir / "_pb_equity.png", chart_dir / "_pb_dist.png"):
        try:
            tmp.unlink()
        except OSError:
            pass
    return out_path
