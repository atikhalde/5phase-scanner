#!/usr/bin/env python3
"""PDF report for the 5-Phase + 2-3 Candle Pullback backtest.

Tables only (matching backtest_5y.py style): summary, yearly, by-candle,
exit reasons, ablation matrix, top trades, methodology.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

DEFAULT_CAPITAL = 100000.0


def _pct(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def build_pullback_pdf(df: pd.DataFrame, out_path: str | Path,
                       params_meta: dict[str, Any] | None = None,
                       summary_meta: dict[str, Any] | None = None,
                       optimization_grids: dict[str, list[dict[str, Any]]] | None = None,
                       capital: float = DEFAULT_CAPITAL) -> Path:
    out_path = Path(out_path)
    params_meta = params_meta or {}
    summary_meta = summary_meta or {}
    grids = optimization_grids or {}

    closed = df[df["status"] == "closed"].dropna(subset=["net_pct"]) if not df.empty else pd.DataFrame()
    active = df[df["status"] == "active"] if not df.empty else pd.DataFrame()

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4)
    story: list[Any] = []
    story.append(Paragraph("5-Phase Breakout · 2-3 Candle Pullback Backtest Report", styles["Title"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f"Preset: {params_meta.get('preset_name', 'v2')} | Symbols: {summary_meta.get('n_symbols', '-')} | "
        f"Breakout cycles: {summary_meta.get('n_events', '-')} | Trades: {len(df)} "
        f"(closed {len(closed)}, active {len(active)}) | Capital: Rs {capital:,.0f}",
        styles["Normal"]))
    story.append(Spacer(1, 12))

    if not closed.empty:
        nets = closed["net_pct"].astype(float)
        rs = closed["r_multiple"].astype(float) if "r_multiple" in closed else pd.Series([0.0])
        wins = nets[nets > 0]
        losses = nets[nets <= 0]
        gp = float(wins.sum())
        gl = float(-losses.sum())
        pf = gp / gl if gl > 0 else float("inf")
        pf_txt = f"{pf:.2f}" if math.isfinite(pf) else "inf"
        win_pct = float((nets > 0).mean() * 100.0)
        aw = float(wins.mean()) if len(wins) else 0.0
        al = float(losses.mean()) if len(losses) else 0.0
        exp = float(nets.mean())
        exp_r = float(rs.mean())
        b15 = float((nets >= 15.0).mean() * 100.0)
        b25 = float((nets >= 25.0).mean() * 100.0)

        story.append(Paragraph("Headline Performance (net of 0.22% cost)", styles["Heading2"]))
        data = [
            ["Metric", "Value", "Metric", "Value"],
            ["Win rate", f"{win_pct:.1f}%", "Profit factor", pf_txt],
            ["Expectancy", f"{exp:+.2f}% ({exp_r:+.2f}R)", "Avg win / loss", f"{aw:+.2f}% / {al:+.2f}%"],
            ["Big winners >=15% / >=25%", f"{b15:.1f}% / {b25:.1f}%", "Best / worst", f"{float(nets.max()):+.2f}% / {float(nets.min()):+.2f}%"],
            ["Median net", f"{float(nets.median()):+.2f}%", "Avg risk (1R)", f"{float(closed['risk_pct'].astype(float).mean()):.2f}%"],
        ]
        t = Table(data, colWidths=[130, 110, 130, 110])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ("ALIGN", (1, 1), (1, -1), "CENTER"),
            ("ALIGN", (3, 1), (3, -1), "CENTER"),
        ]))
        story.append(t)
        story.append(Spacer(1, 12))

        # Yearly
        try:
            closed2 = closed.copy()
            closed2["year"] = pd.to_datetime(closed2["entry_session"]).dt.year
            yearly = closed2.groupby("year")["net_pct"].agg(["count", "mean"]).reset_index()
            story.append(Paragraph("Year-by-Year Stability", styles["Heading2"]))
            data = [["Year", "Trades", "Win%", "Expectancy%"]]
            for _, r in yearly.iterrows():
                sub = closed2[closed2["year"] == r["year"]]["net_pct"].astype(float)
                wr = float((sub > 0).mean() * 100.0)
                data.append([str(int(r["year"])), str(int(r["count"])), f"{wr:.1f}%", f"{float(r['mean']):+.2f}%"])
            t = Table(data)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ]))
            story.append(t)
            story.append(Spacer(1, 12))
        except Exception as e:
            story.append(Paragraph(f"Yearly breakdown failed: {e}", styles["Normal"]))

        # By candle
        try:
            story.append(Paragraph("By Pullback Candle Number", styles["Heading2"]))
            data = [["Candle", "Trades", "Win%", "Expectancy%", "Exp(R)"]]
            for k in sorted(closed["candle_num"].unique()):
                sub = closed[closed["candle_num"] == k]
                sn = sub["net_pct"].astype(float)
                sr = sub["r_multiple"].astype(float) if "r_multiple" in sub else pd.Series([0.0])
                data.append([f"+{int(k)}", str(len(sub)), f"{float((sn > 0).mean() * 100.0):.1f}%",
                             f"{float(sn.mean()):+.2f}%", f"{float(sr.mean()):+.2f}R"])
            t = Table(data)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ]))
            story.append(t)
            story.append(Spacer(1, 12))
        except Exception as e:
            story.append(Paragraph(f"By-candle breakdown failed: {e}", styles["Normal"]))

        # Exit reasons
        try:
            story.append(Paragraph("Exit Reasons", styles["Heading2"]))
            reasons = closed["exit_reason"].value_counts().to_dict() if "exit_reason" in closed else {}
            data = [["Reason", "Count", "Share%"]]
            for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
                data.append([str(k), str(v), f"{v / len(closed) * 100.0:.1f}%"])
            t = Table(data)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ]))
            story.append(t)
            story.append(Spacer(1, 12))
        except Exception as e:
            story.append(Paragraph(f"Exit reasons failed: {e}", styles["Normal"]))

        # Ablation
        abl = grids.get("ablation") or []
        if abl:
            # Wrap the long variant labels so they fit the first column.
            cell = ParagraphStyle("ablcell", parent=styles["Normal"], fontSize=6.5, leading=7.6)
            data = [["Variant", "n", "Win%", "Exp%", "PF"]]
            for row in abl:
                label = Paragraph(str(row.get("label", "")).replace("&", "&amp;")
                                  .replace("<", "&lt;").replace(">", "&gt;"), cell)
                if row.get("n_closed", 0) == 0:
                    data.append([label, "0", "--", "--", "--"])
                else:
                    data.append([label, str(row["n_closed"]),
                                 f"{float(row['win_rate']):.1f}%", f"{float(row['expectancy_net']):+.2f}%",
                                 f"{float(row['profit_factor']):.2f}"])
            t = Table(data, colWidths=[265, 38, 58, 62, 55])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.black),
            ]))
            # Keep the heading with its table instead of orphaning it at a page break.
            story.append(KeepTogether([Paragraph(
                "Ablation Matrix (same breakouts, different Stage-2 rules)", styles["Heading2"]), t]))
            story.append(Spacer(1, 12))

        # Top trades
        story.append(Paragraph("Top 20 Latest Closed Trades", styles["Heading2"]))
        top = closed.sort_values("entry_session").tail(20)
        data = [["Symbol", "Breakout", "Entry", "EntryPx", "Stop", "Exit", "Net%", "R"]]
        for _, r in top.iterrows():
            data.append([str(r.get("symbol", "")), str(r.get("breakout_session", ""))[:10],
                         str(r.get("entry_session", ""))[:10], f"{_pct(r.get('entry')):.2f}",
                         f"{_pct(r.get('stop')):.2f}", f"{_pct(r.get('exit_price')):.2f}",
                         f"{_pct(r.get('net_pct')):+.2f}%", f"{_pct(r.get('r_multiple')):+.2f}R"])
        t = Table(data, repeatRows=1, colWidths=[80, 70, 70, 60, 60, 60, 55, 45])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.black),
        ]))
        story.append(t)
        story.append(PageBreak())

    if not active.empty:
        story.append(Paragraph(f"Active / Open Setups at Cutoff ({len(active)})", styles["Heading2"]))
        data = [["Symbol", "Breakout", "Entry", "Bar", "EntryPx", "Stop", "Risk%", "CLV"]]
        for _, r in active.sort_values(["entry_session", "symbol"]).tail(20).iterrows():
            data.append([str(r.get("symbol", "")), str(r.get("breakout_session", ""))[:10],
                         str(r.get("entry_session", ""))[:10], f"+{int(_pct(r.get('candle_num')))}",
                         f"{_pct(r.get('entry')):.2f}", f"{_pct(r.get('stop')):.2f}",
                         f"{_pct(r.get('risk_pct')):.2f}%", f"{_pct(r.get('turn_clv')):.2f}"])
        t = Table(data, repeatRows=1, colWidths=[80, 70, 70, 40, 60, 60, 55, 45])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.black),
        ]))
        story.append(t)
        story.append(Spacer(1, 12))

    story.append(Paragraph("Methodology", styles["Heading2"]))
    story.append(Paragraph(
        "Stage-1 (this repo, scanner.py parity): Anchor = max High 90-180 trading days old, not broken by CLOSE "
        "in last 90 days; Dry90 >= 8 (VolRatio<0.5); Breakout Close > Anchor + VolRatio>1.5 + Close>EMA50. "
        "Phase 4a rally (high > breakout high x1.01) must confirm by the entry bar (zero hindsight; "
        "preset v2_norally uses the full 7-day window for research comparison).<br/>"
        "Stage-2 (ported from atikhalde/weekly pullback_backtest.py V2): 1-2 dry pullback candles then a green "
        "turn on candle +2/+3 (Close>Open, CLV>=0.60, pullback depth<=1.8xATR, hold breakout low, undercut<=-4% "
        "vs anchor, PB vol<=0.85x breakout vol, turn vol>=0.85x PB vol, ATR% 2.3-5.5%). "
        "Exits: TightStruct stop max(E-1.75ATR, PB_Low-0.35ATR) <=6.5% risk; 35% at +1.40R (runner to -0.50R); "
        "65% Chandelier High-3.8ATR after +2.0R, 120-session cap; gap-aware walker; 0.22% round-trip cost. "
        "No 52W/breadth filters in this hybrid (kept 5-phase Dry90/EMA50/VolRatio instead).",
        styles["Normal"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Full trade register: pullback_5phase_trades.csv (same directory as this PDF). "
        "Signals are not investment advice; verify against your chart before acting.",
        styles["Normal"]))

    doc.build(story)
    return out_path
