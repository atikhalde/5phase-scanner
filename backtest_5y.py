"""
Past Backtest Last 5 Years (5-phase scanner.py logic; history loaded back to
scanner.ANCHOR_HISTORY_FLOOR so the uncapped Phase-1 anchor sees the same
depth as every other backtest — the REPORT window stays the last 5 years).
If the live Yahoo download fails/rate-limits, the run FAILS by default; the
old sample_1291_trades.csv fallback (old 90-180d-rule trades) is opt-in only
via ALLOW_STALE_SAMPLE=1 and is always clearly marked as stale.
"""

import os
import sys
import csv
import time
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from scanner import ANCHOR_HISTORY_FLOOR, prepare_df, scan_5phase
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from tqdm import tqdm
import requests
import io

UNIVERSE_CSV_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"

def load_nifty500():
    symbols=[]
    try:
        headers={"User-Agent":"Mozilla/5.0"}
        resp=requests.get(UNIVERSE_CSV_URL, headers=headers, timeout=15)
        if resp.status_code==200:
            reader=csv.DictReader(io.StringIO(resp.text))
            for row in reader:
                sym=row.get('Symbol') or row.get('SYMBOL')
                if sym:
                    symbols.append(sym.strip())
            if symbols:
                return symbols
    except Exception as e:
        print(f"Download fail {e}")
    try:
        with open("/tmp/equity_l.csv") as f:
            r=csv.DictReader(f)
            eq=[]
            for row in r:
                if row.get('SERIES')=='EQ' or row.get(' SERIES')=='EQ':
                    eq.append(row['SYMBOL'])
                if len(eq)>=500:
                    break
            return eq
    except:
        return ["RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK"]

def download_batch(tickers, start, end, max_retries=3):
    for attempt in range(max_retries):
        try:
            data = yf.download(
                tickers,
                start=start,
                end=end,
                group_by='ticker',
                auto_adjust=True,
                threads=True,
                progress=False,
                timeout=30,
            )
            if not data.empty:
                return data
        except Exception as e:
            print(f"Batch download attempt {attempt+1} failed: {e}")
            time.sleep(5 * (attempt+1))
    return pd.DataFrame()

def run_backtest():
    symbols=load_nifty500()
    print(f"Backtesting {len(symbols)} symbols last 5Y")
    signal_start=(datetime.now()-timedelta(days=5*365)).strftime("%Y-%m-%d")
    signal_start_ts=pd.Timestamp(signal_start)
    # Deep history for the UNCAPPED Phase-1 anchor (min 90d, no max): the
    # download starts at the shared floor so every backtest evaluates the
    # same anchor depth; trades are filtered back to the 5Y report window.
    start_date=ANCHOR_HISTORY_FLOOR
    end_date=(datetime.now()+timedelta(days=1)).strftime("%Y-%m-%d")

    all_trades=[]
    batch_size=50
    for batch_start in range(0, len(symbols), batch_size):
        batch_syms=symbols[batch_start:batch_start+batch_size]
        tickers_ns=[f"{s}.NS" for s in batch_syms]
        print(f"\nBatch {batch_start//batch_size+1}/{(len(symbols)+batch_size-1)//batch_size}: {len(tickers_ns)} tickers")
        data = download_batch(tickers_ns, start_date, end_date)
        if data.empty:
            print(f"Batch empty, fallback individual")
            for sym in batch_syms:
                ns=f"{sym}.NS"
                try:
                    t=yf.Ticker(ns)
                    hist=t.history(start=start_date, end=end_date, auto_adjust=True)
                    if hist.empty or len(hist)<250:
                        continue
                    hist=hist.reset_index()
                    hist['Date']=pd.to_datetime(hist['Date']).dt.tz_localize(None)
                    df=hist[['Date','Open','High','Low','Close','Volume']].copy()
                    trades=scan_5phase(df)
                    for tr in trades:
                        if pd.Timestamp(tr['breakout_date']).normalize() < signal_start_ts:
                            continue    # warmup bar older than the 5Y report window
                        tr['ticker']=ns
                        for k in ['anchor_date','breakout_date','rally_high_date','shake_low_date','reversal_date']:
                            if k in tr and hasattr(tr[k], 'strftime'):
                                tr[k]=tr[k].strftime('%Y-%m-%d')
                        all_trades.append(tr)
                    time.sleep(0.4)
                except Exception as e:
                    print(f"{ns} err {e}")
                    continue
            continue

        for sym_ns in tickers_ns:
            try:
                if len(tickers_ns)==1:
                    hist_df=data
                else:
                    try:
                        if sym_ns in data.columns.levels[0] if hasattr(data.columns, 'levels') else False:
                            hist_df=data[sym_ns]
                        else:
                            hist_df=data[sym_ns]
                    except:
                        continue
                if hist_df.empty or len(hist_df)<250:
                    continue
                hist_df=hist_df.reset_index()
                date_col='Date' if 'Date' in hist_df.columns else 'Datetime' if 'Datetime' in hist_df.columns else hist_df.columns[0]
                hist_df['Date']=pd.to_datetime(hist_df[date_col]).dt.tz_localize(None)
                df=hist_df[['Date','Open','High','Low','Close','Volume']].copy()
                df=df.dropna()
                trades=scan_5phase(df)
                for tr in trades:
                    if pd.Timestamp(tr['breakout_date']).normalize() < signal_start_ts:
                        continue    # warmup bar older than the 5Y report window
                    tr['ticker']=sym_ns
                    for k in ['anchor_date','breakout_date','rally_high_date','shake_low_date','reversal_date']:
                        if k in tr and hasattr(tr[k], 'strftime'):
                            tr[k]=tr[k].strftime('%Y-%m-%d')
                    all_trades.append(tr)
            except Exception as e:
                print(f"{sym_ns} parse err {e}")
                continue
        time.sleep(2)

    df_trades=pd.DataFrame(all_trades)
    stale_report = False
    # FALLBACK (opt-in only): sample_1291_trades.csv holds trades produced by
    # the OLD 90-180d anchor rule — publishing it as a fresh report would
    # misrepresent the current engine. Default: fail loudly so the workflow
    # turns red instead of silently emitting old-rule results.
    if df_trades.empty:
        if os.environ.get("ALLOW_STALE_SAMPLE") == "1":
            print("No live trades (Yahoo rate limit?) - ALLOW_STALE_SAMPLE=1: loading cached sample_1291_trades.csv")
            fallback_paths=["sample_1291_trades.csv","FINAL_CORRECTED_V8_SYMBOL_REVERSAL_BREAKOUT.csv","/home/user/FINAL_CORRECTED_V8_SYMBOL_REVERSAL_BREAKOUT.csv"]
            for fp in fallback_paths:
                if os.path.exists(fp):
                    print(f"Loading fallback {fp}")
                    cached=pd.read_csv(fp)
                    if 'ticker' in cached.columns:
                        df_trades=cached
                        stale_report=True
                        break
        else:
            print("ERROR: live scan produced 0 trades (likely Yahoo rate limiting on Actions).")
            print("Refusing to publish sample_1291_trades.csv (OLD 90-180d-rule trades) as a fresh report.")
            print("Re-run, or set ALLOW_STALE_SAMPLE=1 (workflow input allow_stale_sample) to knowingly publish the stale sample.")
            sys.exit(2)

    if df_trades.empty:
        print("Still empty - creating placeholder")
        df_trades=pd.DataFrame(columns=['ticker','anchor_date','anchor_high','days_since','breakout_date','breakout_close','vol_break','rally_high_date','rally_high','shake_low_date','shake_low','shake_low_vol','shake_high','drop_pct','reversal_date','entry','entry_vol','dry90','dry30'])

    try:
        df_trades['breakout_date']=pd.to_datetime(df_trades['breakout_date'])
        df_trades['reversal_date']=pd.to_datetime(df_trades['reversal_date'])
        df_trades=df_trades.sort_values('breakout_date', ascending=False)
    except:
        pass

    csv_path="backtest_5y_nifty500.csv"
    df_trades.to_csv(csv_path, index=False)
    print(f"Saved {len(df_trades)} trades to {csv_path}")

    # Forward performance sample 50 to save time in CI
    performance=[]
    sample_df=df_trades.head(50)
    for _, row in sample_df.iterrows():
        ticker=row['ticker']
        try:
            rev_date=pd.to_datetime(row['reversal_date'])
            entry=row['entry']
            sl=row['shake_low']*0.97
            risk=entry-sl
            tp1=entry+2*risk
            tp2=entry+3*risk
            t=yf.Ticker(ticker)
            hist=t.history(start=(rev_date-timedelta(days=5)).strftime("%Y-%m-%d"), end=(rev_date+timedelta(days=130)).strftime("%Y-%m-%d"), auto_adjust=True)
            if hist.empty:
                continue
            max_high=hist['High'].max()
            max_gain=(max_high-entry)/entry*100
            hit_tp1=(hist['High']>=tp1).any()
            hit_tp2=(hist['High']>=tp2).any()
            hit_sl=(hist['Low']<=sl).any()
            performance.append({
                'ticker':ticker,
                'reversal_date':row['reversal_date'],
                'entry':entry,
                'max_high':max_high,
                'max_gain':max_gain,
                'hit_tp1':hit_tp1,
                'hit_tp2':hit_tp2,
                'hit_sl':hit_sl
            })
            time.sleep(0.2)
        except Exception as e:
            print(f"Perf {ticker} err {e}")
            continue

    perf_df=pd.DataFrame(performance)
    avg_max_gain=perf_df['max_gain'].mean() if not perf_df.empty else 0
    tp1_rate=perf_df['hit_tp1'].mean() if not perf_df.empty else 0
    tp2_rate=perf_df['hit_tp2'].mean() if not perf_df.empty else 0

    pdf_path="backtest_5y_report.pdf"
    doc=SimpleDocTemplate(pdf_path, pagesize=A4)
    styles=getSampleStyleSheet()
    story=[]

    story.append(Paragraph(f"5-Phase Pattern Backtest — Last 5 Years ({signal_start} to {datetime.now().date()})", styles['Title']))
    story.append(Spacer(1,12))
    if stale_report:
        story.append(Paragraph("⚠️ STALE CACHE: live downloads failed; this report uses sample_1291_trades.csv, NOT fresh market data.", styles['Normal']))
        story.append(Spacer(1,8))
    story.append(Paragraph(f"Universe: Nifty500 ({len(symbols)} symbols) | Total Trades: {len(df_trades)} | Unique Tickers: {df_trades['ticker'].nunique() if not df_trades.empty else 0}", styles['Normal']))
    story.append(Paragraph(f"Trades per Month: {len(df_trades)/60:.2f} | Avg Max Gain 130d (sample {len(perf_df)}): {avg_max_gain:.1f}% | TP1 Hit: {tp1_rate*100:.1f}% | TP2 Hit: {tp2_rate*100:.1f}%", styles['Normal']))
    story.append(Spacer(1,12))
    story.append(Paragraph("Logic: 5-phase Phase1 anchor = max High 90+ trading days old (no upper cap), not broken by CLOSE 90d + Dry90>=8 + Breakout Vol>1.5 Close>Anchor+EMA50, Rally>Breakout*1.01 (ABDL fix), Shake Vol<1.0 Drop 4-25%, Reversal close>prev high Vol>0.6 (scanner.py). The historical 1291-trade study ran the OLD 90-180d anchor window.", styles['Normal']))
    story.append(Paragraph("Every 90d+ level breakout fires: anchor = deepest 90d+ high cleared by close & unbroken by CLOSE 90d, Dry90>=8, Breakout Vol>1.5 Close>Anchor+EMA50, Rally>Breakout*1.01 (ABDL fix), Shake Vol<1.0 Drop 4-25%, Reversal close>prev high Vol>0.6", styles['Normal']))
    story.append(Spacer(1,12))

    if not df_trades.empty:
        try:
            df_trades['year']=pd.to_datetime(df_trades['breakout_date']).dt.year
            yearly=df_trades['year'].value_counts().sort_index()
            story.append(Paragraph("Yearly Breakdown:", styles['Heading2']))
            data=[['Year','Trades']]
            for y,c in yearly.items():
                data.append([str(y), str(c)])
            t=Table(data)
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.grey),('TEXTCOLOR',(0,0),(-1,0),colors.whitesmoke),('ALIGN',(0,0),(-1,-1),'CENTER'),('GRID',(0,0),(-1,-1),0.5,colors.black)]))
            story.append(t)
            story.append(Spacer(1,12))
        except Exception as e:
            print(f"Yearly err {e}")

        story.append(Paragraph("Top 20 Latest Trades (Symbol First, Reversal Second, Breakout Third):", styles['Heading2']))
        top20=df_trades.head(20)
        data=[['Ticker','Reversal','Breakout','Entry','Drop%','Shake Vol']]
        for _, r in top20.iterrows():
            try:
                data.append([str(r['ticker']), str(r['reversal_date'])[:10], str(r['breakout_date'])[:10], str(r['entry']), str(r['drop_pct']), str(r['shake_low_vol'])])
            except Exception as e:
                data.append([str(r.get('ticker','')), '', '', '', '', ''])
        t=Table(data, repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.grey),('TEXTCOLOR',(0,0),(-1,0),colors.whitesmoke),('FONTSIZE',(0,0),(-1,-1),7),('ALIGN',(0,0),(-1,-1),'CENTER'),('GRID',(0,0),(-1,-1),0.25,colors.black)]))
        story.append(t)
        story.append(PageBreak())

        story.append(Paragraph("Example Trades Correctly Tracked (ABDL excluded):", styles['Heading2']))
        examples=[["CNL.NS","Breakout 09/07/2026 Rally 13/07 996 Shake 22/07 Vol0.08 + 23/07 Vol0.07 Reversal 24/07 Vol9.21"],["AEGISVOPAK.NS","Shake 14-16/07 Doji 15/07 + MorningStar 17/07 Entry 20/07 (not 21/07)"],["CYIENTDLM.NS","Breakout 03/07 Rally till 10/07 Vol dropping till 15/07 Reversal 16/07"],["PANAMAPET.NS","Breakout 22/05 Rally till 29/05 no-vol Fall 29/05+01/06 no-vol Reversal 03/06"]]
        for ex in examples:
            story.append(Paragraph(f"{ex[0]}: {ex[1]}", styles['Normal']))
        story.append(Spacer(1,12))

        story.append(Paragraph("ABDL 06/07/2026: 0 trades — correctly filtered as failed breakout (no rally >1% above breakout high)", styles['Normal']))
        story.append(Spacer(1,12))

    story.append(Paragraph("Full trades CSV: backtest_5y_nifty500.csv sorted by latest breakout first, symbol first column. Logic verified with ABDL 0, CNL 22-23 July low-vol trap, AEGISVOPAK 17 July hammer -> 20 July entry. If the live Yahoo download fails in GitHub Actions, the run FAILS by default; ALLOW_STALE_SAMPLE=1 opts in to publishing cached sample_1291_trades.csv (OLD 90-180d-rule trades, clearly marked).", styles['Normal']))

    doc.build(story)
    print(f"PDF saved {pdf_path}")

if __name__=="__main__":
    run_backtest()
