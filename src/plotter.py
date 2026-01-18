from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf
from typing import Optional

def plot_bbands(df: pd.DataFrame, out_path: str, title: Optional[str] = None, display_tz: Optional[str] = None):
    """Save a PNG showing candles (if mplfinance available), Bollinger bands and MA."""
    data = df.copy()
    if hasattr(data.index, 'tz') and data.index.tz is not None and display_tz:
        data.index = data.index.tz_convert(display_tz)
    try:
        mc = mpf.make_marketcolors(up='g', down='r', inherit=True)
        s  = mpf.make_mpf_style(marketcolors=mc)
        add_plots = [
            mpf.make_addplot(data['bb_upper']),
            mpf.make_addplot(data['bb_mid']),
            mpf.make_addplot(data['bb_lower']),
            mpf.make_addplot(data['ma']),
        ]
        mpf.plot(
            data,
            type='candle',
            addplot=add_plots,
            style=s,
            volume=False,
            savefig=out_path,
            title=title,
            warn_too_much_data=0,
        )
    except Exception:
        # fallback to line
        plt.figure(figsize=(12,6))
        data['close'].plot(label='Close')
        data['bb_upper'].plot(label='BB Upper')
        data['bb_mid'].plot(label='BB Mid')
        data['bb_lower'].plot(label='BB Lower')
        data['ma'].plot(label='MA')
        plt.legend(); plt.title(title or 'Bollinger Bands'); plt.tight_layout()
        plt.savefig(out_path); plt.close()
