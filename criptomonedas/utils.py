import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, Tuple, Union, Optional

UmbralType = Union[float, str, None]  # igual que en tu código

def fetch_crypto_timeseries(
    assets: Dict[str, str],
    start_date: str,
    end_date: str,
    interval: str,
    umbral: UmbralType = 'auto',
    modo_umbral: str = 'global',   # 'global' o 'rolling'
    window: int = 24,              # tamaño de ventana para rolling (en velas)
    percentiles: Tuple[float, float] = (0.95, 0.05),  # para 'auto'
) -> pd.DataFrame:

    if umbral is None:
        umbral = 'auto'

    symbols = list(assets.values())
    raw = yf.download(
        tickers=symbols,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=True,
        group_by='ticker',
        threads=True,
        progress=False
    )

    frames = []
    multi = isinstance(raw.columns, pd.MultiIndex)

    for name, symbol in assets.items():
        try:
            df = raw[symbol].copy() if multi else raw.copy()
        except KeyError:
            continue
        if df.empty:
            continue

        df = df.reset_index()

        # --- Normaliza columna temporal ---
        if 'Datetime' in df.columns:
            ts_col = 'Datetime'
        elif 'Date' in df.columns:
            ts_col = 'Date'
        else:
            ts_candidates = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
            ts_col = ts_candidates[0] if ts_candidates else df.columns[0]
        df[ts_col] = pd.to_datetime(df[ts_col], errors='coerce')
        try: df[ts_col] = df[ts_col].dt.tz_localize(None)
        except Exception: pass

        # Asegura columnas OHLCV
        for c in ['Open', 'High', 'Low', 'Close', 'Volume']:
            if c not in df.columns:
                df[c] = pd.NA

        # Métricas básicas
        open_safe = pd.to_numeric(df['Open'], errors='coerce').replace(0, pd.NA)
        close = pd.to_numeric(df['Close'], errors='coerce')
        high = pd.to_numeric(df['High'], errors='coerce')
        low = pd.to_numeric(df['Low'], errors='coerce')
        volume = pd.to_numeric(df['Volume'], errors='coerce')

        df.sort_values(ts_col, inplace=True)

        var_vs_open = ((close - open_safe) / open_safe) * 100.0
        ret_pct = close.pct_change() * 100.0
        rango_pct = ((high - low) / open_safe) * 100.0

        # -------- Umbrales --------
        # En ambos modos producimos SERIES alineadas con ret_pct: thr_hi_s / thr_lo_s
        minp = max(5, window // 4)
        if modo_umbral == 'rolling':
            if isinstance(umbral, (int, float)):
                thr_hi_s = pd.Series(float(umbral), index=ret_pct.index)
                thr_lo_s = -thr_hi_s
            elif umbral == 'std2':
                sig = ret_pct.rolling(window, min_periods=minp).std()
                thr_hi_s, thr_lo_s = 2.0*sig, -2.0*sig
            elif umbral == 'mean1.5':
                mabs = ret_pct.rolling(window, min_periods=minp).mean().abs()
                thr_hi_s, thr_lo_s = 1.5*mabs, -1.5*mabs
            else:  # 'auto' percentiles por ventana
                thr_hi_s = ret_pct.rolling(window, min_periods=minp).quantile(percentiles[0])
                thr_lo_s = ret_pct.rolling(window, min_periods=minp).quantile(percentiles[1])

            # Relleno para las primeras filas sin ventana completa
            thr_hi_s = thr_hi_s.bfill().ffill()
            thr_lo_s = thr_lo_s.bfill().ffill()

        else:  # 'global' (constante por activo)
            # Calcula una sola vez y replica a todas las filas
            clean = ret_pct.dropna()
            if isinstance(umbral, (int, float)):
                hi, lo = float(umbral), -float(umbral)
            elif umbral == 'std2' and not clean.empty:
                sigma = float(clean.std())
                hi, lo = 2.0*sigma, -2.0*sigma
            elif umbral == 'mean1.5' and not clean.empty:
                mabs = float(clean.abs().mean())
                hi, lo = 1.5*mabs, -1.5*mabs
            else:  # 'auto' percentiles (95/5)
                if clean.empty:
                    hi, lo = (np.nan, np.nan)
                else:
                    hi = float(clean.quantile(percentiles[0]))
                    lo = float(clean.quantile(percentiles[1]))
            thr_hi_s = pd.Series(hi, index=ret_pct.index)
            thr_lo_s = pd.Series(lo, index=ret_pct.index)

        # Alerta vectorizada por fila
        alerta = np.where(ret_pct >= thr_hi_s, 'Alza',
                  np.where(ret_pct <= thr_lo_s, 'Desplome', 'Normal'))

        out = pd.DataFrame({
            'Fecha': df[ts_col].dt.strftime('%Y-%m-%d %H:%M') if pd.api.types.is_datetime64_any_dtype(df[ts_col]) else df[ts_col].astype(str),
            'Activo': name,
            'Ticker': symbol,
            'Valor de apertura': pd.to_numeric(df['Open'], errors='coerce'),
            'Valor más alto': high,
            'Valor más bajo': low,
            'Valor de cierre': close,
            'Volumen de venta': volume,
            'Variación % vs apertura': var_vs_open,
            'Cambio % vs cierre previo': ret_pct,
            'Rango %': rango_pct,
            'Alerta': alerta,
            'Umbral_alza (%)': thr_hi_s.values,
            'Umbral_desplome (%)': thr_lo_s.values,
        })

        out = out.drop_duplicates(subset=['Fecha', 'Ticker']).sort_values(['Activo', 'Fecha'])
        frames.append(out)

    if not frames:
        return pd.DataFrame(columns=[
            'Fecha','Activo','Ticker',
            'Valor de apertura','Valor más alto','Valor más bajo','Valor de cierre','Volumen de venta',
            'Variación % vs apertura','Cambio % vs cierre previo','Rango %',
            'Alerta','Umbral_alza (%)','Umbral_desplome (%)'
        ])

    df_final = pd.concat(frames, ignore_index=True)

    numeric_cols = [
        'Valor de apertura','Valor más alto','Valor más bajo','Valor de cierre',
        'Volumen de venta','Variación % vs apertura','Cambio % vs cierre previo','Rango %',
        'Umbral_alza (%)','Umbral_desplome (%)'
    ]
    for c in numeric_cols:
        df_final[c] = pd.to_numeric(df_final[c], errors='coerce')

    return df_final
