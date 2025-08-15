# core/views.py
from django.shortcuts import render
from django.http import HttpResponse, HttpResponseBadRequest
from datetime import datetime
import pandas as pd

from .utils import fetch_crypto_timeseries  # tu versión con modo_umbral/window

# Catálogo de activos disponibles
ASSETS = {
    'Bitcoin': 'BTC-USD',
    'Ethereum': 'ETH-USD',
    'Cardano': 'ADA-USD',
    'Solana': 'SOL-USD',
    'Ripple': 'XRP-USD',
}

# Opciones de intervalo para el <select> del template
INTERVAL_OPTIONS = ["1m", "2m", "5m", "15m", "30m", "1h", "1d", "1wk", "1mo"]


def _parse_umbral(raw):
    """'auto' | 'std2' | 'mean1.5' | float | None -> valor válido"""
    if raw is None or str(raw).strip() == "":
        return 'auto'
    raw = str(raw).strip().lower()
    if raw in ('auto', 'std2', 'mean1.5'):
        return raw
    try:
        return float(raw)
    except ValueError:
        return 'auto'


def _parse_modo(raw):
    """'global' (default) | 'rolling'"""
    r = (raw or '').strip().lower()
    return 'rolling' if r in ('rolling', 'movil', 'móvil') else 'global'


def _parse_window(raw, fallback=24):
    try:
        w = int(raw)
        return max(5, w)
    except Exception:
        return fallback


def _days_between(a: str, b: str):
    try:
        return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).days
    except Exception:
        return None


def crypto_view(request):
    # 1) Parámetros básicos
    start = request.GET.get('start', '2025-08-01')
    end = request.GET.get('end', '2025-08-14')
    interval = request.GET.get('interval', '1h')
    umbral = _parse_umbral(request.GET.get('umbral', 'auto'))

    # 2) Modo de umbral y ventana (nuevos)
    modo = _parse_modo(request.GET.get('modo', 'global'))     # 'global' | 'rolling'
    window = _parse_window(request.GET.get('window', 24), 24) # tamaño de ventana en velas

    # 3) Tickers (checkboxes o CSV)
    tickers_list = request.GET.getlist('tickers')
    if not tickers_list:
        csv = request.GET.get('tickers', '')
        if csv:
            tickers_list = [t.strip() for t in csv.split(',') if t.strip()]
    if not tickers_list:
        tickers_list = list(ASSETS.values())

    assets = {name: sym for name, sym in ASSETS.items() if sym in tickers_list}
    if not assets:
        return HttpResponseBadRequest("No hay activos válidos seleccionados.")

    # 4) Ajuste de intervalo para intradía en rangos largos (evitar vacío de Yahoo)
    intradia_corta = {"1m", "2m", "5m", "15m", "30m"}
    days = _days_between(start, end)
    effective_interval = interval
    if (interval in intradia_corta) and (days is not None) and (days > 30):
        effective_interval = "1h"

    # 5) Descarga datos
    try:
        df = fetch_crypto_timeseries(
            assets=assets,
            start_date=start,
            end_date=end,
            interval=effective_interval,
            umbral=umbral,
            modo_umbral=modo,   # <<---- rolling/global
            window=window,      # <<---- tamaño de ventana
        )
    except Exception as e:
        return HttpResponseBadRequest(f"Error al obtener datos: {e}")

    # 6) Exportación CSV si se pide
    export = (request.GET.get('export') or '').lower().strip()
    if export == 'csv':
        csv_bytes = df.to_csv(index=False, encoding='utf-8-sig')
        resp = HttpResponse(csv_bytes, content_type='text/csv; charset=utf-8')
        resp['Content-Disposition'] = 'attachment; filename="precios_crypto.csv"'
        return resp

    # 6.1) Modo imprimir (render “print-friendly” y auto window.print())
    #      URL: /index/?export=print (opcional: preserva filtros)
    autoprint = False
    if export == 'print':
        autoprint = True  # el template disparará window.print() al cargar

    # 7) Saneado para template (evitar NaN/NaT)
    df_tpl = df.copy()
    if 'Fecha' in df_tpl.columns:
        df_tpl['Fecha'] = df_tpl['Fecha'].astype(str)
    df_tpl = df_tpl.where(pd.notnull(df_tpl), '')

    # 8) Datos de tabla (SIN JSON): columnas + filas como listas
    columns = df_tpl.columns.tolist()
    rows = df_tpl.values.tolist()
    alerta_idx = columns.index('Alerta') if 'Alerta' in columns else -1

    # 9) Series para Chart.js (SIN JSON; el template las itera)
    chart_series = []
    close_col = 'Valor de cierre' if 'Valor de cierre' in columns else ('Close' if 'Close' in columns else None)
    if close_col and not df_tpl.empty and {'Activo', 'Fecha'}.issubset(df_tpl.columns):
        for activo in df_tpl['Activo'].dropna().unique():
            sub = df_tpl[df_tpl['Activo'] == activo]
            chart_series.append({
                "label": str(activo),
                "dates": sub['Fecha'].tolist(),
                "values": [
                    float(x) if str(x).replace('.', '', 1).lstrip('-').isdigit() else None
                    for x in sub[close_col].tolist()
                ],
            })

    # 10) Eventos (Alza/Desplome) por activo
    events_labels, events_alza, events_down = [], [], []
    if 'Alerta' in df_tpl.columns and 'Activo' in df_tpl.columns and not df_tpl.empty:
        pivot = (df_tpl.groupby(['Activo', 'Alerta']).size().unstack(fill_value=0))
        events_labels = [str(a) for a in df_tpl['Activo'].dropna().unique().tolist()]
        for a in events_labels:
            up = int(pivot.loc[a]['Alza']) if ('Alza' in pivot.columns and a in pivot.index) else 0
            dn = int(pivot.loc[a]['Desplome']) if ('Desplome' in pivot.columns and a in pivot.index) else 0
            events_alza.append(up)
            events_down.append(dn)

    # 11) Contexto para el template
    context = {
        "columns": columns,
        "rows": rows,
        "alerta_idx": alerta_idx,
        "chart_series": chart_series,
        "events_labels": events_labels,
        "events_alza": events_alza,
        "events_down": events_down,
        "available_assets": ASSETS,
        "interval_options": INTERVAL_OPTIONS,
        "params": {
            "start": start,
            "end": end,
            "interval": effective_interval,
            "umbral": umbral if isinstance(umbral, str) else str(umbral),
            "tickers": tickers_list,
            "modo": modo,
            "window": window,
        },
        "autoprint": autoprint,  # <<---- para disparar impresión
    }

    # 12) Render
    return render(request, "index.html", context)
