"""
Bot de señales v6.7 (Gráfica en Tiempo Real + Señales COMPRAR/VENDER + SL/TP + Ganancia Total + 24/7)
- Gráfica de velas en tiempo real (lightweight-charts con actualización continua y respaldo Plotly).
- Señales COMPRAR / VENDER / ESPERAR con Entrada, Stop Loss, Take Profit, RSI, IA y soportes/resistencias.
- Cuadro central de Ganancia Total, pestañas Summary/Operar/Transactions/Journal, Trust Wallet y alertas.
  NO guarda llaves privadas ni claves API en el código. No es asesoría financiera.

Ejecutar en nube:
  streamlit run bot_senales_v5.py --server.address 0.0.0.0 --server.port $PORT --server.headless true
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components


def _valid_cert_file(path: str | None) -> bool:
    return bool(path) and os.path.isfile(path) and os.path.getsize(path) > 0


def _configure_ssl_certs() -> None:
    candidates: list[str] = []
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        meipass = getattr(sys, "_MEIPASS", exe_dir)
        candidates.extend([
            os.path.join(exe_dir, "_internal", "certifi", "cacert.pem"),
            os.path.join(meipass, "certifi", "cacert.pem"),
            os.path.join(exe_dir, "certs", "cacert.pem"),
            os.path.join(meipass, "certs", "cacert.pem"),
        ])
    try:
        import certifi
        candidates.append(certifi.where())
    except Exception:
        pass
    for path in candidates:
        if _valid_cert_file(path):
            os.environ["SSL_CERT_FILE"] = path
            os.environ["REQUESTS_CA_BUNDLE"] = path
            os.environ["CURL_CA_BUNDLE"] = path
            return
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        if var in os.environ and not _valid_cert_file(os.environ[var]):
            os.environ.pop(var, None)


_configure_ssl_certs()

st.set_page_config(
    page_title="CriptoPulse · Tiempo Real, Señales & Ganancia Total",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

HORIZON = 5
FEATURES = ["ret1", "ret3", "ret5", "rsi", "macd_hist_n", "ema_diff", "bb_pos", "atr_pct", "vol_chg"]
TF_SEC = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}

DATA_DIR = os.environ.get("BOT_DATA_DIR", ".")
os.makedirs(DATA_DIR, exist_ok=True)
LOG_FILE = os.path.join(DATA_DIR, "historial_senales_cripto.csv")
ORDERS_FILE = os.path.join(DATA_DIR, "ordenes_cripto.json")
WALLET_FILE = os.path.join(DATA_DIR, "trust_wallet_cripto.json")
JOURNAL_FILE = os.path.join(DATA_DIR, "journal_24_7.json")

LOG_COLS = [
    "signal_id", "hora_senal", "registrada", "resuelta_en", "fuente", "temp",
    "moneda", "accion", "entrada", "stop_loss", "take_profit", "estado", "ganancia_usd"
]
LOG_LOCK = threading.Lock()
ORDERS_LOCK = threading.Lock()
WALLET_LOCK = threading.Lock()
JOURNAL_LOCK = threading.Lock()

CRYPTO_ALIASES = {
    "BTCUSD": "BTC/USDT", "ETHUSD": "ETH/USDT", "BNBUSD": "BNB/USDT", "BCHUSD": "BCH/USDT",
    "DSHUSD": "DASH/USDT", "DASHUSD": "DASH/USDT", "SOLUSD": "SOL/USDT", "XRPUSD": "XRP/USDT",
    "ADAUSD": "ADA/USDT", "DOGEUSD": "DOGE/USDT", "AVAXUSD": "AVAX/USDT", "LINKUSD": "LINK/USDT",
    "LTCUSD": "LTC/USDT", "DOTUSD": "DOT/USDT", "MATICUSD": "POL/USDT", "POLUSD": "POL/USDT",
    "TRXUSD": "TRX/USDT", "ATOMUSD": "ATOM/USDT", "UNIUSD": "UNI/USDT", "PAXGUSD": "PAXG/USDT",
}

DEFAULT_CRYPTO_LIST = (
    "BTC/USDT, ETH/USDT, SOL/USDT, BNB/USDT, XRP/USDT, ADA/USDT, "
    "DOGE/USDT, AVAX/USDT, LINK/USDT, LTC/USDT, BCH/USDT, DASH/USDT, PAXG/USDT"
)

TRUST_NETWORKS = {
    "BNB Smart Chain (Trust Wallet · BSC)": {"chain_hex": "0x38", "symbol": "BNB"},
    "Ethereum Mainnet (Trust Wallet · ETH)": {"chain_hex": "0x1", "symbol": "ETH"},
    "Arbitrum One (Trust Wallet · ARB)": {"chain_hex": "0xa4b1", "symbol": "ETH"},
    "Polygon PoS (Trust Wallet · POL)": {"chain_hex": "0x89", "symbol": "POL"},
}

EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")


def resolve_crypto_symbol(sym: str) -> str:
    s = (sym or "").strip().upper()
    if not s:
        return ""
    if s in CRYPTO_ALIASES:
        return CRYPTO_ALIASES[s]
    if "/" not in s:
        for quote in ("USDT", "USDC", "BUSD", "BTC", "ETH"):
            if s.endswith(quote) and len(s) > len(quote):
                return f"{s[: -len(quote)]}/{quote}"
        return f"{s}/USDT"
    return s


def is_valid_wallet_address(addr: str) -> bool:
    return bool(EVM_ADDR_RE.match((addr or "").strip()))


def load_journal() -> list[dict]:
    with JOURNAL_LOCK:
        if os.path.exists(JOURNAL_FILE):
            try:
                with open(JOURNAL_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    return data[-250:]
            except Exception:
                pass
        return []


def save_journal(entries: list[dict]) -> None:
    with JOURNAL_LOCK:
        try:
            tmp = f"{JOURNAL_FILE}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(entries[-250:], f, indent=2, ensure_ascii=False)
            os.replace(tmp, JOURNAL_FILE)
        except Exception:
            pass


def append_journal_event(text: str) -> None:
    entries = load_journal()
    entries.append({"hora": f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}", "evento": text})
    save_journal(entries)


def load_wallet_state() -> dict:
    with WALLET_LOCK:
        default_state = {
            "wallet_name": "Trust Wallet",
            "address": "",
            "network": "BNB Smart Chain (Trust Wallet · BSC)",
            "deposited_usd": 0.0,
            "withdrawn_usd": 0.0,
            "movements": [],
        }
        if os.path.exists(WALLET_FILE):
            try:
                with open(WALLET_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    default_state.update({k: v for k, v in data.items() if k in default_state})
            except Exception:
                pass
        return default_state


def save_wallet_state(state: dict) -> None:
    with WALLET_LOCK:
        try:
            tmp = f"{WALLET_FILE}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            os.replace(tmp, WALLET_FILE)
        except Exception:
            pass


def load_orders() -> list[dict]:
    with ORDERS_LOCK:
        if os.path.exists(ORDERS_FILE):
            try:
                with open(ORDERS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    return data
            except Exception:
                pass
        return []


def save_orders(orders: list[dict]) -> None:
    with ORDERS_LOCK:
        try:
            tmp = f"{ORDERS_FILE}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(orders, f, indent=2, ensure_ascii=False)
            os.replace(tmp, ORDERS_FILE)
        except Exception:
            pass


def open_manual_order(
    side: str,
    symbol: str,
    exchange_name: str,
    tf_val: str,
    entry_price: float,
    margin_usd: float,
    leverage: float = 1.0,
    sl_pct: float = 1.5,
    tp_pct: float = 3.0,
) -> tuple[bool, str]:
    if side not in ("COMPRAR", "VENDER"):
        return False, "Acción inválida."
    if entry_price <= 0 or margin_usd <= 0:
        return False, "Precio o monto inválido."

    notional_usd = float(margin_usd) * max(1.0, float(leverage))
    qty = notional_usd / float(entry_price)
    if side == "COMPRAR":
        sl_price = entry_price * (1.0 - max(0.05, sl_pct) / 100.0)
        tp_price = entry_price * (1.0 + max(0.05, tp_pct) / 100.0)
    else:
        sl_price = entry_price * (1.0 + max(0.05, sl_pct) / 100.0)
        tp_price = entry_price * (1.0 - max(0.05, tp_pct) / 100.0)

    order_id = hashlib.sha1(f"{symbol}|{side}|{time.time()}|{margin_usd}".encode("utf-8")).hexdigest()[:10]
    order = {
        "order_id": order_id,
        "hora_apertura": f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}",
        "hora_cierre": "",
        "exchange": exchange_name,
        "temp": tf_val,
        "par": symbol,
        "lado": side,
        "margen_usd": round(float(margin_usd), 2),
        "apalancamiento": round(float(leverage), 1),
        "tamano_usd": round(notional_usd, 2),
        "cantidad": float(qty),
        "entrada": float(entry_price),
        "stop_loss": float(sl_price),
        "take_profit": float(tp_price),
        "salida": None,
        "estado": "ABIERTA",
        "pnl_usd": 0.0,
        "motivo": "",
    }
    orders = load_orders()
    orders.append(order)
    save_orders(orders)
    append_journal_event(f"Orden abierta: {symbol} · {side} · ${margin_usd:,.2f} @ {entry_price:,.5g}")
    verb = "COMPRA" if side == "COMPRAR" else "VENTA"
    return True, f"{verb} abierta en {symbol} a {entry_price:,.5g} (${margin_usd:,.2f} · {leverage:.0f}x)."


def close_manual_order(order_id: str, exit_price: float, reason: str = "Cierre manual") -> tuple[bool, str, float]:
    if exit_price <= 0:
        return False, "Precio de salida inválido.", 0.0
    orders = load_orders()
    for o in orders:
        if o.get("order_id") == order_id and o.get("estado") == "ABIERTA":
            entry = float(o["entrada"])
            qty = float(o["cantidad"])
            pnl = (float(exit_price) - entry) * qty if o["lado"] == "COMPRAR" else (entry - float(exit_price)) * qty
            o["salida"] = float(exit_price)
            o["pnl_usd"] = round(float(pnl), 2)
            o["estado"] = "CERRADA"
            o["motivo"] = reason
            o["hora_cierre"] = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}"
            save_orders(orders)
            sign = "+" if o["pnl_usd"] >= 0 else ""
            append_journal_event(f"Orden cerrada: {o['par']} ({o['lado']}) · {sign}${o['pnl_usd']:,.2f} [{reason}]")
            return True, f"Cerrada {o['par']} ({o['lado']}): {sign}${o['pnl_usd']:,.2f} ({reason})", o["pnl_usd"]
    return False, "Orden no encontrada o ya cerrada.", 0.0


def evaluate_open_orders_with_prices(price_map: dict[str, float]) -> list[dict]:
    if not price_map:
        return []
    newly_closed = []
    orders = load_orders()
    changed = False
    for o in orders:
        if o.get("estado") != "ABIERTA":
            continue
        px = price_map.get(o.get("par"))
        if not px or px <= 0:
            continue
        lado = o.get("lado")
        sl = float(o.get("stop_loss") or 0)
        tp = float(o.get("take_profit") or 0)
        hit_reason = None
        if lado == "COMPRAR":
            if tp > 0 and px >= tp:
                hit_reason = "Take Profit"
            elif sl > 0 and px <= sl:
                hit_reason = "Stop Loss"
        else:
            if tp > 0 and px <= tp:
                hit_reason = "Take Profit"
            elif sl > 0 and px >= sl:
                hit_reason = "Stop Loss"
        if hit_reason:
            entry = float(o["entrada"])
            qty = float(o["cantidad"])
            pnl = (px - entry) * qty if lado == "COMPRAR" else (entry - px) * qty
            o["salida"] = float(px)
            o["pnl_usd"] = round(float(pnl), 2)
            o["estado"] = "CERRADA"
            o["motivo"] = hit_reason
            o["hora_cierre"] = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}"
            changed = True
            newly_closed.append(dict(o))
            append_journal_event(f"Auto-cierre ({hit_reason}): {o['par']} ({lado}) · ${o['pnl_usd']:+,.2f}")
    if changed:
        save_orders(orders)
    return newly_closed


def compute_manual_orders_pnl(orders: list[dict], price_map: dict[str, float] | None = None) -> dict:
    price_map = price_map or {}
    realized = 0.0
    floating = 0.0
    total_stake = 0.0
    total_payout = 0.0
    won_count = 0
    lost_count = 0
    open_orders = []
    closed_orders = []

    for o in orders:
        st_o = o.get("estado")
        margen = float(o.get("margen_usd") or o.get("tamano_usd") or 0.0)
        total_stake += margen
        if st_o == "CERRADA":
            pnl = float(o.get("pnl_usd") or 0.0)
            realized += pnl
            if pnl > 0:
                won_count += 1
                total_payout += margen + pnl
            else:
                lost_count += 1
            closed_orders.append(o)
        elif st_o == "ABIERTA":
            px = price_map.get(o.get("par"))
            entry = float(o.get("entrada") or 0.0)
            qty = float(o.get("cantidad") or 0.0)
            u_pnl = 0.0
            if px and px > 0 and entry > 0:
                u_pnl = (px - entry) * qty if o.get("lado") == "COMPRAR" else (entry - px) * qty
            floating += u_pnl
            if u_pnl > 0:
                total_payout += margen + u_pnl
            open_orders.append({**o, "precio_actual": px, "pnl_flotante": round(u_pnl, 2)})

    return {
        "realized_usd": round(realized, 2),
        "floating_usd": round(floating, 2),
        "total_orders_usd": round(realized + floating, 2),
        "total_stake_usd": round(total_stake, 2),
        "total_payout_usd": round(total_payout, 2),
        "contracts_won": won_count,
        "contracts_lost": lost_count,
        "num_runs": len(orders),
        "open_orders": open_orders,
        "closed_orders": closed_orders,
    }


def send_whatsapp_alert(cfg, payload):
    if not cfg.get("enabled"):
        return False, "Desactivado"
    msg_text = (
        f"📈 CriptoPulse · Ganancia Total\n"
        f"Par: {payload.get('moneda', 'CRIPTO')} ({payload.get('accion', 'OPERACIÓN')})\n"
        f"Ganancia Operación: +${float(payload.get('ganancia_usd', 0.0)):,.2f}\n"
        f"Ganancia Total: ${float(payload.get('ganancia_total_usd', payload.get('ganancia_usd', 0.0))):+,.2f}\n"
        f"Hora: {payload.get('hora', '')}"
    )
    if cfg.get("mode") == "webhook":
        url = (cfg.get("webhook_url") or "").strip()
        if not url:
            return False, "Falta URL de Webhook"
        body = json.dumps({**payload, "text": msg_text}).encode("utf-8")
        req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    else:
        phone = "".join(ch for ch in (cfg.get("phone") or "") if ch.isdigit())
        apikey = (cfg.get("apikey") or "").strip()
        if not phone or not apikey:
            return False, "Falta teléfono o API Key de CallMeBot"
        qs = urlencode({"phone": phone, "text": msg_text, "apikey": apikey})
        url = f"https://api.callmebot.com/whatsapp.php?{qs}"
        req = Request(url, method="GET")

    def _worker():
        try:
            with urlopen(req, timeout=8) as resp:
                _ = resp.read(64)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()
    return True, "Enviado"


def play_win_chime():
    components.html(
        """
        <script>
        try {
          const ctx = new (window.AudioContext || window.webkitAudioContext)();
          const now = ctx.currentTime;
          [587.33, 880.0, 1174.66].forEach((freq, idx) => {
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = "sine";
            osc.frequency.setValueAtTime(freq, now + idx * 0.10);
            gain.gain.setValueAtTime(0.001, now + idx * 0.10);
            gain.gain.exponentialRampToValueAtTime(0.12, now + idx * 0.10 + 0.02);
            gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.10 + 0.28);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(now + idx * 0.10);
            osc.stop(now + idx * 0.10 + 0.30);
          });
        } catch (_) {}
        </script>
        """,
        height=0,
    )


def inject_css():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 0.7rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1220px;
        }
        .signal-banner {
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 10px;
            border: 1px solid rgba(255,255,255,0.14);
        }
        .sig-buy { background: rgba(16, 185, 129, 0.14); border-color: rgba(16, 185, 129, 0.45); }
        .sig-sell { background: rgba(239, 68, 68, 0.14); border-color: rgba(239, 68, 68, 0.45); }
        .sig-wait { background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.40); }
        .sig-title { font-size: 1.25rem; font-weight: 800; margin-bottom: 4px; }
        .sig-sub { font-size: 0.88rem; opacity: 0.92; }
        .gain-modal-box {
            background: #f9fafb;
            color: #111827;
            border: 1px solid #d1d5db;
            border-radius: 16px;
            padding: 14px 18px;
            margin: 8px auto 12px auto;
            max-width: 460px;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.12);
        }
        .gain-modal-title { font-size: 1.08rem; font-weight: 800; color: #111827; margin-bottom: 4px; }
        .gain-modal-sub { font-size: 0.8rem; color: #4b5563; }
        @media (max-width: 768px) {
            .block-container { padding-left: 0.6rem !important; padding-right: 0.6rem !important; }
            .stButton > button { width: 100% !important; min-height: 44px; border-radius: 10px; font-weight: 700; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()


def _ver(v):
    try:
        return tuple(int(x) for x in v.split(".")[:2])
    except Exception:
        return (0, 0)


ST_VER = _ver(st.__version__)
if ST_VER < (1, 37):
    st.error("Actualiza Streamlit con: python -m pip install -U streamlit")
    st.stop()
STRETCH = ST_VER >= (1, 50)


def _has_pkg(mod_name):
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


HAS = {n: _has_pkg(n) for n in ("ccxt", "sklearn")}


def show_df(d):
    st.dataframe(d, hide_index=True, **({"width": "stretch"} if STRETCH else {"use_container_width": True}))


def show_plot(fig, key=None):
    st.plotly_chart(fig, key=key, **({"width": "stretch"} if STRETCH else {"use_container_width": True}))


def friendly(e):
    m = str(e)
    low = m.lower()
    if isinstance(e, ModuleNotFoundError):
        name = getattr(e, "name", "") or m
        pkg = {"sklearn": "scikit-learn"}.get(name, name)
        return f"Falta instalar '{pkg}'. Escribe en consola: python -m pip install {pkg}"
    if "cacert" in low or "certificate bundle" in low or "ssl" in low:
        return "Error de certificado SSL. Verifica certifi."
    if any(w in low for w in (
        "timed out", "timeout", "connection", "network", "getaddrinfo",
        "name resolution", "temporary failure", "max retries"
    )):
        return "Reintentando conexión con el exchange cripto (24/7)..."
    if "does not have market symbol" in low or "badsymbol" in low or "bad symbol" in low:
        return "Ese par cripto no existe en este exchange. Revisa el símbolo o cambia de exchange."
    if "429" in low or "rate limit" in low or "too many requests" in low:
        return "Límite temporal del exchange; reintentando automáticamente."
    return m[:200]


def candles_json(d):
    t = [int(pd.Timestamp(x).timestamp()) for x in d["time"]]
    return [
        {"time": a, "open": float(o), "high": float(h), "low": float(l), "close": float(c)}
        for a, o, h, l, c in zip(t, d["open"], d["high"], d["low"], d["close"])
    ]


class CryptoStore:
    def __init__(self):
        self.lock = threading.RLock()
        self.data = {}
        self.ver = {}
        self.pollers = {}
        self.exch = {}
        self.core = OrderedDict()
        self.fail_until = {}
        self.tick_count = 0
        self.engine_enabled = True
        self.active_specs = [("crypto", "binance", "BTC/USDT", "15m")]
        self._start_24_7_watchdog()

    def set_engine_enabled(self, flag: bool):
        with self.lock:
            self.engine_enabled = bool(flag)

    def is_engine_enabled(self) -> bool:
        with self.lock:
            return bool(self.engine_enabled)

    def register_active_specs(self, specs: list[tuple]):
        with self.lock:
            uniq = list(dict.fromkeys(specs))
            if uniq:
                self.active_specs = uniq[:8]

    def put_core(self, key, val):
        with self.lock:
            if key in self.core:
                self.core.move_to_end(key)
            self.core[key] = val
            while len(self.core) > 500:
                self.core.popitem(last=False)

    def get_core(self, key):
        with self.lock:
            val = self.core.get(key)
            if val is not None:
                self.core.move_to_end(key)
            return val

    def get_latest_price_map(self) -> dict[str, float]:
        out = {}
        with self.lock:
            for k, entry in self.data.items():
                parts = k.split("|")
                if len(parts) >= 3 and entry and "df" in entry and not entry["df"].empty:
                    out[parts[2]] = float(entry["df"]["close"].iloc[-1])
        return out

    def _ex(self, name):
        _configure_ssl_certs()
        with self.lock:
            ex = self.exch.get(name)
            if ex is None:
                import ccxt
                ex = getattr(ccxt, name)({"enableRateLimit": True, "timeout": 12000})
                ex.load_markets()
                self.exch[name] = ex
            return ex

    @staticmethod
    def _crypto_long(ex, sym, tf, bars):
        ms = int(ex.parse_timeframe(tf) * 1000)
        since, out = ex.milliseconds() - bars * ms, []
        guards = 0
        while len(out) < bars and guards < 50:
            guards += 1
            batch = ex.fetch_ohlcv(sym, tf, since=since, limit=1000)
            if not batch:
                break
            out += batch
            next_since = batch[-1][0] + ms
            if batch[-1][0] >= ex.milliseconds() - ms or next_since <= since:
                break
            since = next_since
        return out

    def fetch_raw(self, spec, n):
        _, exchange, sym, tf = spec
        cols = ["time", "open", "high", "low", "close", "volume"]
        ex = self._ex(exchange)
        if n > 1000:
            rows = self._crypto_long(ex, sym, tf, n)
        else:
            try:
                rows = ex.fetch_ohlcv(sym, tf, limit=n)
            except Exception:
                if n <= 300:
                    raise
                rows = ex.fetch_ohlcv(sym, tf, limit=300)
        if not rows:
            raise ValueError(f"{exchange} no devolvió velas para {sym}.")
        df = pd.DataFrame(rows, columns=cols)
        df["time"] = pd.to_datetime(df["time"], unit="ms")
        return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)

    def get(self, spec, max_age=1.0, full_n=600):
        k, now = "|".join(spec), time.time()
        with self.lock:
            e = self.data.get(k)
            if e and now - e["t"] < max_age:
                return e["df"], 0
            if e and now < e.get("retry", 0):
                return e["df"], max(1, int(now - e["t"]))
            fail_info = self.fail_until.get(k)
            if e is None and fail_info and now < fail_info[0]:
                raise RuntimeError(fail_info[1])

        try:
            if e is None:
                df = self.fetch_raw(spec, full_n)
            else:
                tail = self.fetch_raw(spec, 5)
                old = e["df"]
                if tail["time"].iloc[0] > old["time"].iloc[-1] + pd.Timedelta(seconds=TF_SEC[spec[3]]):
                    df = self.fetch_raw(spec, full_n)
                else:
                    df = (
                        pd.concat([old, tail])
                        .drop_duplicates("time", keep="last")
                        .sort_values("time")
                        .reset_index(drop=True)
                        .tail(6000)
                        .reset_index(drop=True)
                    )
            with self.lock:
                self.fail_until.pop(k, None)
                self.data[k] = {"df": df, "t": now, "retry": 0}
                self.ver[k] = self.ver.get(k, 0) + 1
            return df, 0
        except Exception as exc:
            with self.lock:
                cur = self.data.get(k)
                if cur:
                    cur["retry"] = time.time() + 2
                    return cur["df"], max(1, int(now - cur["t"]))
                self.fail_until[k] = (time.time() + 3, str(exc))
            raise

    def watch(self, spec):
        k = "|".join(spec)
        with self.lock:
            p = self.pollers.get(k)
            if p is None or not p["thread"].is_alive():
                p = {"seen": time.time(), "thread": None}
                p["thread"] = threading.Thread(target=self._poll, args=(spec,), daemon=True)
                self.pollers[k] = p
                p["thread"].start()
            else:
                p["seen"] = time.time()
        return k

    def _poll(self, spec):
        while True:
            try:
                if self.is_engine_enabled():
                    self.get(spec, max_age=1.0)
            except Exception:
                time.sleep(2.0)
                continue
            time.sleep(1.5)

    def _start_24_7_watchdog(self):
        def _loop():
            idx = 0
            while True:
                try:
                    with self.lock:
                        self.tick_count += 1
                        enabled = self.engine_enabled
                        specs = list(self.active_specs)

                    if enabled and HAS["ccxt"]:
                        if specs:
                            sp = specs[idx % len(specs)]
                            idx += 1
                            try:
                                self.get(sp, max_age=1.5)
                            except Exception:
                                pass

                        pm = self.get_latest_price_map()
                        if pm:
                            evaluate_open_orders_with_prices(pm)
                except Exception:
                    pass
                time.sleep(1.0)

        threading.Thread(target=_loop, daemon=True).start()


@st.cache_resource
def get_store():
    return CryptoStore()


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
        axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df):
    out = df.copy()
    out["ema_fast"] = ema(out["close"], 9)
    out["ema_slow"] = ema(out["close"], 21)
    out["ema_50"] = ema(out["close"], 50)
    out["rsi"] = rsi(out["close"])
    macd = ema(out["close"], 12) - ema(out["close"], 26)
    out["macd"] = macd
    out["macd_sig"] = ema(macd, 9)
    out["macd_hist"] = out["macd"] - out["macd_sig"]
    ma = out["close"].rolling(20).mean()
    sd = out["close"].rolling(20).std()
    out["bb_up"] = ma + 2 * sd
    out["bb_lo"] = ma - 2 * sd
    out["atr"] = atr(out)
    return out


def find_levels(df, k=5, lookback=250):
    d = df.tail(lookback).reset_index(drop=True)
    if len(d) < 2 * k + 1:
        return []
    highs = d["high"].to_numpy(dtype=float)
    lows = d["low"].to_numpy(dtype=float)
    piv = []
    for i in range(k, len(d) - k):
        if highs[i] == highs[i - k:i + k + 1].max():
            piv.append(float(highs[i]))
        if lows[i] == lows[i - k:i + k + 1].min():
            piv.append(float(lows[i]))
    if not piv:
        return []
    last_atr = float(d["atr"].iloc[-1]) if "atr" in d.columns else 0.0
    tol = max(last_atr * 0.6 if np.isfinite(last_atr) else 0.0, 1e-12)
    piv.sort()
    clusters = [[piv[0]]]
    for p in piv[1:]:
        if p - np.mean(clusters[-1]) <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return [(float(np.mean(c)), len(c)) for c in clusters if len(c) >= 2]


def candle_patterns(df):
    if len(df) < 2:
        return []
    c, p = df.iloc[-1], df.iloc[-2]
    body, pbody = abs(c.close - c.open), abs(p.close - p.open)
    rng = c.high - c.low
    if rng <= 0:
        return []
    upper = c.high - max(c.open, c.close)
    lower = min(c.open, c.close) - c.low
    pats = []
    if p.close < p.open and c.close > c.open and c.close >= p.open and c.open <= p.close and body > pbody:
        pats.append(("Envolvente alcista", 1))
    if p.close > p.open and c.close < c.open and c.close <= p.open and c.open >= p.close and body > pbody:
        pats.append(("Envolvente bajista", -1))
    if lower >= 2 * body and lower >= 0.5 * rng and upper <= 0.2 * rng:
        pats.append(("Martillo", 1))
    elif upper >= 2 * body and upper >= 0.5 * rng and lower <= 0.2 * rng:
        pats.append(("Estrella fugaz", -1))
    elif body <= 0.1 * rng:
        pats.append(("Doji (indecisión)", 0))
    return pats


def analyze_chart(df):
    last, prev = df.iloc[-1], df.iloc[-2]
    price = float(last.close)
    a = float(last.atr) if "atr" in df.columns else 0.0
    if not np.isfinite(a) or a <= 0:
        a = max(price * 0.001, 1e-9)
    lv = find_levels(df)
    support = sorted([l for l in lv if l[0] < price], key=lambda x: price - x[0])[:3]
    resist = sorted([l for l in lv if l[0] >= price], key=lambda x: x[0] - price)[:3]

    n = min(50, len(df))
    y = df["close"].tail(n).to_numpy(dtype=float)
    slope = np.polyfit(np.arange(n), y, 1)[0] if n >= 2 else 0.0
    strength = slope * n / a if a > 0 else 0.0
    ema50 = float(last.ema_50) if "ema_50" in df.columns and np.isfinite(last.ema_50) else float(ema(df["close"], 50).iloc[-1])
    trend = "alcista" if strength > 3 and price > ema50 else "bajista" if strength < -3 and price < ema50 else "lateral"

    near = lambda lvl: abs(price - lvl) <= a
    near_sup = bool(support) and near(support[0][0])
    near_res = bool(resist) and near(resist[0][0])

    bias, notes = 0, []
    for name, d in candle_patterns(df):
        if d > 0 and near_sup:
            bias += 1
            notes.append(f"✅ {name} sobre un soporte")
        elif d < 0 and near_res:
            bias -= 1
            notes.append(f"🔻 {name} bajo una resistencia")
        else:
            notes.append(f"➖ {name} (lejos de soporte/resistencia)")

    for lvl, _ in lv:
        if prev.close <= lvl < price and price - lvl <= 1.5 * a:
            bias += 1
            notes.append(f"✅ Ruptura alcista de {lvl:,.5g}")
            break
    for lvl, _ in lv:
        if prev.close >= lvl > price and lvl - price <= 1.5 * a:
            bias -= 1
            notes.append(f"🔻 Ruptura bajista de {lvl:,.5g}")
            break

    if trend == "alcista" and near_sup:
        bias += 1
        notes.append("✅ Retroceso a soporte en tendencia alcista")
    if trend == "bajista" and near_res:
        bias -= 1
        notes.append("🔻 Rebote a resistencia en tendencia bajista")

    vmean = df["volume"].tail(21).iloc[:-1].mean()
    if vmean and vmean > 0 and last.volume > 2 * vmean:
        notes.append("📢 Volumen superior a 2x el promedio")

    return {"trend": trend, "support": support, "resistance": resist, "bias": bias, "notes": notes}


def get_score(df):
    last, prev = df.iloc[-1], df.iloc[-2]
    score, reasons = 0, []
    if last.ema_fast > last.ema_slow:
        score += 1
        reasons.append("✅ EMA 9 > EMA 21 (impulso alcista)")
    else:
        score -= 1
        reasons.append("🔻 EMA 9 < EMA 21 (impulso bajista)")
    if prev.ema_fast <= prev.ema_slow and last.ema_fast > last.ema_slow:
        score += 1
        reasons.append("✅ Cruce alcista reciente de EMAs")
    elif prev.ema_fast >= prev.ema_slow and last.ema_fast < last.ema_slow:
        score -= 1
        reasons.append("🔻 Cruce bajista reciente de EMAs")
    if last.rsi < 30:
        score += 1
        reasons.append(f"✅ RSI {last.rsi:.0f}: sobreventa (posible rebote)")
    elif last.rsi > 70:
        score -= 1
        reasons.append(f"🔻 RSI {last.rsi:.0f}: sobrecompra (posible retroceso)")
    else:
        reasons.append(f"➖ RSI {last.rsi:.0f}: zona neutral")
    if last.macd_hist > 0 and last.macd_hist > prev.macd_hist:
        score += 1
        reasons.append("✅ MACD creciendo al alza")
    elif last.macd_hist < 0 and last.macd_hist < prev.macd_hist:
        score -= 1
        reasons.append("🔻 MACD cayendo a la baja")
    if last.close < last.bb_lo:
        score += 1
        reasons.append("✅ Precio debajo de Bollinger inferior")
    elif last.close > last.bb_up:
        score -= 1
        reasons.append("🔻 Precio arriba de Bollinger superior")
    return score, reasons


def build_features(df):
    c = df["close"]
    f = pd.DataFrame(index=df.index)
    f["ret1"] = c.pct_change(1)
    f["ret3"] = c.pct_change(3)
    f["ret5"] = c.pct_change(5)
    f["rsi"] = df["rsi"]
    f["macd_hist_n"] = df["macd_hist"] / c
    f["ema_diff"] = (df["ema_fast"] - df["ema_slow"]) / c
    f["bb_pos"] = (c - df["bb_lo"]) / (df["bb_up"] - df["bb_lo"]).replace(0, np.nan)
    f["atr_pct"] = df["atr"] / c
    v = df["volume"].replace(0, np.nan)
    f["vol_chg"] = (v / v.rolling(20).mean()).fillna(1.0)
    return f.replace([np.inf, -np.inf], np.nan)


@st.cache_data(show_spinner=False, max_entries=64)
def ai_predict(_df, key):
    from sklearn.ensemble import RandomForestClassifier
    X = build_features(_df)
    y = (_df["close"].shift(-HORIZON) > _df["close"]).astype(int)
    data = X.copy()
    data["y"] = y
    data = data.iloc[:-HORIZON].dropna()
    if len(data) < 150:
        return None
    split = int(len(data) * 0.75)
    train, test = data.iloc[:split], data.iloc[split:]
    model = RandomForestClassifier(
        n_estimators=150, max_depth=4, min_samples_leaf=20,
        random_state=42, n_jobs=1
    )
    model.fit(train[FEATURES], train["y"])
    acc = float(model.score(test[FEATURES], test["y"]))
    base = float(max(test["y"].mean(), 1 - test["y"].mean()))
    model.fit(data[FEATURES], data["y"])
    last = X.iloc[[-1]][FEATURES]
    if last.isna().values.any() or len(model.classes_) < 2:
        return None
    return {
        "p_up": float(model.predict_proba(last)[0][1]),
        "acc": acc, "base": base,
        "reliable": acc >= base + 0.02, "n": len(data)
    }


def decide(side, ai):
    if ai is None:
        return side, "Señal basada en indicadores técnicos y soportes/resistencias."
    p = ai["p_up"]
    if not ai["reliable"]:
        return side, f"IA neutral aquí ({ai['acc']:.0%}). Se prioriza la lectura técnica."
    if side == "COMPRAR":
        return ("COMPRAR", "✅ Señal de COMPRA confirmada por técnica e IA.") if p >= 0.55 else ("ESPERAR", "⚠️ Técnica alcista pero la IA sugiere cautela.") if p <= 0.45 else ("COMPRAR", "✅ Señal de COMPRA con IA neutral.")
    if side == "VENDER":
        return ("VENDER", "✅ Señal de VENTA confirmada por técnica e IA.") if p <= 0.45 else ("ESPERAR", "⚠️ Técnica bajista pero la IA sugiere cautela.") if p >= 0.55 else ("VENDER", "✅ Señal de VENTA con IA neutral.")
    return "ESPERAR", "Sin señal clara de compra o venta por ahora: espera confirmación."


def get_levels(df, verdict, chart):
    if verdict == "ESPERAR":
        return None
    last = df.iloc[-1]
    entry, a = float(last.close), float(last.atr)
    if not np.isfinite(a) or a <= 0:
        return None
    if verdict == "COMPRAR":
        stop = entry - 1.5 * a
        if chart["support"] and 0 < entry - chart["support"][0][0] <= 3 * a:
            stop = chart["support"][0][0] - 0.3 * a
        stop = min(stop, entry - 0.8 * a)
        tp = entry + 2 * (entry - stop)
    else:
        stop = entry + 1.5 * a
        if chart["resistance"] and 0 < chart["resistance"][0][0] - entry <= 3 * a:
            stop = chart["resistance"][0][0] + 0.3 * a
        stop = max(stop, entry + 0.8 * a)
        tp = entry - 2 * (stop - entry)
    return {"entrada": entry, "stop_loss": stop, "take_profit": tp}


@st.cache_data(show_spinner=False, max_entries=32)
def score_series(_df, key, first):
    out = np.full(len(_df), np.nan)
    start_idx = max(first, 60)
    for i in range(start_idx, len(_df)):
        sl = _df.iloc[max(0, i - 299):i + 1]
        s, _ = get_score(sl)
        out[i] = s + analyze_chart(sl)["bias"]
    return out


def signal_events(sig_df, key, min_score, n_last=120):
    first = max(60, len(sig_df) - n_last - 1)
    sc = score_series(sig_df, key, first)
    events, prev = [], 0
    for i in range(first, len(sig_df)):
        side = 1 if sc[i] >= min_score else -1 if sc[i] <= -min_score else 0
        if side != 0 and side != prev and i >= len(sig_df) - n_last:
            row = sig_df.iloc[i]
            buy = side > 0
            events.append({
                "time": row["time"],
                "side": "COMPRAR" if buy else "VENDER",
                "y": float(row["low"] - 0.5 * row["atr"] if buy else row["high"] + 0.5 * row["atr"])
            })
        prev = side
    return events


def make_signal_id(ex_name, sym, tf_val, hora_senal, accion):
    raw = f"crypto|{ex_name}|{sym}|{tf_val}|{hora_senal}|{accion}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def load_log():
    with LOG_LOCK:
        if os.path.exists(LOG_FILE):
            try:
                df = pd.read_csv(LOG_FILE)
                rows = df.to_dict("records")
                for r in rows:
                    if not r.get("signal_id"):
                        r["signal_id"] = make_signal_id(
                            "", r.get("moneda", ""), r.get("temp", ""),
                            r.get("hora_senal", ""), r.get("accion", "")
                        )
                    if "resuelta_en" not in r:
                        r["resuelta_en"] = ""
                    if "ganancia_usd" not in r:
                        r["ganancia_usd"] = 0.0
                return rows
            except Exception:
                return []
        return []


def save_log(rows):
    with LOG_LOCK:
        try:
            df = pd.DataFrame(rows, columns=LOG_COLS) if rows else pd.DataFrame(columns=LOG_COLS)
            tmp = f"{LOG_FILE}.tmp"
            df.to_csv(tmp, index=False)
            os.replace(tmp, LOG_FILE)
        except Exception:
            pass


def naive_ts(t):
    t = pd.Timestamp(t)
    return t.tz_convert(None) if t.tzinfo else t


def compute_bot_pnl(log_rows, capital, risk_pct, compound=True):
    bal = float(capital)
    wins = 0
    losses = 0
    open_cnt = 0
    r_total = 0.0
    win_events = []

    for row in log_rows:
        st_val = str(row.get("estado", ""))
        if st_val == "Abierta":
            open_cnt += 1
            continue
        if st_val == "✅ Take profit":
            r_trade = 2.0
            wins += 1
        elif st_val == "❌ Stop loss":
            r_trade = -1.0
            losses += 1
        else:
            continue

        r_total += r_trade
        risk_amount = (bal if compound else float(capital)) * (risk_pct / 100.0)
        delta_usd = risk_amount * r_trade
        bal += delta_usd

        if delta_usd > 0:
            win_events.append({
                "signal_id": row.get("signal_id", ""),
                "moneda": row.get("moneda", ""),
                "accion": row.get("accion", ""),
                "temp": row.get("temp", ""),
                "hora": row.get("resuelta_en") or row.get("registrada") or "",
                "ganancia_usd": delta_usd,
                "r": r_trade,
            })

    net_usd = bal - float(capital)
    net_pct = (net_usd / float(capital) * 100.0) if capital > 0 else 0.0
    resolved = wins + losses
    winrate = (wins / resolved * 100.0) if resolved > 0 else 0.0
    return {
        "balance": bal,
        "net_usd": net_usd,
        "net_pct": net_pct,
        "r_total": r_total,
        "wins": wins,
        "losses": losses,
        "resolved": resolved,
        "open": open_cnt,
        "winrate": winrate,
        "win_events": list(reversed(win_events)),
    }


def compute_grand_total(capital, risk_pct, compound, price_map=None):
    log_rows = load_log()
    orders_rows = load_orders()

    sig_pnl = compute_bot_pnl(log_rows, capital, risk_pct, compound)
    ord_pnl = compute_manual_orders_pnl(orders_rows, price_map or {})
    total_gain_usd = round(sig_pnl["net_usd"] + ord_pnl["total_orders_usd"], 2)
    realized_gain_usd = round(sig_pnl["net_usd"] + ord_pnl["realized_usd"], 2)
    return {
        "sig_pnl": sig_pnl,
        "ord_pnl": ord_pnl,
        "total_gain_usd": total_gain_usd,
        "realized_gain_usd": realized_gain_usd,
    }


def notify_total_and_wins(grand, sound_enabled, wa_cfg):
    total_gain = float(grand["total_gain_usd"])
    prev_total = st.session_state.get("last_notified_total_gain")

    if prev_total is None:
        st.session_state["last_notified_total_gain"] = total_gain
    elif total_gain > float(prev_total) + 0.009:
        delta = round(total_gain - float(prev_total), 2)
        st.session_state["last_notified_total_gain"] = total_gain
        st.session_state["gain_box_closed"] = False
        st.toast(f"Ganancia Total: ${total_gain:+,.2f} (+${delta:,.2f})", icon="💰")
        send_whatsapp_alert(
            wa_cfg,
            {
                "moneda": "CARTERA CRIPTO",
                "accion": "GANANCIA TOTAL",
                "temp": "24/7",
                "ganancia_usd": delta,
                "ganancia_total_usd": total_gain,
                "hora": f"{pd.Timestamp.now():%H:%M:%S}",
            },
        )
        if sound_enabled:
            play_win_chime()
    elif total_gain < float(prev_total):
        st.session_state["last_notified_total_gain"] = total_gain


def render_central_gain_modal(grand, sound_enabled, wa_cfg):
    notify_total_and_wins(grand, sound_enabled, wa_cfg)
    if st.session_state.get("gain_box_closed", False):
        return

    total_gain = float(grand["total_gain_usd"])
    sign = "+" if total_gain > 0 else ""
    st.markdown(
        f"""
        <div class="gain-modal-box">
          <div class="gain-modal-title">Ganancia Total {sign}{total_gain:,.2f}</div>
          <div class="gain-modal-sub">
            Cerradas: ${grand['realized_gain_usd']:+,.2f} · Flotante: ${grand['ord_pnl']['floating_usd']:+,.2f}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Cerrar", key="btn_close_gain_modal"):
        st.session_state["gain_box_closed"] = True
        st.rerun()


def render_signal_card(sym: str, r: dict, min_score: int):
    v = r["verdict"]
    if v == "COMPRAR":
        cls, badge = "sig-buy", f"🟢 COMPRAR {sym}"
    elif v == "VENDER":
        cls, badge = "sig-sell", f"🔴 VENDER {sym}"
    else:
        cls, badge = "sig-wait", f"🟡 ESPERAR · {sym}"

    lv_txt = ""
    if r.get("levels"):
        lv = r["levels"]
        lv_txt = (
            f" · Entrada: <b>{lv['entrada']:,.5g}</b>"
            f" · Stop Loss: <b>{lv['stop_loss']:,.5g}</b>"
            f" · Take Profit: <b>{lv['take_profit']:,.5g}</b>"
        )

    st.markdown(
        f"""
        <div class="signal-banner {cls}">
          <div class="sig-title">{badge} <span style="font-size:0.9rem;font-weight:600;">({r['score']} / ±{min_score} · Tendencia {r['chart']['trend']})</span></div>
          <div class="sig-sub">{r['note']}{lv_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_trade_ticket(sym: str, price: float, exchange_name: str, tf_val: str, prefix: str = "main"):
    c1, c2 = st.columns(2)
    margen = c1.number_input("Monto ($ USD)", min_value=5.0, max_value=1_000_000.0, value=100.0, step=10.0, key=f"{prefix}_m_{sym}")
    apal = c2.selectbox("Apalancamiento", [1.0, 2.0, 3.0, 5.0, 10.0], index=0, key=f"{prefix}_lev_{sym}")

    c3, c4 = st.columns(2)
    sl_pct = c3.number_input("Stop Loss (%)", min_value=0.1, max_value=50.0, value=1.5, step=0.1, key=f"{prefix}_sl_{sym}")
    tp_pct = c4.number_input("Take Profit (%)", min_value=0.1, max_value=100.0, value=3.0, step=0.1, key=f"{prefix}_tp_{sym}")

    b_buy, b_sell = st.columns(2)
    with b_buy:
        if st.button(f"🟢 COMPRAR {sym}", type="primary", key=f"{prefix}_btn_buy_{sym}"):
            ok, msg = open_manual_order("COMPRAR", sym, exchange_name, tf_val, price, margen, apal, sl_pct, tp_pct)
            st.session_state["gain_box_closed"] = False
            st.success(msg) if ok else st.warning(msg)
            if ok:
                st.rerun()
    with b_sell:
        if st.button(f"🔴 VENDER {sym}", key=f"{prefix}_btn_sell_{sym}"):
            ok, msg = open_manual_order("VENDER", sym, exchange_name, tf_val, price, margen, apal, sl_pct, tp_pct)
            st.session_state["gain_box_closed"] = False
            st.success(msg) if ok else st.warning(msg)
            if ok:
                st.rerun()
    st.caption(f"Precio: **{price:,.5g}** · Posición: **${margen * apal:,.2f}**")


def register(sym, r, ex_name, tf_val, capital, risk_pct, compound):
    k = f"logv_crypto_{ex_name}_{sym}_{tf_val}"
    prev = st.session_state.get(k)
    st.session_state[k] = r["verdict"]
    log = load_log()
    dirty = False

    if prev is not None and prev != r["verdict"] and r["verdict"] != "ESPERAR" and r["levels"]:
        lv = r["levels"]
        hora_s = str(naive_ts(r["sig"]["time"].iloc[-1]))
        log.append({
            "signal_id": make_signal_id(ex_name, sym, tf_val, hora_s, r["verdict"]),
            "hora_senal": hora_s,
            "registrada": f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}",
            "resuelta_en": "",
            "fuente": "crypto",
            "temp": tf_val,
            "moneda": sym,
            "accion": r["verdict"],
            "entrada": float(lv["entrada"]),
            "stop_loss": float(lv["stop_loss"]),
            "take_profit": float(lv["take_profit"]),
            "estado": "Abierta",
            "ganancia_usd": 0.0,
        })
        append_journal_event(f"Señal {r['verdict']} en {sym} ({tf_val}) @ {lv['entrada']:,.5g}")
        dirty = True

    open_ = [
        e for e in log
        if e["estado"] == "Abierta" and e["moneda"] == sym and e["fuente"] == "crypto" and e["temp"] == tf_val
    ]
    if open_:
        full = r["full"]
        times = pd.to_datetime(full["time"]).dt.tz_localize(None)
        for e in open_:
            sub = full[times > pd.Timestamp(e["hora_senal"])]
            long_ = e["accion"] == "COMPRAR"
            for hi, lo in zip(sub["high"], sub["low"]):
                if (lo <= e["stop_loss"]) if long_ else (hi >= e["stop_loss"]):
                    e["estado"] = "❌ Stop loss"
                    e["resuelta_en"] = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}"
                    e["ganancia_usd"] = round(-float(capital) * (float(risk_pct) / 100.0), 2)
                    dirty = True
                    break
                if (hi >= e["take_profit"]) if long_ else (lo <= e["take_profit"]):
                    e["estado"] = "✅ Take profit"
                    e["resuelta_en"] = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}"
                    e["ganancia_usd"] = round(float(capital) * (float(risk_pct) / 100.0) * 2.0, 2)
                    dirty = True
                    break

    if dirty:
        save_log(log)


def make_chart(df, title, chart, events=None, levels=None):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.04)
    fig.add_trace(
        go.Candlestick(x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="Precio"),
        1, 1
    )
    for col, color in [("ema_fast", "#f5a623"), ("ema_slow", "#4a90e2")]:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df["time"], y=df[col], name=col, line=dict(width=1.3, color=color)), 1, 1)
    for lvl, t in chart["support"]:
        fig.add_hline(y=lvl, line_dash="dash", line_color="#26a69a", annotation_text=f"Soporte ({t})", row=1, col=1)
    for lvl, t in chart["resistance"]:
        fig.add_hline(y=lvl, line_dash="dash", line_color="#ef5350", annotation_text=f"Resistencia ({t})", row=1, col=1)
    if levels:
        fig.add_hline(y=levels["stop_loss"], line_dash="dot", line_color="#ff5252", annotation_text="SL", row=1, col=1)
        fig.add_hline(y=levels["take_profit"], line_dash="dot", line_color="#00e676", annotation_text="TP", row=1, col=1)
    ev = [e for e in (events or []) if e["time"] >= df["time"].iloc[0]]
    for side, shape, col in (("COMPRAR", "triangle-up", "#00e676"), ("VENDER", "triangle-down", "#ff5252")):
        pts = [e for e in ev if e["side"] == side]
        if pts:
            fig.add_trace(
                go.Scatter(
                    x=[e["time"] for e in pts], y=[e["y"] for e in pts], mode="markers",
                    name=f"Señal {side}", marker=dict(symbol=shape, size=13, color=col)
                ),
                1, 1
            )
    if "rsi" in df.columns:
        fig.add_trace(go.Scatter(x=df["time"], y=df["rsi"], name="RSI", line=dict(color="#b388ff")), 2, 1)
    fig.add_hline(y=70, line_dash="dot", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", row=2, col=1)
    fig.update_layout(
        template="plotly_dark", title=title, height=430, xaxis_rangeslider_visible=False,
        margin=dict(l=6, r=6, t=36, b=6), legend=dict(orientation="h"), uirevision="keep",
    )
    return fig


def render_realtime_chart(exchange_name, sym, tf, chart, events, levels=None, key="", fallback_df=None):
    if fallback_df is None or fallback_df.empty:
        return
    sub_df = fallback_df.tail(180).copy()
    c_data = json.dumps(candles_json(sub_df))
    markers_data = []
    for e in (events or []):
        if e["time"] >= sub_df["time"].iloc[0]:
            markers_data.append({
                "time": int(pd.Timestamp(e["time"]).timestamp()),
                "position": "belowBar" if e["side"] == "COMPRAR" else "aboveBar",
                "color": "#00e676" if e["side"] == "COMPRAR" else "#ff5252",
                "shape": "arrowUp" if e["side"] == "COMPRAR" else "arrowDown",
                "text": e["side"],
            })

    price_lines = []
    for lvl, t in chart.get("support", []):
        price_lines.append({"price": float(lvl), "color": "#26a69a", "title": f"S ({t})"})
    for lvl, t in chart.get("resistance", []):
        price_lines.append({"price": float(lvl), "color": "#ef5350", "title": f"R ({t})"})
    if levels:
        price_lines.append({"price": float(levels["stop_loss"]), "color": "#ff5252", "title": "SL"})
        price_lines.append({"price": float(levels["take_profit"]), "color": "#00e676", "title": "TP"})

    html_code = f"""
    <div id="rt_box" style="width:100%;height:380px;border-radius:12px;overflow:hidden;background:#0e1117;"></div>
    <script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
    <script>
    (function() {{
      const container = document.getElementById("rt_box");
      if (!window.LightweightCharts || !container) return;
      const chart = LightweightCharts.createChart(container, {{
        width: container.clientWidth || 700,
        height: 380,
        layout: {{ background: {{ color: "#0e1117" }}, textColor: "#d1d5db" }},
        grid: {{ vertLines: {{ color: "#1f2937" }}, horzLines: {{ color: "#1f2937" }} }},
        timeScale: {{ timeVisible: true, secondsVisible: false }},
        rightPriceScale: {{ borderColor: "#374151" }},
      }});
      const series = chart.addCandlestickSeries({{
        upColor: "#10b981", downColor: "#ef4444",
        borderUpColor: "#10b981", borderDownColor: "#ef4444",
        wickUpColor: "#10b981", wickDownColor: "#ef4444",
      }});
      const candles = {c_data};
      series.setData(candles);
      const markers = {json.dumps(markers_data)};
      if (markers.length && series.setMarkers) series.setMarkers(markers);
      const lines = {json.dumps(price_lines)};
      lines.forEach(l => series.createPriceLine({{
        price: l.price, color: l.color, lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: l.title
      }}));
      window.addEventListener("resize", () => {{
        chart.applyOptions({{ width: container.clientWidth || 700 }});
      }});
    }})();
    </script>
    """
    components.html(html_code, height=390)
    show_plot(
        make_chart(fallback_df.tail(120), f"{sym} · {tf} ({exchange_name.upper()}) · Indicadores & RSI", chart, events, levels=levels),
        key=f"plt_{key}",
    )


EMOJI = {"COMPRAR": "🟢 COMPRAR", "VENDER": "🔴 VENDER", "ESPERAR": "🟡 ESPERAR"}

if "gain_box_closed" not in st.session_state:
    st.session_state["gain_box_closed"] = False

STORE = get_store()

with st.sidebar:
    st.header("⚙️ Ajustes 24/7 & Señales")
    exchange = st.selectbox("Exchange Cripto", ["binance", "bybit", "kraken", "coinbase", "okx", "kucoin"])
    tf = st.selectbox("Temporalidad", ["1m", "5m", "15m", "1h", "4h", "1d"], index=2)

    watch = st.text_area("Pares cripto (separados por coma)", DEFAULT_CRYPTO_LIST, height=85, key="w_crypto")
    raw_symbols = [x.strip() for x in watch.split(",") if x.strip()]
    symbols = [resolve_crypto_symbol(x) for x in raw_symbols if resolve_crypto_symbol(x)]
    symbols = list(dict.fromkeys(symbols))
    if symbols:
        STORE.register_active_specs([("crypto", exchange, s, tf) for s in symbols])

    st.divider()
    if st.button("🔔 Mostrar cuadro Ganancia Total"):
        st.session_state["gain_box_closed"] = False
        st.rerun()

    wa_enabled = st.checkbox("Alertas WhatsApp", value=False)
    wa_mode = st.radio("Método", ["CallMeBot", "Webhook JSON"], horizontal=True)
    wa_phone, wa_key, wa_webhook = "", "", ""
    if wa_mode == "CallMeBot":
        wa_phone = st.text_input("Teléfono (ej. 573001234567)", placeholder="573001234567")
        wa_key = st.text_input("API Key CallMeBot", type="password")
    else:
        wa_webhook = st.text_input("URL Webhook POST", placeholder="https://tu-webhook.example/win")

    wa_cfg = {
        "enabled": wa_enabled,
        "mode": "webhook" if wa_mode == "Webhook JSON" else "callmebot",
        "phone": wa_phone,
        "apikey": wa_key,
        "webhook_url": wa_webhook,
    }

    st.divider()
    st.subheader("🛡️ Trust Wallet")
    w_sidebar = load_wallet_state()
    net_choice = st.selectbox(
        "Red Trust Wallet",
        list(TRUST_NETWORKS.keys()),
        index=list(TRUST_NETWORKS.keys()).index(w_sidebar.get("network"))
        if w_sidebar.get("network") in TRUST_NETWORKS else 0,
    )
    wallet_addr_input = st.text_input(
        "Dirección (0x...)",
        value=w_sidebar.get("address", ""),
        placeholder="0x...",
    ).strip()
    if st.button("💾 Guardar Wallet"):
        if wallet_addr_input and not is_valid_wallet_address(wallet_addr_input):
            st.warning("Dirección 0x... no válida.")
        else:
            w_sidebar["address"] = wallet_addr_input
            w_sidebar["network"] = net_choice
            save_wallet_state(w_sidebar)
            st.success("Guardada.")

    st.divider()
    cap_init = st.number_input("Capital base ($)", min_value=10.0, max_value=10_000_000.0, value=1000.0, step=50.0)
    risk_trade = st.slider("Riesgo por operación (%)", 0.2, 10.0, 1.0, 0.1)
    compound_pnl = st.checkbox("Interés compuesto", value=True)
    sound_alert = st.checkbox("🔔 Sonido al ganar", value=False)
    use_ai = st.checkbox("🤖 Usar IA", value=HAS["sklearn"], disabled=not HAS["sklearn"])
    closed_only = st.checkbox("Solo velas cerradas", value=True)
    min_score = st.slider("Sensibilidad", 2, 5, 3)
    refresh = st.slider("Refresco UI (seg)", 2, 30, 5)
    st.caption("⚠️ Herramienta de análisis cripto, no asesoría financiera.")

if not HAS["ccxt"]:
    st.warning("Falta instalar 'ccxt'. Ejecuta: python -m pip install ccxt")
    st.stop()


def spec_of(sym):
    return ("crypto", exchange, sym, tf)


def prefetch(syms):
    if len(syms) < 2:
        return

    def one(s):
        try:
            STORE.get(spec_of(s), 1.0)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=min(4, len(syms))) as pool:
        list(pool.map(one, syms))


def analyze(sym):
    spec = spec_of(sym)
    raw, stale = STORE.get(spec, 1.0)
    if raw is None or len(raw) < 60:
        raise ValueError("Pocos datos para calcular indicadores")
    full = add_indicators(raw)
    sig_df = full.iloc[:-1] if closed_only else full
    if len(sig_df) < 60:
        raise ValueError("Pocos datos cerrados para calcular indicadores")
    ai_on = bool(use_ai and HAS["sklearn"])
    ck = (
        spec, str(sig_df["time"].iloc[-1]), closed_only, ai_on, min_score,
        0.0 if closed_only else float(sig_df["close"].iloc[-1])
    )
    core = STORE.get_core(ck)
    if core is None:
        chart = analyze_chart(sig_df)
        score, reasons = get_score(sig_df)
        score += chart["bias"]
        reasons = reasons + chart["notes"]
        side = "COMPRAR" if score >= min_score else "VENDER" if score <= -min_score else "ESPERAR"
        ai = None
        if ai_on:
            try:
                ai = ai_predict(sig_df, ck)
            except Exception:
                ai = None
        verdict, note = decide(side, ai)
        core = {
            "rule": side, "score": score, "reasons": reasons, "ai": ai,
            "verdict": verdict, "note": note, "chart": chart,
            "levels": get_levels(sig_df, verdict, chart), "rsi": float(sig_df["rsi"].iloc[-1])
        }
        STORE.put_core(ck, core)
    return {**core, "full": full, "sig": sig_df, "price": float(full["close"].iloc[-1]), "stale": stale}


tab_sum, tab_ops, tab_tx, tab_jrn = st.tabs([
    "Summary & Tiempo Real",
    "Operar",
    "Transactions",
    "Journal",
])

with tab_sum:
    if not symbols:
        st.info("Escribe al menos un par cripto en la barra lateral.")
    else:
        chosen = st.selectbox("Par cripto", symbols, key="active_sym_sum")

        def render_main_live():
            try:
                if STORE.is_engine_enabled():
                    r = analyze(chosen)
                    STORE.watch(spec_of(chosen))
                    try:
                        evaluate_open_orders_with_prices({chosen: r["price"]})
                        register(chosen, r, exchange, tf, cap_init, risk_trade, compound_pnl)
                    except Exception:
                        pass
                else:
                    r = None
            except Exception as e:
                st.warning(f"Cargando {chosen}: {friendly(e)}")
                r = None

            pm_now = STORE.get_latest_price_map()
            if r:
                pm_now[chosen] = r["price"]
            grand_now = compute_grand_total(cap_init, risk_trade, compound_pnl, pm_now)

            render_central_gain_modal(grand_now, sound_alert, wa_cfg)

            if r:
                render_signal_card(chosen, r, min_score)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Precio", f"{r['price']:,.5g}")
                m2.metric("Señal", EMOJI[r["verdict"]])
                m3.metric("RSI (14)", f"{r['rsi']:.1f}")
                m4.metric("Ganancia Total", f"${grand_now['total_gain_usd']:+,.2f}")

                try:
                    ev = signal_events(
                        r["sig"], ("crypto", exchange, chosen, tf, str(r["sig"]["time"].iloc[-1]), closed_only),
                        min_score
                    )
                except Exception:
                    ev = []

                render_realtime_chart(
                    exchange, chosen, tf, r["chart"], ev,
                    levels=r.get("levels"), key=f"{exchange}_{chosen}_{tf}", fallback_df=r["full"]
                )

                render_trade_ticket(chosen, r["price"], exchange, tf, prefix="sum")

                with st.expander("📊 Motivos de la señal y niveles técnicos", expanded=True):
                    for line in r["reasons"]:
                        st.write(line)
                    if r["levels"]:
                        st.info(
                            f"Entrada: **{r['levels']['entrada']:,.5g}** · "
                            f"Stop Loss: **{r['levels']['stop_loss']:,.5g}** · "
                            f"Take Profit: **{r['levels']['take_profit']:,.5g}**"
                        )

            c_b1, c_b2 = st.columns(2)
            with c_b1:
                if STORE.is_engine_enabled():
                    if st.button("Stop 24/7", type="primary", key="btn_stop_247"):
                        STORE.set_engine_enabled(False)
                        append_journal_event("Motor 24/7 pausado.")
                        st.rerun()
                else:
                    if st.button("▶ Start 24/7", type="primary", key="btn_start_247"):
                        STORE.set_engine_enabled(True)
                        append_journal_event("Motor 24/7 reanudado.")
                        st.rerun()
            with c_b2:
                if st.button("🔄 Actualizar ahora", key="btn_force_refresh"):
                    st.rerun()

        st.fragment(run_every=max(refresh, 2))(render_main_live)()

with tab_ops:
    if not symbols:
        st.info("Escribe al menos un par cripto en la barra lateral.")
    else:
        def render_scanner_and_ops():
            prefetch(symbols)
            rows = []
            pm = {}
            for s in symbols:
                try:
                    r = analyze(s)
                    pm[s] = r["price"]
                    register(s, r, exchange, tf, cap_init, risk_trade, compound_pnl)
                    rows.append({
                        "_o": 0 if r["verdict"] != "ESPERAR" else 1,
                        "Par": s,
                        "Precio": f"{r['price']:,.5g}",
                        "Señal": EMOJI[r["verdict"]],
                        "Puntaje": f"{r['score']} / ±{min_score}",
                        "Tendencia": r["chart"]["trend"],
                        "RSI": round(r["rsi"], 1),
                    })
                except Exception as e:
                    rows.append({"_o": 2, "Par": s, "Señal": "⚠️ Reintentando", "Tendencia": friendly(e)[:38]})
            try:
                evaluate_open_orders_with_prices(pm)
            except Exception:
                pass
            rows.sort(key=lambda x: x["_o"])
            st.markdown("#### 🔎 Escáner de señales en vivo")
            show_df(pd.DataFrame(rows).drop(columns="_o"))

            op_sym = st.selectbox("Par para abrir orden", symbols, key="op_tab_sym")
            cur_px = pm.get(op_sym) or STORE.get_latest_price_map().get(op_sym, 0.0)
            if cur_px > 0:
                render_trade_ticket(op_sym, cur_px, exchange, tf, prefix="ops")

            ord_op = compute_manual_orders_pnl(load_orders(), pm)
            if ord_op["open_orders"]:
                st.markdown("#### 📂 Posiciones abiertas")
                for idx, op in enumerate(ord_op["open_orders"]):
                    u_sign = "+" if op["pnl_flotante"] >= 0 else ""
                    a1, a2 = st.columns([3, 1])
                    a1.write(
                        f"**{op['par']}** · {op['lado']} @ `{op['entrada']:,.5g}` · "
                        f"P/L: **{u_sign}${op['pnl_flotante']:,.2f}**"
                    )
                    if a2.button("Cerrar", key=f"op_close_{op['order_id']}_{idx}"):
                        ok, msg, pnl_val = close_manual_order(op["order_id"], pm.get(op["par"]) or op["entrada"])
                        if ok:
                            st.session_state["gain_box_closed"] = False
                            st.success(msg)
                            if pnl_val > 0 and sound_alert:
                                play_win_chime()
                            st.rerun()

        st.fragment(run_every=max(refresh, 4))(render_scanner_and_ops)()

with tab_tx:
    st.subheader("Transactions")
    pm_tx = STORE.get_latest_price_map()
    ord_tx = compute_manual_orders_pnl(load_orders(), pm_tx)
    all_tx = list(reversed(ord_tx["open_orders"])) + list(reversed(ord_tx["closed_orders"]))
    if all_tx:
        show_df(pd.DataFrame(all_tx))
    else:
        st.info("Sin transacciones registradas todavía.")

    log_rows = load_log()
    if log_rows:
        st.markdown("#### Historial de señales del bot")
        show_df(pd.DataFrame(log_rows).iloc[::-1])

with tab_jrn:
    st.subheader("Journal · Registro 24/7")
    j_rows = load_journal()
    if j_rows:
        show_df(pd.DataFrame(j_rows).iloc[::-1])
    else:
        st.info("Sin eventos en el Journal todavía.")
