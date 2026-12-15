"""
Bot de señales v6.5 (Nube 24/7 Autónomo + Interfaz Móvil Summary / Ganancia Total)
- Motor autónomo 24/7 en segundo plano: actualiza precios, evalúa señales y ejecuta Stop Loss / Take Profit
  cada segundo incluso cuando cierras el navegador del teléfono.
- Compatible 100% con despliegue en nube (Railway, Render, VPS, Streamlit Cloud) sin conflictos de puerto.
- Interfaz móvil estilo Summary / Operar / Transactions / Journal + Trust Wallet + alertas WhatsApp.
  NO guarda llaves privadas ni claves API en el código. No es asesoría financiera.

Comando nube:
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
    page_title="Summary · Bot Cripto 24/7",
    page_icon="📱",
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


def record_wallet_movement(kind: str, amount_usd: float, note: str = "", tx_hash: str = "") -> tuple[bool, str]:
    amt = float(amount_usd)
    if amt <= 0:
        return False, "Ingresa un monto mayor a $0.00."
    st_w = load_wallet_state()
    if kind == "recarga":
        st_w["deposited_usd"] = round(float(st_w.get("deposited_usd", 0.0)) + amt, 2)
        label = "Recarga desde Trust Wallet"
    elif kind == "cobro_ganancia":
        st_w["withdrawn_usd"] = round(float(st_w.get("withdrawn_usd", 0.0)) + amt, 2)
        label = "Ganancia enviada a Trust Wallet"
    else:
        return False, "Tipo de movimiento no válido."

    mov = {
        "hora": f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}",
        "tipo": label,
        "monto_usd": round(amt, 2),
        "red": st_w.get("network", ""),
        "trust_wallet": st_w.get("address", "") or "No vinculada",
        "tx_hash": (tx_hash or "").strip(),
        "nota": (note or "").strip(),
    }
    st_w.setdefault("movements", []).append(mov)
    save_wallet_state(st_w)
    append_journal_event(f"{label}: ${amt:,.2f}")
    return True, f"{label}: ${amt:,.2f} registrados."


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
    append_journal_event(f"Contrato abierto: {symbol} · {side} · ${margin_usd:,.2f} @ {entry_price:,.5g}")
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
            append_journal_event(f"Contrato cerrado: {o['par']} ({o['lado']}) · {sign}${o['pnl_usd']:,.2f} [{reason}]")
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
            append_journal_event(f"Auto-cierre 24/7 ({hit_reason}): {o['par']} ({lado}) · ${o['pnl_usd']:+,.2f}")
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
        f"📱 Summary 24/7 · Ganancia Total\n"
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


def inject_summary_mobile_css():
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        .block-container {
            padding-top: 0.55rem !important;
            padding-bottom: 2.6rem !important;
            max-width: 1080px;
        }
        .sum-header {
            background: #ffffff;
            color: #111827;
            border: 1px solid #e5e7eb;
            border-radius: 14px;
            padding: 10px 14px;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }
        .sum-title { font-size: 1rem; font-weight: 800; color: #111827; }
        .sum-sub { font-size: 0.73rem; color: #4b5563; }
        .sum-pill-on {
            font-size: 0.72rem; font-weight: 700;
            background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0;
            padding: 4px 10px; border-radius: 999px; white-space: nowrap;
        }
        .sum-pill-off {
            font-size: 0.72rem; font-weight: 700;
            background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca;
            padding: 4px 10px; border-radius: 999px; white-space: nowrap;
        }
        .summary-grid-2 {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px;
            margin-bottom: 10px;
        }
        .summary-grid-3 {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 8px;
            margin-bottom: 10px;
        }
        .sum-tile {
            background: #ffffff;
            color: #111827;
            border: 1px solid #e5e7eb;
            border-radius: 12px;
            padding: 10px 12px;
        }
        .sum-tile-lbl {
            font-size: 0.7rem;
            font-weight: 600;
            color: #4b5563;
        }
        .sum-tile-val {
            font-size: 1.04rem;
            font-weight: 800;
            color: #111827;
            margin-top: 2px;
        }
        .sum-pos { color: #059669 !important; }
        .sum-neg { color: #dc2626 !important; }
        .gain-modal-box {
            background: #f9fafb;
            color: #111827;
            border: 1px solid #d1d5db;
            border-radius: 16px;
            padding: 16px 18px;
            margin: 10px auto 8px auto;
            max-width: 440px;
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.14);
        }
        .gain-modal-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #111827;
            margin-bottom: 8px;
        }
        .gain-modal-sub {
            font-size: 0.78rem;
            color: #4b5563;
        }
        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.65rem !important;
                padding-right: 0.65rem !important;
            }
            .stButton > button {
                width: 100% !important;
                min-height: 44px;
                border-radius: 10px;
                font-weight: 700;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_summary_mobile_css()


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
        reasons.append("✅ EMA 9 > EMA 21")
    else:
        score -= 1
        reasons.append("🔻 EMA 9 < EMA 21")
    if prev.ema_fast <= prev.ema_slow and last.ema_fast > last.ema_slow:
        score += 1
        reasons.append("✅ Cruce alcista de EMAs")
    elif prev.ema_fast >= prev.ema_slow and last.ema_fast < last.ema_slow:
        score -= 1
        reasons.append("🔻 Cruce bajista de EMAs")
    if last.rsi < 30:
        score += 1
        reasons.append(f"✅ RSI {last.rsi:.0f} (sobreventa)")
    elif last.rsi > 70:
        score -= 1
        reasons.append(f"🔻 RSI {last.rsi:.0f} (sobrecompra)")
    else:
        reasons.append(f"➖ RSI {last.rsi:.0f}")
    if last.macd_hist > 0 and last.macd_hist > prev.macd_hist:
        score += 1
        reasons.append("✅ MACD alcista")
    elif last.macd_hist < 0 and last.macd_hist < prev.macd_hist:
        score -= 1
        reasons.append("🔻 MACD bajista")
    if last.close < last.bb_lo:
        score += 1
        reasons.append("✅ Bajo Bollinger inferior")
    elif last.close > last.bb_up:
        score -= 1
        reasons.append("🔻 Sobre Bollinger superior")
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
        return side, "Sin análisis de IA."
    p = ai["p_up"]
    if not ai["reliable"]:
        return side, f"IA neutral en este tramo ({ai['acc']:.0%})."
    if side == "COMPRAR":
        return ("COMPRAR", "✅ Compra confirmada por IA.") if p >= 0.55 else ("ESPERAR", "⚠️ IA en contra de compra.") if p <= 0.45 else ("COMPRAR", "Compra moderada.")
    if side == "VENDER":
        return ("VENDER", "✅ Venta confirmada por IA.") if p <= 0.45 else ("ESPERAR", "⚠️ IA en contra de venta.") if p >= 0.55 else ("VENDER", "Venta moderada.")
    return "ESPERAR", "Sin ventaja clara."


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


def run_backtest(df, scores, min_score, fee_pct, max_bars):
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    times = df["time"].to_numpy()
    n, i, trades = len(df), 60, []
    while i < n - 2:
        s = scores[i]
        if np.isnan(s) or abs(s) < min_score:
            i += 1
            continue
        side = "COMPRAR" if s > 0 else "VENDER"
        sl_df = df.iloc[max(0, i - 299):i + 1]
        lv = get_levels(sl_df, side, analyze_chart(sl_df))
        if lv is None:
            i += 1
            continue
        entry = o[i + 1]
        shift = entry - lv["entrada"]
        stop, tp = lv["stop_loss"] + shift, lv["take_profit"] + shift
        risk = abs(entry - stop)
        if risk <= 0:
            i += 1
            continue
        end = min(n, i + 1 + max_bars)
        exit_p, reason = None, "Tiempo"
        j = i + 1
        for j in range(i + 1, end):
            if side == "COMPRAR":
                if l[j] <= stop:
                    exit_p, reason = stop, "Stop loss"
                    break
                if h[j] >= tp:
                    exit_p, reason = tp, "Take profit"
                    break
            else:
                if h[j] >= stop:
                    exit_p, reason = stop, "Stop loss"
                    break
                if l[j] <= tp:
                    exit_p, reason = tp, "Take profit"
                    break
        if exit_p is None:
            j = end - 1
            exit_p = c[j]
        gross = (exit_p - entry) / risk if side == "COMPRAR" else (entry - exit_p) / risk
        r_net = gross - (fee_pct / 100 * 2 * entry) / risk
        trades.append({
            "Entrada": pd.Timestamp(times[i + 1]),
            "Salida": pd.Timestamp(times[j]),
            "Lado": side,
            "Precio entrada": float(entry),
            "Precio salida": float(exit_p),
            "Motivo": reason,
            "R": round(float(r_net), 2),
        })
        i = j + 1
    return trades


def bt_metrics(trades, risk_pct):
    if not trades:
        return None
    R = np.array([t["R"] for t in trades], dtype=float)
    wins, losses = R[R > 0], R[R <= 0]
    equity = np.insert(np.cumprod(1 + risk_pct / 100 * R), 0, 1.0)
    dd = ((equity - np.maximum.accumulate(equity)) / np.maximum.accumulate(equity)).min()
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    return {
        "n": len(R), "win": len(wins) / len(R), "expectancy": float(R.mean()),
        "pf": float(pf), "ret": float(equity[-1] - 1), "dd": float(dd), "equity": equity
    }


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


def render_summary_top_bar(exchange_name, tf_val, engine_running, tick_num):
    pill_cls = "sum-pill-on" if engine_running else "sum-pill-off"
    pill_txt = f"● 24/7 ACTIVO · {tick_num}s" if engine_running else "■ PAUSADO"
    st.markdown(
        f"""
        <div class="sum-header">
          <div>
            <div class="sum-title">Summary · {exchange_name.upper()} ({tf_val})</div>
            <div class="sum-sub">Flujo continuo cada segundo · {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}</div>
          </div>
          <span class="{pill_cls}">{pill_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_summary_cards(grand):
    ord_p = grand["ord_pnl"]
    sig_p = grand["sig_pnl"]
    total_gain = float(grand["total_gain_usd"])
    sign = "+" if total_gain > 0 else ""
    g_cls = "sum-pos" if total_gain > 0 else "sum-neg" if total_gain < 0 else ""

    st.markdown(
        f"""
        <div class="summary-grid-2">
          <div class="sum-tile">
            <div class="sum-tile-lbl">Total stake</div>
            <div class="sum-tile-val">${ord_p['total_stake_usd']:,.2f} USD</div>
          </div>
          <div class="sum-tile">
            <div class="sum-tile-lbl">Total payout</div>
            <div class="sum-tile-val">${ord_p['total_payout_usd']:,.2f} USD</div>
          </div>
        </div>
        <div class="summary-grid-3">
          <div class="sum-tile">
            <div class="sum-tile-lbl">Contracts lost</div>
            <div class="sum-tile-val">{ord_p['contracts_lost'] + sig_p['losses']}</div>
          </div>
          <div class="sum-tile">
            <div class="sum-tile-lbl">Contracts won</div>
            <div class="sum-tile-val sum-pos">{ord_p['contracts_won'] + sig_p['wins']}</div>
          </div>
          <div class="sum-tile">
            <div class="sum-tile-lbl">No. of runs</div>
            <div class="sum-tile-val">{ord_p['num_runs'] + sig_p['resolved'] + sig_p['open']}</div>
          </div>
        </div>
        <div class="summary-grid-2">
          <div class="sum-tile">
            <div class="sum-tile-lbl">Total profit / loss</div>
            <div class="sum-tile-val {g_cls}">{sign}${total_gain:,.2f} USD</div>
          </div>
          <div class="sum-tile">
            <div class="sum-tile-lbl">Abiertas / Flotante</div>
            <div class="sum-tile-val">{len(ord_p['open_orders'])} · ${ord_p['floating_usd']:+,.2f}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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


def render_trade_ticket(sym: str, price: float, exchange_name: str, tf_val: str, prefix: str = "main"):
    c1, c2 = st.columns(2)
    margen = c1.number_input("Stake ($ USD)", min_value=5.0, max_value=1_000_000.0, value=100.0, step=10.0, key=f"{prefix}_m_{sym}")
    apal = c2.selectbox("Multiplicador", [1.0, 2.0, 3.0, 5.0, 10.0], index=0, key=f"{prefix}_lev_{sym}")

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
    st.caption(f"Precio actual: **{price:,.5g}** · Exposición: **${margen * apal:,.2f}**")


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


def make_chart(df, title, chart, events=None):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.04)
    fig.add_trace(
        go.Candlestick(x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="Precio"),
        1, 1
    )
    for col, color in [("ema_fast", "#f5a623"), ("ema_slow", "#4a90e2")]:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df["time"], y=df[col], name=col, line=dict(width=1.2, color=color)), 1, 1)
    for lvl, t in chart["support"]:
        fig.add_hline(y=lvl, line_dash="dash", line_color="#26a69a", annotation_text=f"S ({t})", row=1, col=1)
    for lvl, t in chart["resistance"]:
        fig.add_hline(y=lvl, line_dash="dash", line_color="#ef5350", annotation_text=f"R ({t})", row=1, col=1)
    ev = [e for e in (events or []) if e["time"] >= df["time"].iloc[0]]
    for side, shape, col in (("COMPRAR", "triangle-up", "#26a69a"), ("VENDER", "triangle-down", "#ef5350")):
        pts = [e for e in ev if e["side"] == side]
        if pts:
            fig.add_trace(
                go.Scatter(
                    x=[e["time"] for e in pts], y=[e["y"] for e in pts], mode="markers",
                    name=f"Señal {side.lower()}", marker=dict(symbol=shape, size=11, color=col)
                ),
                1, 1
            )
    if "rsi" in df.columns:
        fig.add_trace(go.Scatter(x=df["time"], y=df["rsi"], name="RSI", line=dict(color="#9b59b6")), 2, 1)
    fig.add_hline(y=70, line_dash="dot", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", row=2, col=1)
    fig.update_layout(
        template="plotly_dark", title=title, height=390, xaxis_rangeslider_visible=False,
        margin=dict(l=6, r=6, t=34, b=6), legend=dict(orientation="h"), uirevision="keep",
    )
    return fig


def live_chart(exchange_name, sym, tf, chart, events, key="", fallback_df=None):
    if fallback_df is not None and not fallback_df.empty:
        show_plot(make_chart(fallback_df.tail(120), f"{sym} · {tf}", chart, events), key=f"plt_{sym}_{tf}")


EMOJI = {"COMPRAR": "🟢 COMPRAR", "VENDER": "🔴 VENDER", "ESPERAR": "🟡 ESPERAR"}

if "gain_box_closed" not in st.session_state:
    st.session_state["gain_box_closed"] = False

STORE = get_store()

with st.sidebar:
    st.header("⚙️ Ajustes 24/7 & Móvil")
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

render_summary_top_bar(exchange, tf, STORE.is_engine_enabled(), STORE.tick_count)

if not HAS["ccxt"]:
    st.warning("Falta instalar 'ccxt'. Ejecuta en consola: python -m pip install ccxt")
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
    "Summary",
    "Operar",
    "Transactions",
    "Journal",
])

with tab_sum:
    if not symbols:
        st.info("Escribe al menos un par cripto en la barra lateral.")
    else:
        chosen = st.selectbox("Par activo", symbols, key="active_sym_sum")

        def render_summary_live():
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
                st.caption(f"Reintentando flujo 24/7: {friendly(e)}")
                r = None

            pm_now = STORE.get_latest_price_map()
            if r:
                pm_now[chosen] = r["price"]
            grand_now = compute_grand_total(cap_init, risk_trade, compound_pnl, pm_now)

            render_summary_cards(grand_now)
            render_central_gain_modal(grand_now, sound_alert, wa_cfg)

            if r:
                c1, c2 = st.columns(2)
                c1.metric(f"{chosen}", f"{r['price']:,.5g}")
                c2.metric("Señal", EMOJI[r["verdict"]])

                try:
                    ev = signal_events(
                        r["sig"], ("crypto", exchange, chosen, tf, str(r["sig"]["time"].iloc[-1]), closed_only),
                        min_score
                    )
                except Exception:
                    ev = []
                live_chart(exchange, chosen, tf, r["chart"], ev, key=f"sum_{exchange}_{chosen}_{tf}", fallback_df=r["full"])

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if STORE.is_engine_enabled():
                    if st.button("Stop", type="primary", key="btn_stop_247"):
                        STORE.set_engine_enabled(False)
                        append_journal_event("Motor 24/7 pausado por el usuario.")
                        st.rerun()
                else:
                    if st.button("▶ Start 24/7", type="primary", key="btn_start_247"):
                        STORE.set_engine_enabled(True)
                        append_journal_event("Motor 24/7 reanudado.")
                        st.rerun()
            with btn_col2:
                if st.button("🔄 Actualizar ahora", key="btn_force_refresh"):
                    st.rerun()

        st.fragment(run_every=max(refresh, 2))(render_summary_live)()

with tab_ops:
    if not symbols:
        st.info("Escribe al menos un par cripto en la barra lateral.")
    else:
        op_sym = st.selectbox("Par para operar", symbols, key="op_tab_sym")
        try:
            r_op = analyze(op_sym)
            cur_px = r_op["price"]
        except Exception:
            cur_px = STORE.get_latest_price_map().get(op_sym, 0.0)

        if cur_px and cur_px > 0:
            render_trade_ticket(op_sym, cur_px, exchange, tf, prefix="ops")
        else:
            st.info("Obteniendo precio de mercado...")

        pm_op = STORE.get_latest_price_map()
        if cur_px and cur_px > 0:
            pm_op[op_sym] = cur_px
        ord_op = compute_manual_orders_pnl(load_orders(), pm_op)

        if ord_op["open_orders"]:
            st.markdown("#### Contratos abiertos")
            for idx, op in enumerate(ord_op["open_orders"]):
                u_sign = "+" if op["pnl_flotante"] >= 0 else ""
                a1, a2 = st.columns([3, 1])
                a1.write(
                    f"**{op['par']}** · {op['lado']} @ `{op['entrada']:,.5g}` · "
                    f"P/L: **{u_sign}${op['pnl_flotante']:,.2f}**"
                )
                if a2.button("Cerrar", key=f"op_close_{op['order_id']}_{idx}"):
                    ok, msg, pnl_val = close_manual_order(op["order_id"], pm_op.get(op["par"]) or op["entrada"])
                    if ok:
                        st.session_state["gain_box_closed"] = False
                        st.success(msg)
                        if pnl_val > 0 and sound_alert:
                            play_win_chime()
                        st.rerun()

        st.divider()
        st.subheader("🛡️ Trust Wallet")
        w_ops = load_wallet_state()
        grand_w = compute_grand_total(cap_init, risk_trade, compound_pnl, pm_op)
        withdrawable = max(0.0, round(grand_w["total_gain_usd"] - float(w_ops.get("withdrawn_usd", 0.0)), 2))
        w1, w2 = st.columns(2)
        w1.metric("Ganancia Total", f"${grand_w['total_gain_usd']:+,.2f}")
        w2.metric("Para Trust Wallet", f"${withdrawable:,.2f}")

        dep_amt = st.number_input("Recargar ($)", min_value=5.0, max_value=1_000_000.0, value=250.0, step=10.0, key="m_dep")
        if st.button("➕ Registrar recarga", key="btn_reg_dep"):
            ok, msg = record_wallet_movement("recarga", dep_amt, "Recarga Trust Wallet")
            st.success(msg) if ok else st.warning(msg)
            if ok:
                st.rerun()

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
        st.markdown("#### Señales del bot")
        show_df(pd.DataFrame(log_rows).iloc[::-1])

with tab_jrn:
    st.subheader("Journal · Registro 24/7")
    j_rows = load_journal()
    if j_rows:
        show_df(pd.DataFrame(j_rows).iloc[::-1])
    else:
        st.info("Sin eventos en el Journal todavía.")