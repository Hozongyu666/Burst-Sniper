import io
import json
import os
import time
from datetime import datetime, timezone, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ccxt
import numpy as np
import pandas as pd

# ==========================================
# 1. MEXC 雙向獵殺系統 v4 核心設定（起爆前OI吸籌 + 力竭反空）
# ==========================================
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")
FORCE_TEST = os.environ.get("FORCE_TEST", "false").strip().lower() == "true"
FORCE_DAILY_REPORT = os.environ.get("FORCE_DAILY_REPORT", "false").strip().lower() == "true"

TW_TZ = timezone(timedelta(hours=8))       # 台灣時區 (UTC+8)
STATE_VERSION = 4                          # v4 升級：自動重置舊版 v3 戰績，從 0.00U 重新起算
STATE_FILE = "burst_state.json"

# 訊號與追蹤參數
MIN_SCORE_TO_ALERT = 68                    # 信心指數 >= 68 分才發通知
MIN_SCORE_TO_TRACK = 72                    # 信心指數 >= 72 分納入自動模擬追蹤
COOLDOWN_MINUTES = 45                      # 同幣種同方向冷卻 45 分鐘（防洗版）
ORDER_MAX_TRACK_HOURS = 12                 # 進場後最長追蹤 12 小時

# 選幣池設定：鎖定 MEXC 中小市值高彈性妖幣（排除穩定幣、黃金與前20大市值主流幣）
MIN_24H_TURNOVER_USDT = 150_000            # 最低 24H 成交額：15 萬 U
MAX_24H_TURNOVER_USDT = 120_000_000        # 排除破億美金大盤幣
EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "USDP", "EUR", "USD1", "DAI", "XAUT", "PAXG",
    "BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "TRX", "AVAX", "LINK",
    "DOT", "LTC", "BCH", "TON", "SHIB", "SUI", "APT", "NEAR", "UNI", "ATOM",
}

# 小倉位逐倉風控參考
SAMPLE_MARGIN_USDT = 15.0                  # 單筆逐倉保證金：15U
SAMPLE_LEVERAGE = 10                       # 建議逐倉槓桿：10x


def now_tw() -> datetime:
    return datetime.now(TW_TZ)


def now_tw_str() -> str:
    return now_tw().strftime("%Y/%m/%d %H:%M:%S")


def short_tw_time() -> str:
    return now_tw().strftime("%H:%M")


def today_tw_str() -> str:
    return now_tw().strftime("%Y-%m-%d")


def format_price(p: float) -> str:
    if p == 0:
        return "0"
    abs_p = abs(p)
    if abs_p < 0.00001:
        return f"{p:.8f}"
    elif abs_p < 0.0001:
        return f"{p:.7f}"
    elif abs_p < 0.01:
        return f"{p:.6f}"
    elif abs_p < 1:
        return f"{p:.5f}"
    elif abs_p < 100:
        return f"{p:.4f}"
    else:
        return f"{p:.2f}"


# ==========================================
# 2. 狀態讀寫（維護 OI 滾動曲線、雙向戰績與每日計數表）
# ==========================================
def create_fresh_state() -> dict:
    today = today_tw_str()
    return {
        "version": STATE_VERSION,
        "oi_history": {},           # sym -> [[ts, holdVol], ...] 保留近 75 分鐘持倉量軌跡
        "alert_history": {},        # "LONG_BTC/USDT:USDT" -> last_ts
        "active_orders": {},        # sym -> 追蹤中的模擬持倉（進場即成交）
        "last_daily_report_date": "",
        "stats_long": {"wins": 0, "losses": 0, "net_pnl_u": 0.0},
        "stats_short": {"wins": 0, "losses": 0, "net_pnl_u": 0.0},
        "daily_stats": {
            "date": today,
            "long_sent": 0,
            "short_sent": 0,
            "wins": 0,
            "losses": 0,
            "net_pnl_u": 0.0,
            "coin_board": {},
        },
    }


def load_state() -> dict:
    today = today_tw_str()
    if not os.path.exists(STATE_FILE):
        return create_fresh_state()
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != STATE_VERSION:
            print("🔄 升級至 v4 雙向獵殺版（起爆前OI吸籌 + 力竭反空），已重置模擬帳本！")
            fresh = create_fresh_state()
            fresh["oi_history"] = data.get("oi_history", {})
            return fresh
        if data.get("daily_stats", {}).get("date") != today:
            data["daily_stats"] = create_fresh_state()["daily_stats"]
        data["daily_stats"].setdefault("coin_board", {})
        return data
    except Exception:
        return create_fresh_state()


def save_state(state: dict):
    now = time.time()
    # 只保留過去 75 分鐘內的 OI 持倉量軌跡點
    cleaned_oi = {}
    for sym, pts in state.get("oi_history", {}).items():
        valid = [p for p in pts if now - p[0] <= 4500]
        if valid:
            cleaned_oi[sym] = valid[-25:]
    state["oi_history"] = cleaned_oi

    state["alert_history"] = {
        k: v for k, v in state.get("alert_history", {}).items()
        if now - v <= 86400
    }
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def get_footer_summary(state: dict) -> str:
    sl = state["stats_long"]
    ss = state["stats_short"]
    dst = state["daily_stats"]

    l_tot = sl["wins"] + sl["losses"]
    l_wr = f"{sl['wins']/l_tot*100:.0f}%" if l_tot > 0 else "尚無平倉"
    s_tot = ss["wins"] + ss["losses"]
    s_wr = f"{ss['wins']/s_tot*100:.0f}%" if s_tot > 0 else "尚無平倉"

    return (
        f"今日損益: {dst['net_pnl_u']:+.2f}U ({dst['wins']}勝{dst['losses']}敗) ｜ "
        f"吸籌多單: {l_wr} ({sl['net_pnl_u']:+.2f}U) ｜ 力竭空單: {s_wr} ({ss['net_pnl_u']:+.2f}U)"
    )


def build_today_counter_table(coin_board: dict) -> str:
    if not coin_board:
        return "```\n今日尚無觸發雙向獵殺訊號紀錄\n```"

    sorted_items = sorted(
        coin_board.items(),
        key=lambda x: (x[1].get("count", 0), abs(x[1].get("last_change_pct", 0))),
        reverse=True,
    )[:8]

    lines = [
        "幣種        | 方向 | 次數 | 首發進場  | 目前現價  | 進場後方向獲利",
        "----------------------------------------------------------------",
    ]
    for pair, rec in sorted_items:
        side_str = "多🟢" if rec.get("side") == "LONG" else "空🔴"
        cnt = rec.get("count", 1)
        f_p = format_price(rec.get("first_entry", 0))
        c_p = format_price(rec.get("latest_price", 0))
        dir_pnl = rec.get("dir_pnl_pct", 0.0)
        lines.append(f"{pair:<11} | {side_str} | {cnt:2d}次 | {f_p:<9} | {c_p:<9} | {dir_pnl:+7.2f}%")

    return "```\n" + "\n".join(lines) + "\n```"


# ==========================================
# 3. 技術指標計算引擎（1H / 15m / 3m）
# ==========================================
def resample_1m_to_3m(ohlcv_1m: list) -> pd.DataFrame:
    df_1m = pd.DataFrame(ohlcv_1m, columns=["ts", "open", "high", "low", "close", "volume"])
    df_1m["dt"] = pd.to_datetime(df_1m["ts"], unit="ms")
    df_1m = df_1m.set_index("dt")

    return df_1m.resample("3min", closed="left", label="left").agg({
        "ts": "first",
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna().reset_index(drop=True)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close, high, low, vol = df["close"], df["high"], df["low"], df["volume"]

    df["boll_mid"] = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["boll_upper"] = df["boll_mid"] + 2.0 * std20
    df["boll_lower"] = df["boll_mid"] - 2.0 * std20
    df["boll_width"] = (df["boll_upper"] - df["boll_lower"]) / df["boll_mid"].replace(0, np.nan)
    df["boll_width_q30"] = df["boll_width"].rolling(40).quantile(0.30).shift(1)

    df["ema7"] = close.ewm(span=7, adjust=False).mean()
    df["ema20"] = close.ewm(span=20, adjust=False).mean()

    df["vol_ma20"] = vol.rolling(20).mean().shift(1)
    df["vol_ratio"] = vol / df["vol_ma20"].replace(0, np.nan)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd_dif"] = ema12 - ema26
    df["macd_dea"] = df["macd_dif"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (df["macd_dif"] - df["macd_dea"]) * 2

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))

    return df


# ==========================================
# 4. 引擎一：起爆前 OI 靜默吸籌評估 (LONG)
# ==========================================
def evaluate_pre_surge_long(
    symbol: str,
    mexc_pair: str,
    df_1h: pd.DataFrame,
    df_15m: pd.DataFrame,
    df_3m: pd.DataFrame,
    oi_metrics: dict,
    funding_pct: float | None,
    board_rec: dict | None,
) -> dict | None:
    cur_price = float(df_3m.iloc[-1]["close"])
    bar_1h = df_1h.iloc[-1]
    prev_1h = df_1h.iloc[-2]
    gain_1h_pct = (cur_price - float(prev_1h["open"])) / float(prev_1h["open"]) * 100.0

    # 【硬條件 1】必須處於「起爆前潛伏期」：近 1 小時漲幅限制在 -2.5% ~ +5.8%（還沒拉出大陽線）
    if not (-2.5 <= gain_1h_pct <= 5.8):
        return None

    # 【硬條件 2】合約持倉量 (OI) 必須出現明顯靜默增倉（15m >= +3.5% 或 30m >= +5.5%）
    oi_15m = oi_metrics.get("oi_15m_pct")
    oi_30m = oi_metrics.get("oi_30m_pct")
    best_oi_surge = max([x for x in (oi_15m, oi_30m) if x is not None], default=None)
    if best_oi_surge is None or best_oi_surge < 3.5:
        return None

    live_15m = df_15m.iloc[-1]
    prev_15m = df_15m.iloc[-2]
    # 價格必須穩在 15m 布林中軌之上（代表主力在吸籌撐盤，不是空單砸盤增倉）
    if cur_price < float(live_15m["boll_mid"]) * 0.996:
        return None

    # 維度 1：OI 靜默吸籌強度 (滿分 35)
    if best_oi_surge >= 12.0:
        s_oi = 35
    elif best_oi_surge >= 7.5:
        s_oi = 28
    elif best_oi_surge >= 5.0:
        s_oi = 22
    else:
        s_oi = 16

    # 維度 2：15m 波動率壓縮度（價平量增才是真吸籌）(滿分 25)
    bb_w = float(live_15m["boll_width"])
    bb_q30 = float(prev_15m["boll_width_q30"]) if not np.isnan(prev_15m["boll_width_q30"]) else bb_w
    if bb_w <= bb_q30 * 1.15 or bb_w <= 0.035:
        s_coil = 25
        coil_note = "✅ 15m布林帶極致壓縮（低波動吸籌完成）"
    elif bb_w <= 0.055:
        s_coil = 18
        coil_note = "⚡ 15m窄幅蓄勢整理中"
    else:
        s_coil = 10
        coil_note = "📊 15m溫和墊高"

    # 維度 3：量能異動與資金費率軋空燃料 (滿分 25)
    vol_r_15m = max(float(live_15m["vol_ratio"] or 0), float(prev_15m["vol_ratio"] or 0))
    s_vol = 13 if vol_r_15m >= 2.0 else (9 if vol_r_15m >= 1.3 else 4)

    s_fr = 0
    if funding_pct is not None:
        if funding_pct <= -0.04:
            s_fr = 12
        elif funding_pct <= -0.01:
            s_fr = 8
        elif funding_pct <= 0.015:
            s_fr = 4
    else:
        s_fr = 4
    s_fuel = min(25, s_vol + s_fr)

    # 維度 4：短線點火前兆 (3m MACD 轉強 / 站上 EMA7) (滿分 15)
    live_3m = df_3m.iloc[-1]
    prev_3m = df_3m.iloc[-2]
    s_trig = 8 if cur_price > float(live_3m["ema7"]) else 3
    if live_3m["macd_hist"] > prev_3m["macd_hist"] and live_3m["macd_hist"] > 0:
        s_trig += 7
    s_trig = min(15, s_trig)

    score = int(np.clip(s_oi + s_coil + s_fuel + s_trig, 0, 100))
    if score < MIN_SCORE_TO_ALERT:
        return None

    # 進場與風控：起爆前直接貼近現價進場（不再等深回踩），止損放在 15m 吸籌箱體低點下方
    entry_price = cur_price
    box_low = float(df_15m["low"].iloc[-10:].min())
    sl_price = box_low * 0.995
    sl_pct = (entry_price - sl_price) / entry_price
    if sl_pct < 0.018:
        sl_price = entry_price * (1 - 0.018)
        sl_pct = 0.018
    elif sl_pct > 0.045:
        sl_price = entry_price * (1 - 0.045)
        sl_pct = 0.045

    risk = entry_price - sl_price
    tp1 = entry_price + 2.5 * risk
    tp2 = entry_price + 5.0 * risk
    tp3 = entry_price + 8.0 * risk

    notional = SAMPLE_MARGIN_USDT * SAMPLE_LEVERAGE
    fee_u = notional * 0.001
    loss_u = min(SAMPLE_MARGIN_USDT, notional * sl_pct + fee_u)
    win_tp1_u = notional * (sl_pct * 2.5) - fee_u
    win_tp2_u = notional * (sl_pct * 5.0) - fee_u
    win_tp3_u = notional * (sl_pct * 8.0) - fee_u

    oi_str = f"15m: {oi_15m:+.1f}%" if oi_15m is not None else ""
    if oi_30m is not None:
        oi_str += f" / 30m: {oi_30m:+.1f}%"

    next_count = (board_rec["count"] + 1) if (board_rec and board_rec.get("side") == "LONG") else 1

    return {
        "mode": "PRE_SURGE",
        "side": "LONG",
        "symbol": symbol,
        "mexc_pair": mexc_pair,
        "score": score,
        "next_count": next_count,
        "title": f"🟢 【起爆前OI靜默吸籌】做多 LONG | {mexc_pair.replace('_', '')} | 信心 {score}/100",
        "badge": "🐋 主力低位悄悄建倉中（尚未拉出大陽線・搶先埋伏）",
        "breakdown": f"OI增倉 `{s_oi}/35` ｜ 波動壓縮 `{s_coil}/25` ｜ 量能/費率 `{s_fuel}/25` ｜ 點火前兆 `{s_trig}/15`",
        "core_summary": (
            f"• **持倉量 (OI) 異常暴增**：**`{oi_str}`**（價平先增倉）\n"
            f"• **近 1 小時價格變動**：`{gain_1h_pct:+.2f}%`（尚未爆噴，處於黃金潛伏期）\n"
            f"• **箱體壓縮狀態**：{coil_note}\n"
            f"• **資金費率**：`{funding_pct:+.4f}%`" if funding_pct is not None else f"• **持倉量異常暴增**：**`{oi_str}`**"
        ),
        "entry": entry_price,
        "sl": sl_price,
        "sl_pct": sl_pct * 100.0,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "loss_u": loss_u,
        "win_tp1_u": win_tp1_u,
        "win_tp2_u": win_tp2_u,
        "win_tp3_u": win_tp3_u,
        "embed_color": 0x00E676,
    }


# ==========================================
# 5. 引擎二：妖幣力竭反空評估 (SHORT)
# ==========================================
def evaluate_exhaustion_short(
    symbol: str,
    mexc_pair: str,
    pct_24h: float,
    df_1h: pd.DataFrame,
    df_15m: pd.DataFrame,
    df_3m: pd.DataFrame,
    oi_metrics: dict,
    funding_pct: float | None,
    board_rec: dict | None,
) -> dict | None:
    cur_price = float(df_3m.iloc[-1]["close"])
    bar_1h = df_1h.iloc[-1]
    prev_1h = df_1h.iloc[-2]
    gain_1h_pct = (cur_price - float(prev_1h["open"])) / float(prev_1h["open"]) * 100.0

    # 【硬條件 1】必須是已經歷大幅拉升的妖幣（24H 漲幅 >= 18% 或近 1H 漲幅 >= 10%）
    if pct_24h < 18.0 and gain_1h_pct < 10.0:
        return None

    # 計算 1H 與 15m 的上影線拒漲比例
    def calc_upper_wick_ratio(bar) -> float:
        rng = float(bar["high"]) - float(bar["low"])
        if rng <= 0:
            return 0.0
        u_wick = float(bar["high"]) - max(float(bar["open"]), float(bar["close"]))
        return u_wick / rng

    wick_1h = max(calc_upper_wick_ratio(bar_1h), calc_upper_wick_ratio(prev_1h))
    live_15m = df_15m.iloc[-1]
    prev_15m = df_15m.iloc[-2]
    wick_15m = max(calc_upper_wick_ratio(live_15m), calc_upper_wick_ratio(prev_15m))

    recent_peak_high = float(df_15m["high"].iloc[-6:].max())
    drop_from_high_pct = (recent_peak_high - cur_price) / recent_peak_high * 100.0

    # 【硬條件 2】必須已出現明確「見頂回落」跡象（距離近期針尖已回落至少 1.2%，且不能還在創新高）
    if drop_from_high_pct < 1.2 or cur_price >= recent_peak_high * 0.992:
        return None

    oi_drop_peak = oi_metrics.get("oi_drop_from_peak_pct")  # 負值代表持倉量從高點下滑
    oi_15m = oi_metrics.get("oi_15m_pct")

    # 維度 1：長上影線見頂拒漲訊號 (滿分 30)
    max_wick = max(wick_1h, wick_15m)
    if max_wick >= 0.50:
        s_wick = 30
        wick_note = f"🔥 留出極長避雷針上影線 ({max_wick*100:.0f}%)，主力拉高出貨明確"
    elif max_wick >= 0.35:
        s_wick = 22
        wick_note = f"⚠️ 上影線偏長 ({max_wick*100:.0f}%)，上方拋壓沉重"
    else:
        s_wick = 10
        wick_note = f"📉 自高點回落 -{drop_from_high_pct:.1f}%，動能轉弱"

    # 維度 2：OI 持倉量拐頭下降（主力平多離場背離）(滿分 30)
    s_oi_unwind = 0
    oi_note = "持倉量高位鈍化"
    if oi_drop_peak is not None and oi_drop_peak <= -3.0:
        s_oi_unwind = 30
        oi_note = f"🚨 持倉量自高點大減 {oi_drop_peak:.1f}%（主力多單集中獲利了結！）"
    elif oi_drop_peak is not None and oi_drop_peak <= -1.5:
        s_oi_unwind = 22
        oi_note = f"📉 持倉量自高點下滑 {oi_drop_peak:.1f}%（多頭資金開始撤退）"
    elif oi_15m is not None and oi_15m <= -1.0:
        s_oi_unwind = 18
        oi_note = f"📉 近15m持倉減少 {oi_15m:.1f}%"
    else:
        s_oi_unwind = 8

    # 維度 3：15m / 3m 結構破位（跌破布林中軌與 MACD 翻綠）(滿分 25)
    s_break = 0
    if cur_price < float(live_15m["boll_mid"]):
        s_break += 15
        struct_note = "✅ 已跌破 15m 布林中軌（多頭防線失守）"
    elif cur_price < float(live_15m["ema7"]):
        s_break += 9
        struct_note = "⚡ 跌破 15m EMA7 短期均線"
    else:
        struct_note = "⏳ 剛從上軌回落測試中軌"

    live_3m = df_3m.iloc[-1]
    prev_3m = df_3m.iloc[-2]
    if cur_price < float(live_3m["boll_mid"]) and live_3m["macd_hist"] < prev_3m["macd_hist"]:
        s_break += 10
    s_break = min(25, s_break)

    # 維度 4：資金費率過熱與超買回落 (滿分 15)
    s_overheat = 0
    if funding_pct is not None and funding_pct >= 0.025:
        s_overheat += 8  # 多軍費率過高，容易引發多殺多踩踏
    if float(live_15m["rsi"] or 50) >= 65 and cur_price < float(prev_15m["close"]):
        s_overheat += 7
    s_overheat = min(15, s_overheat)

    score = int(np.clip(s_wick + s_oi_unwind + s_break + s_overheat, 0, 100))
    if score < MIN_SCORE_TO_ALERT:
        return None

    # 進場與風控：破位確認後直接進空，止損設在插針最高點上方一點
    entry_price = cur_price
    sl_price = recent_peak_high * 1.004
    sl_pct = (sl_price - entry_price) / entry_price
    if sl_pct < 0.020:
        sl_price = entry_price * (1 + 0.020)
        sl_pct = 0.020
    elif sl_pct > 0.055:
        # 若離針尖太遠超過 5.5%，代表已經跌太深、盈虧比變差，直接放棄不追空
        return None

    risk = sl_price - entry_price
    tp1 = entry_price - 2.0 * risk
    tp2 = entry_price - 3.5 * risk
    tp3 = entry_price - 5.5 * risk

    notional = SAMPLE_MARGIN_USDT * SAMPLE_LEVERAGE
    fee_u = notional * 0.001
    loss_u = min(SAMPLE_MARGIN_USDT, notional * sl_pct + fee_u)
    win_tp1_u = notional * (sl_pct * 2.0) - fee_u
    win_tp2_u = notional * (sl_pct * 3.5) - fee_u
    win_tp3_u = notional * (sl_pct * 5.5) - fee_u

    next_count = (board_rec["count"] + 1) if (board_rec and board_rec.get("side") == "SHORT") else 1

    return {
        "mode": "EXHAUSTION",
        "side": "SHORT",
        "symbol": symbol,
        "mexc_pair": mexc_pair,
        "score": score,
        "next_count": next_count,
        "title": f"🔴 【妖幣力竭反空】做空 SHORT | {mexc_pair.replace('_', '')} | 信心 {score}/100",
        "badge": "📉 妖幣拉高出貨・主力平多撤退（順應暴漲後回調規律）",
        "breakdown": f"避雷針拒漲 `{s_wick}/30` ｜ OI平多撤退 `{s_oi_unwind}/30` ｜ 結構破位 `{s_break}/25` ｜ 過熱踩踏 `{s_overheat}/15`",
        "core_summary": (
            f"• **見頂拒漲形態**：{wick_note}\n"
            f"• **主力持倉動向**：{oi_note}\n"
            f"• **15m 支撐破位**：{struct_note}（距針尖 `{format_price(recent_peak_high)}` 已跌 `-{drop_from_high_pct:.1f}%`）\n"
            f"• **24H 累計漲幅**：`{pct_24h:+.1f}%`"
        ),
        "entry": entry_price,
        "sl": sl_price,
        "sl_pct": sl_pct * 100.0,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "loss_u": loss_u,
        "win_tp1_u": win_tp1_u,
        "win_tp2_u": win_tp2_u,
        "win_tp3_u": win_tp3_u,
        "embed_color": 0xFF3B30,
    }


# ==========================================
# 6. 生成雙時區戰情圖（左 1H 大格局 ＋ 右 15m 進場/止損/TP1線）
# ==========================================
def generate_dual_chart(df_1h: pd.DataFrame, df_15m: pd.DataFrame, sig: dict) -> io.BytesIO:
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), facecolor="#1e1f22")

    def plot_candles(ax, df_sub: pd.DataFrame, title: str, draw_levels: bool = False):
        sub = df_sub.iloc[-42:].copy().reset_index(drop=True)
        ax.set_facecolor("#1e1f22")
        ax.grid(True, color="#2b2d31", linestyle="--", alpha=0.7)

        x = np.arange(len(sub))
        up = sub["close"] >= sub["open"]
        down = ~up

        ax.vlines(x[up], sub["low"][up], sub["high"][up], color="#26a69a", linewidth=1.0)
        ax.vlines(x[down], sub["low"][down], sub["high"][down], color="#ef5350", linewidth=1.0)

        heights = np.maximum(np.abs(sub["close"] - sub["open"]), (sub["high"] - sub["low"]) * 0.02)
        bottoms = np.minimum(sub["open"], sub["close"])
        ax.bar(x[up], heights[up], bottom=bottoms[up], width=0.6, color="#26a69a", edgecolor="#26a69a")
        ax.bar(x[down], heights[down], bottom=bottoms[down], width=0.6, color="#ef5350", edgecolor="#ef5350")

        ax.plot(x, sub["boll_upper"], color="#f1c40f", linewidth=1.0, label="BOLL Upper")
        ax.plot(x, sub["boll_mid"], color="#e056fd", linewidth=1.2, label="BOLL Mid")
        ax.plot(x, sub["boll_lower"], color="#00d2d3", linewidth=1.0, label="BOLL Lower")

        if draw_levels:
            entry_p = sig["entry"]
            sl_p = sig["sl"]
            tp1_p = sig["tp1"]
            ax.axhline(entry_p, color="#3498db", linestyle="-", linewidth=1.5, label=f"進場 {format_price(entry_p)}")
            ax.axhline(sl_p, color="#ff3b30", linestyle="--", linewidth=1.5, label=f"SL {format_price(sl_p)}")
            ax.axhline(tp1_p, color="#00e676", linestyle="--", linewidth=1.5, label=f"TP1 {format_price(tp1_p)}")

            for y_v, txt, bg, fg in [
                (entry_p, f" ENTRY {format_price(entry_p)} ", "#3498db", "white"),
                (sl_p, f" SL {format_price(sl_p)} ", "#ff3b30", "white"),
                (tp1_p, f" TP1 {format_price(tp1_p)} ", "#00e676", "black"),
            ]:
                ax.text(
                    len(sub) - 0.5, y_v, txt, color=fg, fontsize=8, fontweight="bold", va="center", ha="right",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor=bg, edgecolor="none"),
                )

            y_min = min(sub["Low"].min() if "Low" in sub else sub["low"].min(), sl_p, tp1_p)
            y_max = max(sub["High"].max() if "High" in sub else sub["high"].max(), sl_p, tp1_p)
            pad = (y_max - y_min) * 0.08
            ax.set_ylim(y_min - pad, y_max + pad)

        tick_idx = np.linspace(0, len(sub) - 1, 5, dtype=int)
        tick_labels = [
            (pd.to_datetime(sub["ts"].iloc[i], unit="ms") + pd.Timedelta(hours=8)).strftime("%H:%M")
            for i in tick_idx
        ]
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(tick_labels, color="#b5bac1", fontsize=8)
        ax.tick_params(axis="y", colors="#b5bac1", labelsize=8)
        ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=8)
        ax.legend(loc="upper left", facecolor="#2b2d31", edgecolor="#3f4147", fontsize=7.5)

    plot_candles(ax1, df_1h, "1H 格局（觀察壓縮吸籌 / 高檔長上影線）", draw_levels=False)
    plot_candles(ax2, df_15m, f"15m 獵殺點位（藍線進場 / 紅線SL -{sig['sl_pct']:.2f}% / 綠線TP1）", draw_levels=True)

    clean_pair = sig["mexc_pair"].replace("_", "")
    mode_txt = "PRE-SURGE LONG" if sig["side"] == "LONG" else "EXHAUSTION SHORT"
    plt.suptitle(
        f"MEXC {clean_pair} [{mode_txt}] | 信心指數: {sig['score']}/100 | TW {now_tw_str()}",
        color="#f1c40f",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()

    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="#1e1f22")
        buf.seek(0)
    finally:
        plt.close(fig)
    return buf


# ==========================================
# 7. Discord 雙向推播與戰績戰報
# ==========================================
def send_hunt_alert(sig: dict, df_1h: pd.DataFrame, df_15m: pd.DataFrame, state: dict):
    if not DISCORD_WEBHOOK_URL:
        return

    clean_pair = sig["mexc_pair"].replace("_", "")
    mexc_url = f"https://futures.mexc.com/exchange/{sig['mexc_pair']}"
    counter_table = build_today_counter_table(state["daily_stats"].get("coin_board", {}))
    r1_label = "2.5R" if sig["side"] == "LONG" else "2.0R"
    r2_label = "5.0R" if sig["side"] == "LONG" else "3.5R"
    r3_label = "8.0R" if sig["side"] == "LONG" else "5.5R"

    embed = {
        "title": sig["title"],
        "description": (
            f"### {sig['badge']}\n"
            f"🕒 **觸發時間（台灣）**：`{now_tw_str()}` ｜ 📅 **今日同向第 `{sig['next_count']}` 次觸發**\n"
            f"📊 **信心拆解**：{sig['breakdown']}\n\n"
            f"{sig['core_summary']}\n\n"
            f"🚀 **[點此直接開啟 MEXC {clean_pair} 合約下單]({mexc_url})**"
        ),
        "color": sig["embed_color"],
        "fields": [
            {
                "name": "🎯 立即進場價 (現價切入)",
                "value": f"**`{format_price(sig['entry'])}`**\n槓桿: **`{SAMPLE_LEVERAGE}x` (逐倉 `{SAMPLE_MARGIN_USDT:.0f}U`)**",
                "inline": True,
            },
            {
                "name": f"🛑 結構止損 SL (-{sig['sl_pct']:.2f}%)",
                "value": f"**`{format_price(sig['sl'])}`**\n打損最多虧: **`-{sig['loss_u']:.2f} U`**",
                "inline": True,
            },
            {
                "name": f"💰 TP1 ({r1_label} 平半倉推保本)",
                "value": f"**`{format_price(sig['tp1'])}`**\n全倉參考: **`+{sig['win_tp1_u']:.1f} U`**",
                "inline": True,
            },
            {
                "name": "🚀 波段止盈目標（TP1 達標後剩餘 50% 尾倉自動保本追蹤）",
                "value": (
                    f"• **TP1 ({r1_label})**：`{format_price(sig['tp1'])}` (**`+{sig['win_tp1_u']:.1f} U`**)\n"
                    f"• **TP2 ({r2_label})**：`{format_price(sig['tp2'])}` (**`+{sig['win_tp2_u']:.1f} U`**)\n"
                    f"• **TP3 ({r3_label})**：`{format_price(sig['tp3'])}` (**`+{sig['win_tp3_u']:.1f} U`**)"
                ),
                "inline": False,
            },
            {
                "name": "📋 今日雙向獵殺計數表（含進場後方向盈虧追蹤）",
                "value": counter_table,
                "inline": False,
            },
        ],
        "image": {"url": "attachment://hunt_chart.png"},
        "footer": {"text": get_footer_summary(state)},
    }

    payload = {"username": "MEXC 雙向妖幣獵殺雷達 v4", "embeds": [embed]}
    try:
        chart_buf = generate_dual_chart(df_1h, df_15m, sig)
        files = {"file": ("hunt_chart.png", chart_buf, "image/png")}
        resp = requests.post(DISCORD_WEBHOOK_URL, data={"payload_json": json.dumps(payload)}, files=files, timeout=15)
        if resp.status_code in (200, 204):
            print(f"🚨 已發送 [{sig['mode']}] 訊號: {clean_pair} ({sig['score']}分)")
    except Exception as e:
        print(f"❌ 發送異常: {e}")


def send_outcome_alert(order: dict, event_type: str, pnl_u: float, state: dict):
    if not DISCORD_WEBHOOK_URL:
        return

    clean_pair = order["mexc_pair"].replace("_", "")
    side_tag = "🟢吸籌多單" if order["side"] == "LONG" else "🔴力竭空單"
    elapsed_min = int((time.time() - order["created_at"]) / 60)

    title_map = {
        "TP1": f"🎯 TP1 達標・鎖利推保本 | {clean_pair} [{side_tag}]",
        "TP2": f"🚀 TP2 大波段全數達標！| {clean_pair} [{side_tag}]",
        "BREAKEVEN": f"🛡️ TP1鎖利後保本離場 | {clean_pair} [{side_tag}]",
        "SL": f"🛑 觸及結構止損出場 (SL) | {clean_pair} [{side_tag}]",
    }
    color_map = {"TP1": 0x1ABC9C, "TP2": 0x2ECC71, "BREAKEVEN": 0x3498DB, "SL": 0xE74C3C}

    embed = {
        "title": title_map.get(event_type, event_type),
        "description": (
            f"🕒 **到價時間**：`{now_tw_str()}`（發單後 {elapsed_min} 分鐘）\n"
            f"💵 **本單已實現結算損益**：**`{pnl_u:+.2f} U`**（進場價 `{format_price(order['entry'])}`）"
        ),
        "color": color_map.get(event_type, 0x95A5A6),
        "footer": {"text": get_footer_summary(state)},
    }
    try:
        requests.post(DISCORD_WEBHOOK_URL, json={"username": "雙向獵殺戰績追蹤", "embeds": [embed]}, timeout=10)
    except Exception:
        pass


def send_daily_report(state: dict):
    if not DISCORD_WEBHOOK_URL:
        return

    sl = state["stats_long"]
    ss = state["stats_short"]
    dst = state["daily_stats"]
    active = state["active_orders"]
    counter_table = build_today_counter_table(dst.get("coin_board", {}))

    d_tot = dst["wins"] + dst["losses"]
    d_wr = f"{dst['wins']/d_tot*100:.1f}% ({dst['wins']}勝 {dst['losses']}敗)" if d_tot > 0 else "0.0% (今日無平倉單)"

    l_tot = sl["wins"] + sl["losses"]
    l_wr = f"{sl['wins']/l_tot*100:.0f}% ({sl['wins']}勝{sl['losses']}敗)" if l_tot > 0 else "尚無平倉"

    s_tot = ss["wins"] + ss["losses"]
    s_wr = f"{ss['wins']/s_tot*100:.0f}% ({ss['wins']}勝{ss['losses']}敗)" if s_tot > 0 else "尚無平倉"

    embed = {
        "title": f"📅 MEXC 雙向獵殺每日戰報總結 | {today_tw_str()} (台灣時間)",
        "description": (
            f"🕒 **結算時間**：`{now_tw_str()}`\n"
            f"今日發出：吸籌多單 **`{dst['long_sent']}`** 筆 ｜ 力竭空單 **`{dst['short_sent']}`** 筆 ｜ 線上追蹤中 **`{len(active)}`** 單"
        ),
        "color": 0x2ECC71 if dst["net_pnl_u"] >= 0 else 0xE67E22,
        "fields": [
            {"name": "💰 今日雙向淨盈虧", "value": f"**`{dst['net_pnl_u']:+.2f} U`** (勝率 `{d_wr}`)", "inline": False},
            {"name": "🟢 引擎一：起爆前吸籌多單", "value": f"勝率 `{l_wr}` ｜ 淨利 **`{sl['net_pnl_u']:+.2f} U`**", "inline": True},
            {"name": "🔴 引擎二：妖幣力竭反空", "value": f"勝率 `{s_wr}` ｜ 淨利 **`{ss['net_pnl_u']:+.2f} U`**", "inline": True},
            {"name": "📋 今日雙向獵殺計數表", "value": counter_table, "inline": False},
        ],
        "footer": {"text": "MEXC 雙向妖幣獵殺雷達 v4 • 每日 23:50 自動結算"},
    }
    try:
        requests.post(DISCORD_WEBHOOK_URL, json={"username": "雙向獵殺每日戰報", "embeds": [embed]}, timeout=10)
        print("📅 已發送雙向獵殺每日戰報總結")
    except Exception as e:
        print(f"[每日戰報發送失敗] {e}")


# ==========================================
# 8. 雙向持倉追蹤引擎（市價切入即成交，精準追蹤 LONG & SHORT）
# ==========================================
def record_trade_pnl(state: dict, side: str, pnl_u: float, is_win: bool):
    target = state["stats_long"] if side == "LONG" else state["stats_short"]
    dst = state["daily_stats"]
    if is_win:
        target["wins"] += 1
        dst["wins"] += 1
    else:
        target["losses"] += 1
        dst["losses"] += 1
    target["net_pnl_u"] = round(target["net_pnl_u"] + pnl_u, 2)
    dst["net_pnl_u"] = round(dst["net_pnl_u"] + pnl_u, 2)


def check_active_orders(exchange, state: dict):
    active_orders = state["active_orders"]
    if not active_orders:
        return

    now = time.time()
    for sym in list(active_orders.keys()):
        order = active_orders[sym]
        if (now - order["created_at"]) / 3600.0 > ORDER_MAX_TRACK_HOURS:
            del active_orders[sym]
            continue

        try:
            since_ms = int(order.get("last_checked_ms", order["created_at"] * 1000))
            candles_1m = exchange.fetch_ohlcv(sym, "1m", since=since_ms, limit=300)
            if not candles_1m:
                continue

            done = False
            side = order["side"]
            tp1_half_u = round(order["win_tp1_u"] * 0.50, 2)
            tp2_half_u = round(order["win_tp2_u"] * 0.50, 2)

            for c in candles_1m:
                _, _, c_high, c_low, _, _ = c

                if side == "LONG":
                    if c_low <= order["sl"]:
                        if order.get("tp1_hit"):
                            record_trade_pnl(state, "LONG", tp1_half_u, True)
                            send_outcome_alert(order, "BREAKEVEN", tp1_half_u, state)
                        else:
                            loss_u = order["loss_u"]
                            record_trade_pnl(state, "LONG", -loss_u, False)
                            send_outcome_alert(order, "SL", -loss_u, state)
                        del active_orders[sym]
                        done = True
                        break

                    if not order.get("tp1_hit") and c_high >= order["tp1"]:
                        order["tp1_hit"] = True
                        order["sl"] = order["entry"] * 1.002
                        send_outcome_alert(order, "TP1", tp1_half_u, state)

                    if order.get("tp1_hit") and c_high >= order["tp2"]:
                        total_win = round(tp1_half_u + tp2_half_u, 2)
                        record_trade_pnl(state, "LONG", total_win, True)
                        send_outcome_alert(order, "TP2", total_win, state)
                        del active_orders[sym]
                        done = True
                        break

                else:  # SHORT
                    if c_high >= order["sl"]:
                        if order.get("tp1_hit"):
                            record_trade_pnl(state, "SHORT", tp1_half_u, True)
                            send_outcome_alert(order, "BREAKEVEN", tp1_half_u, state)
                        else:
                            loss_u = order["loss_u"]
                            record_trade_pnl(state, "SHORT", -loss_u, False)
                            send_outcome_alert(order, "SL", -loss_u, state)
                        del active_orders[sym]
                        done = True
                        break

                    if not order.get("tp1_hit") and c_low <= order["tp1"]:
                        order["tp1_hit"] = True
                        order["sl"] = order["entry"] * 0.998
                        send_outcome_alert(order, "TP1", tp1_half_u, state)

                    if order.get("tp1_hit") and c_low <= order["tp2"]:
                        total_win = round(tp1_half_u + tp2_half_u, 2)
                        record_trade_pnl(state, "SHORT", total_win, True)
                        send_outcome_alert(order, "TP2", total_win, state)
                        del active_orders[sym]
                        done = True
                        break

            if not done and sym in active_orders:
                active_orders[sym]["last_checked_ms"] = candles_1m[-1][0]

        except Exception as e:
            print(f"[訂單追蹤異常] {sym}: {e}")


# ==========================================
# 9. 全市場雙向獵殺掃描主流程
# ==========================================
def calculate_oi_metrics(pts: list, now: float, cur_oi: float) -> dict:
    """從近 75 分鐘 OI 軌跡算出 15m 變化、30m 變化、與高點回落幅度"""
    if not pts or cur_oi <= 0:
        return {}

    oi_15m_pct = None
    oi_30m_pct = None

    # 找最接近 15 分鐘前（900秒）與 30 分鐘前（1800秒）的紀錄點
    pts_15m = [p[1] for p in pts if 600 <= (now - p[0]) <= 1200 and p[1] > 0]
    if pts_15m:
        oi_15m_pct = (cur_oi - pts_15m[0]) / pts_15m[0] * 100.0

    pts_30m = [p[1] for p in pts if 1400 <= (now - p[0]) <= 2400 and p[1] > 0]
    if pts_30m:
        oi_30m_pct = (cur_oi - pts_30m[0]) / pts_30m[0] * 100.0

    peak_oi = max([p[1] for p in pts if (now - p[0]) <= 3600] + [cur_oi])
    oi_drop_from_peak_pct = (cur_oi - peak_oi) / peak_oi * 100.0 if peak_oi > 0 else 0.0

    return {
        "oi_15m_pct": oi_15m_pct,
        "oi_30m_pct": oi_30m_pct,
        "oi_drop_from_peak_pct": oi_drop_from_peak_pct,
    }


def run_burst_scan():
    exchange = ccxt.mexc({
        "enableRateLimit": True,
        "options": {"defaultType": "swap"},
    })
    state = load_state()
    oi_history = state["oi_history"]
    alert_hist = state["alert_history"]
    coin_board = state["daily_stats"]["coin_board"]
    now = time.time()

    # 1. 優先檢查既有雙向持倉的 TP/SL 狀態
    check_active_orders(exchange, state)

    # 2. 一次取得全市場 MEXC USDT 永續合約報價與持倉量 (holdVol)
    swap_tickers = exchange.fetch_tickers()
    pre_surge_pool = []
    exhaustion_pool = []

    for sym, t in swap_tickers.items():
        if not sym.endswith("/USDT:USDT"):
            continue
        base = sym.split("/")[0]
        if base in EXCLUDED_BASES:
            continue

        last_p = float(t.get("last") or 0)
        if last_p <= 0:
            continue

        info_raw = t.get("info", {})
        mexc_pair = info_raw.get("symbol", f"{base}_USDT")
        clean_pair = mexc_pair.replace("_", "")

        # 同步更新今日計數表上的現價與方向獲利%
        if clean_pair in coin_board and coin_board[clean_pair].get("first_entry", 0) > 0:
            f_e = float(coin_board[clean_pair]["first_entry"])
            coin_board[clean_pair]["latest_price"] = last_p
            raw_chg = (last_p - f_e) / f_e * 100.0
            dir_pnl = raw_chg if coin_board[clean_pair].get("side") == "LONG" else -raw_chg
            coin_board[clean_pair]["dir_pnl_pct"] = round(dir_pnl, 2)

        turnover_24h = float(info_raw.get("amount24") or t.get("quoteVolume") or 0)
        if turnover_24h == 0:
            turnover_24h = float(t.get("baseVolume") or 0) * last_p

        if not (MIN_24H_TURNOVER_USDT <= turnover_24h <= MAX_24H_TURNOVER_USDT):
            continue

        pct_24h = float(t.get("percentage") or 0)
        cur_oi = float(info_raw.get("holdVol") or 0)
        fr_raw = info_raw.get("fundingRate")
        funding_pct = float(fr_raw) * 100.0 if fr_raw is not None else None

        # 更新 OI 滾動軌跡
        pts = oi_history.get(sym, [])
        if cur_oi > 0:
            if not pts or (now - pts[-1][0]) >= 120:
                pts.append([now, cur_oi])
            oi_history[sym] = pts

        oi_metrics = calculate_oi_metrics(pts, now, cur_oi)
        best_surge = max([x for x in (oi_metrics.get("oi_15m_pct"), oi_metrics.get("oi_30m_pct")) if x is not None], default=0.0)

        # 分流進入兩個候選池：
        # 池 A（起爆前吸籌）：OI 已開始明顯增倉 (>= 3.5%) 且 24H 尚未暴漲過頭 (< 18%)
        if best_surge >= 3.5 and -5.0 <= pct_24h <= 18.0:
            pre_surge_pool.append((sym, mexc_pair, pct_24h, oi_metrics, funding_pct, best_surge))

        # 池 B（力竭反空）：已經大幅暴漲 (24H >= 16%)，準備抓見頂出貨與 OI 撤退
        if pct_24h >= 16.0:
            exhaustion_pool.append((sym, mexc_pair, pct_24h, oi_metrics, funding_pct, pct_24h))

    pre_surge_pool.sort(key=lambda x: x[5], reverse=True)
    exhaustion_pool.sort(key=lambda x: x[5], reverse=True)

    # 合併最值得精細分析的前 25 檔吸籌幣 + 前 20 檔暴漲幣
    scan_targets = {}
    for item in pre_surge_pool[:25]:
        scan_targets[item[0]] = ("PRE_SURGE", item)
    for item in exhaustion_pool[:20]:
        if item[0] in scan_targets:
            scan_targets[item[0]] = ("BOTH", item)
        else:
            scan_targets[item[0]] = ("EXHAUSTION", item)

    all_signals = []

    for sym, (pool_type, item) in scan_targets.items():
        _, mexc_pair, pct_24h, oi_metrics, funding_pct, _ = item
        try:
            ohlcv_1h = exchange.fetch_ohlcv(sym, "1h", limit=50)
            ohlcv_15m = exchange.fetch_ohlcv(sym, "15m", limit=50)
            ohlcv_1m = exchange.fetch_ohlcv(sym, "1m", limit=90)
            if len(ohlcv_1h) < 25 or len(ohlcv_15m) < 25 or len(ohlcv_1m) < 60:
                continue

            df_1h = compute_indicators(pd.DataFrame(ohlcv_1h, columns=["ts", "open", "high", "low", "close", "volume"]))
            df_15m = compute_indicators(pd.DataFrame(ohlcv_15m, columns=["ts", "open", "high", "low", "close", "volume"]))
            df_3m = compute_indicators(resample_1m_to_3m(ohlcv_1m))

            clean_pair = mexc_pair.replace("_", "")
            existing_rec = coin_board.get(clean_pair)

            found_sigs = []
            if pool_type in ("PRE_SURGE", "BOTH"):
                s_long = evaluate_pre_surge_long(sym, mexc_pair, df_1h, df_15m, df_3m, oi_metrics, funding_pct, existing_rec)
                if s_long:
                    found_sigs.append(s_long)

            if pool_type in ("EXHAUSTION", "BOTH"):
                s_short = evaluate_exhaustion_short(sym, mexc_pair, pct_24h, df_1h, df_15m, df_3m, oi_metrics, funding_pct, existing_rec)
                if s_short:
                    found_sigs.append(s_short)

            for sig in found_sigs:
                all_signals.append((sig, df_1h, df_15m))
                hist_key = f"{sig['side']}_{sym}"
                mins_ago = (now - alert_hist.get(hist_key, 0)) / 60.0

                if mins_ago >= COOLDOWN_MINUTES:
                    if not existing_rec or existing_rec.get("side") != sig["side"]:
                        coin_board[clean_pair] = {
                            "side": sig["side"],
                            "count": 1,
                            "first_time": short_tw_time(),
                            "first_entry": sig["entry"],
                            "latest_price": sig["entry"],
                            "dir_pnl_pct": 0.0,
                        }
                    else:
                        coin_board[clean_pair]["count"] += 1
                        coin_board[clean_pair]["latest_price"] = sig["entry"]

                    if sig["side"] == "LONG":
                        state["daily_stats"]["long_sent"] += 1
                    else:
                        state["daily_stats"]["short_sent"] += 1

                    send_hunt_alert(sig, df_1h, df_15m, state)
                    alert_hist[hist_key] = now

                    # 納入模擬持倉追蹤（貼近現價進場即成交）
                    if sig["score"] >= MIN_SCORE_TO_TRACK and sym not in state["active_orders"]:
                        state["active_orders"][sym] = {
                            "side": sig["side"],
                            "symbol": sym,
                            "mexc_pair": mexc_pair,
                            "entry": sig["entry"],
                            "sl": sig["sl"],
                            "tp1": sig["tp1"],
                            "tp2": sig["tp2"],
                            "loss_u": sig["loss_u"],
                            "win_tp1_u": sig["win_tp1_u"],
                            "win_tp2_u": sig["win_tp2_u"],
                            "tp1_hit": False,
                            "created_at": now,
                            "last_checked_ms": int(now * 1000),
                        }

        except Exception as e:
            print(f"[跳過] {sym}: {e}")

    all_signals.sort(key=lambda x: x[0]["score"], reverse=True)
    print(
        f"🎯 [{now_tw_str()}] MEXC 雙向獵殺掃描完成 | "
        f"吸籌候選: {len(pre_surge_pool)} 檔 / 力竭候選: {len(exhaustion_pool)} 檔 / 追蹤中: {len(state['active_orders'])} 單"
    )
    for s, _, _ in all_signals[:5]:
        print(f"   • [{s['mode']:<10}] {s['mexc_pair']:<14} | 信心: {s['score']}分 | 進場: {format_price(s['entry'])}")

    if FORCE_TEST and all_signals:
        top_sig, top_1h, top_15m = all_signals[0]
        send_hunt_alert(top_sig, top_1h, top_15m, state)

    tw_now = now_tw()
    today_s = today_tw_str()
    if (tw_now.hour == 23 and tw_now.minute >= 48 and state.get("last_daily_report_date") != today_s) or FORCE_DAILY_REPORT:
        send_daily_report(state)
        state["last_daily_report_date"] = today_s

    save_state(state)


if __name__ == "__main__":
    run_burst_scan()
