import os
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# =========================
# CONFIGURAÇÕES PRINCIPAIS
# =========================
TWELVE_API_KEY = os.environ["TWELVE_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

PARES = ["EUR/USD", "GBP/USD", "AUD/USD", "USD/JPY", "EUR/JPY"]
TIMEFRAMES = ["5min", "1h"]
CANDLES_HISTORICO = 500
MAX_VELAS_CSV = 3000
PASTA_DADOS = "dados"

MULTIPLICADOR = 100       # Alavancagem / multiplicador da Olymptrade (100x)
SL_MINIMO_PIPS = 10.0
SL_MINIMO_PCT_100X = 9.0  # Piso de -9% em 100x (folga acima do minimo de -8% da Olymptrade)     # Folga acima da distância mínima de Stop Loss da Olymptrade
MULT_ATR_SL = 2.20        # Stop Loss dinâmico = máx(2.20 * ATR, 10 pips)
RAZAO_RR = 2.0            # Risco/Retorno 1:2 (Take Profit = 2x o Stop Loss)

HORIZONTE_DIRECAO = 18    # Avalia movimento maior: 18 candles M5 (1h30)
JANELA_CANDLES = 2
COOLDOWN_MINUTOS = 30     # Evita alertas repetidos no mesmo par/timeframe por 30 min        # Validade da janela de entrada: 2 candles (10 min)
LIMIAR_DIRECAO = 0.68     # Probabilidade mínima de direção (58%)
LIMIAR_TIMING = 0.66      # Timing mais rigido (aprendido pelo ML)
LIMIAR_REGIME = 0.65
LIMIAR_MOMENTO = 0.72      # Probabilidade mínima aprendida pelo ML de mercado ativo (não lateral)      # Probabilidade mínima de timing (56%)
PAUSA_API_SEGUNDOS = 8.5  # Respeita o limite gratuito por minuto da Twelve Data


def buscar_candles(par: str, intervalo: str) -> pd.DataFrame:
    url = "https://" + "api." + "twelvedata.com" + "/time_series"
    params = {
        "symbol": par,
        "interval": intervalo,
        "outputsize": CANDLES_HISTORICO,
        "apikey": TWELVE_API_KEY,
        "format": "JSON",
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    dados = resp.json()

    if "values" not in dados:
        raise RuntimeError(f"Erro da Twelve Data em {par}: {dados.get('message', dados)}")

    df = pd.DataFrame(dados["values"]).iloc[::-1].reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    os.makedirs(PASTA_DADOS, exist_ok=True)
    arq = os.path.join(PASTA_DADOS, f"{par.replace('/', '_')}_{intervalo}.csv")
    if os.path.exists(arq):
        antigo = pd.read_csv(arq)
        antigo["datetime"] = pd.to_datetime(antigo["datetime"], utc=True)
        df = pd.concat([antigo, df], ignore_index=True)
    df = df.drop_duplicates(subset=["datetime"], keep="last").sort_values("datetime").tail(MAX_VELAS_CSV).reset_index(drop=True)
    df.to_csv(arq, index=False)
    return df


def calcular_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    d = df.copy()
    close = d["close"]
    high = d["high"]
    low = d["low"]

    # 4 EMAs: 9, 21, 50 e 200 períodos (usadas apenas como features)
    for p in (9, 21, 50, 200):
        d[f"ema_{p}"] = close.ewm(span=p, adjust=False).mean()
        d[f"dist_ema_{p}"] = (close - d[f"ema_{p}"]) / close

    d["incl_ema_9"] = d["ema_9"].pct_change(3)
    d["incl_ema_21"] = d["ema_21"].pct_change(3)
    d["spread_9_21"] = (d["ema_9"] - d["ema_21"]) / close
    d["spread_50_200"] = (d["ema_50"] - d["ema_200"]) / close

    # Bandas de Bollinger (20, 2 desvios)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_up = bb_mid + 2 * bb_std
    bb_low = bb_mid - 2 * bb_std
    d["bb_pos"] = (close - bb_low) / (bb_up - bb_low).replace(0, np.nan)
    d["bb_largura"] = (bb_up - bb_low) / bb_mid

    # RSI (14 períodos)
    delta = close.diff()
    ganho = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    perda = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = ganho / perda.replace(0, np.nan)
    d["rsi_14"] = 100 - (100 / (1 + rs))

    # ATR e ADX (14 períodos)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["atr_pct"] = d["atr"] / close

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["atr"]
    minus_di = 100 * pd.Series(minus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / d["atr"]
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["adx_14"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    d["di_diff"] = plus_di - minus_di

    # Contexto de tempo (hora cíclica) e micro-recuo recente
    hora = d["datetime"].dt.hour + d["datetime"].dt.minute / 60.0
    d["hora_sin"] = np.sin(2 * np.pi * hora / 24.0)
    d["hora_cos"] = np.cos(2 * np.pi * hora / 24.0)
    d["recuo_3"] = close.pct_change(3)

    # Features de compressão e lateralização (usadas apenas pelo ML, sem bloqueio fixo)
    caminho_12 = close.diff().abs().rolling(12).sum().replace(0, np.nan)
    d["er_12"] = (close - close.shift(12)).abs() / caminho_12
    d["atr_rel"] = d["atr"] / d["atr"].rolling(72).mean().replace(0, np.nan)
    d["bb_squeeze"] = d["bb_largura"] / d["bb_largura"].rolling(72).mean().replace(0, np.nan)
    d["range_12_atr"] = (high.rolling(12).max() - low.rolling(12).min()) / d["atr"].replace(0, np.nan)

    colunas_features = [
        "dist_ema_9", "dist_ema_21", "dist_ema_50", "dist_ema_200",
        "incl_ema_9", "incl_ema_21", "spread_9_21", "spread_50_200",
        "bb_pos", "bb_largura", "rsi_14", "adx_14", "di_diff",
        "atr_pct", "hora_sin", "hora_cos", "recuo_3",
        "er_12", "atr_rel", "bb_squeeze", "range_12_atr",
    ]
    return d, colunas_features


def criar_modelo() -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.15, max_iter=500, class_weight="balanced"),
    )


def avaliar_par(par: str) -> str | None:
    df_m5 = buscar_candles(par, "5min")
    time.sleep(PAUSA_API_SEGUNDOS)
    df_h1 = buscar_candles(par, "1h")
    d, features_m5 = calcular_features(df_m5)
    d_h1, features_h1 = calcular_features(df_h1)
    mapa_h1 = {col: f"h1_{col}" for col in features_h1}
    d_h1_sel = d_h1[["datetime"] + features_h1].rename(columns=mapa_h1).sort_values("datetime")

    # Alvo 1: direção em onda maior (HORIZONTE_DIRECAO = 18 candles = 1h30)

    d = pd.merge_asof(
        d.sort_values("datetime"),
        d_h1_sel,
        on="datetime",
        direction="backward",
    ).reset_index(drop=True)
    features = features_m5 + list(mapa_h1.values())

    retorno_futuro = d["close"].shift(-HORIZONTE_DIRECAO) - d["close"]
    d["alvo_alta"] = (retorno_futuro > 0.35 * d["atr"]).astype(int)
    max_amp = d["high"].iloc[::-1].rolling(HORIZONTE_DIRECAO).max().iloc[::-1].shift(-1)
    min_amp = d["low"].iloc[::-1].rolling(HORIZONTE_DIRECAO).min().iloc[::-1].shift(-1)
    d["alvo_ativo"] = ((max_amp - min_amp) >= 2.20 * d["atr"]).astype(int)
    d["alvo_momento_c"] = ((d["timing_compra"] == 1) & (d["alvo_alta"] == 1) & (d["alvo_ativo"] == 1) & (min_janela >= d["close"] - 0.35 * d["atr"])).astype(int)
    d["alvo_momento_v"] = ((d["timing_venda"] == 1) & (d["alvo_alta"] == 0) & (d["alvo_ativo"] == 1) & (max_janela <= d["close"] + 0.35 * d["atr"])).astype(int)

    # Alvo 2 (timing): recuo controlado nas próximas 2 velas seguido de expansão maior
    min_janela = pd.concat([d["low"].shift(-1), d["low"].shift(-2)], axis=1).min(axis=1)
    max_janela = pd.concat([d["high"].shift(-1), d["high"].shift(-2)], axis=1).max(axis=1)
    max_futuro = d["high"].iloc[::-1].rolling(HORIZONTE_DIRECAO).max().iloc[::-1].shift(-1)
    min_futuro = d["low"].iloc[::-1].rolling(HORIZONTE_DIRECAO).min().iloc[::-1].shift(-1)

    pip_val = 0.01 if "JPY" in par else 0.0001
    # triple_barrier: so marca 1 quando TP (1:2) e atingido ANTES do SL no horizonte
    n = len(d)
    tc = np.zeros(n, dtype=int)
    tv = np.zeros(n, dtype=int)
    closes = d["close"].to_numpy()
    highs = d["high"].to_numpy()
    lows = d["low"].to_numpy()
    atrs = d["atr"].to_numpy()
    for i in range(n - HORIZONTE_DIRECAO):
        a = atrs[i]
        if np.isnan(a) or a <= 0:
            continue
        c = closes[i]
        sl_d = 1.00 * a
        tp_d = sl_d * RAZAO_RR
        for k in range(i + 1, i + 1 + HORIZONTE_DIRECAO):
            if lows[k] <= c - sl_d:
                break
            if highs[k] >= c + tp_d:
                tc[i] = 1
                break
        for k in range(i + 1, i + 1 + HORIZONTE_DIRECAO):
            if highs[k] >= c + sl_d:
                break
            if lows[k] <= c - tp_d:
                tv[i] = 1
                break
    d["timing_compra"] = tc
    d["timing_venda"] = tv

    if "timing_compra" not in d.columns:
        _tc, _tv = np.zeros(len(d), dtype=int), np.zeros(len(d), dtype=int)
        _cl, _hi, _lo, _at = d["close"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["atr"].to_numpy()
        for _i in range(len(d) - HORIZONTE_DIRECAO):
            _a = _at[_i]
            if np.isnan(_a) or _a <= 0: continue
            _c, _sl, _tp = _cl[_i], 1.00 * _a, 1.00 * _a * RAZAO_RR
            for _k in range(_i + 1, _i + 1 + HORIZONTE_DIRECAO):
                if _lo[_k] <= _c - _sl: break
                if _hi[_k] >= _c + _tp: _tc[_i] = 1; break
            for _k in range(_i + 1, _i + 1 + HORIZONTE_DIRECAO):
                if _hi[_k] >= _c + _sl: break
                if _lo[_k] <= _c - _tp: _tv[_i] = 1; break
        d["timing_compra"], d["timing_venda"] = _tc, _tv
        _mj = pd.concat([d["low"].shift(-1), d["low"].shift(-2)], axis=1).min(axis=1)
        _xj = pd.concat([d["high"].shift(-1), d["high"].shift(-2)], axis=1).max(axis=1)
        d["alvo_momento_c"] = ((d["timing_compra"] == 1) & (d["alvo_alta"] == 1) & (d["alvo_ativo"] == 1) & (_mj >= d["close"] - 0.35 * d["atr"])).astype(int)
        d["alvo_momento_v"] = ((d["timing_venda"] == 1) & (d["alvo_alta"] == 0) & (d["alvo_ativo"] == 1) & (_xj <= d["close"] + 0.35 * d["atr"])).astype(int)
    _ret = d["close"].shift(-HORIZONTE_DIRECAO) - d["close"]
    d["alvo_alta"] = (_ret > 0.35 * d["atr"]).astype(int)
    _mx = d["high"].iloc[::-1].rolling(HORIZONTE_DIRECAO).max().iloc[::-1].shift(-1)
    _mn = d["low"].iloc[::-1].rolling(HORIZONTE_DIRECAO).min().iloc[::-1].shift(-1)
    d["alvo_ativo"] = ((_mx - _mn) >= 2.20 * d["atr"]).astype(int)
    _tc, _tv = np.zeros(len(d), dtype=int), np.zeros(len(d), dtype=int)
    _cl, _hi, _lo, _at = d["close"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["atr"].to_numpy()
    for _i in range(len(d) - HORIZONTE_DIRECAO):
        _a = _at[_i]
        if np.isnan(_a) or _a <= 0:
            continue
        _c, _sl, _tp = _cl[_i], 1.00 * _a, 1.00 * _a * RAZAO_RR
        for _k in range(_i + 1, _i + 1 + HORIZONTE_DIRECAO):
            if _lo[_k] <= _c - _sl:
                break
            if _hi[_k] >= _c + _tp:
                _tc[_i] = 1
                break
        for _k in range(_i + 1, _i + 1 + HORIZONTE_DIRECAO):
            if _hi[_k] >= _c + _sl:
                break
            if _lo[_k] <= _c - _tp:
                _tv[_i] = 1
                break
    d["timing_compra"] = _tc
    d["timing_venda"] = _tv
    _mj = pd.concat([d["low"].shift(-1), d["low"].shift(-2)], axis=1).min(axis=1)
    _xj = pd.concat([d["high"].shift(-1), d["high"].shift(-2)], axis=1).max(axis=1)
    d["alvo_momento_c"] = ((d["timing_compra"] == 1) & (d["alvo_alta"] == 1) & (d["alvo_ativo"] == 1) & (_mj >= d["close"] - 0.35 * d["atr"])).astype(int)
    d["alvo_momento_v"] = ((d["timing_venda"] == 1) & (d["alvo_alta"] == 0) & (d["alvo_ativo"] == 1) & (_xj <= d["close"] + 0.35 * d["atr"])).astype(int)
    _ret = d["close"].shift(-HORIZONTE_DIRECAO) - d["close"]
    d["alvo_alta"] = (_ret > 0.35 * d["atr"]).astype(int)
    _mx = d["high"].iloc[::-1].rolling(HORIZONTE_DIRECAO).max().iloc[::-1].shift(-1)
    _mn = d["low"].iloc[::-1].rolling(HORIZONTE_DIRECAO).min().iloc[::-1].shift(-1)
    d["alvo_ativo"] = ((_mx - _mn) >= 2.20 * d["atr"]).astype(int)
    _tc, _tv = np.zeros(len(d), dtype=int), np.zeros(len(d), dtype=int)
    _cl, _hi, _lo, _at = d["close"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["atr"].to_numpy()
    for _i in range(len(d) - HORIZONTE_DIRECAO):
        _a = _at[_i]
        if np.isnan(_a) or _a <= 0:
            continue
        _c, _sl, _tp = _cl[_i], 1.00 * _a, 1.00 * _a * RAZAO_RR
        for _k in range(_i + 1, _i + 1 + HORIZONTE_DIRECAO):
            if _lo[_k] <= _c - _sl:
                break
            if _hi[_k] >= _c + _tp:
                _tc[_i] = 1
                break
        for _k in range(_i + 1, _i + 1 + HORIZONTE_DIRECAO):
            if _hi[_k] >= _c + _sl:
                break
            if _lo[_k] <= _c - _tp:
                _tv[_i] = 1
                break
    d["timing_compra"] = _tc
    d["timing_venda"] = _tv
    _mj = pd.concat([d["low"].shift(-1), d["low"].shift(-2)], axis=1).min(axis=1)
    _xj = pd.concat([d["high"].shift(-1), d["high"].shift(-2)], axis=1).max(axis=1)
    d["alvo_momento_c"] = ((d["timing_compra"] == 1) & (d["alvo_alta"] == 1) & (d["alvo_ativo"] == 1) & (_mj >= d["close"] - 0.35 * d["atr"])).astype(int)
    d["alvo_momento_v"] = ((d["timing_venda"] == 1) & (d["alvo_alta"] == 0) & (d["alvo_ativo"] == 1) & (_xj <= d["close"] + 0.35 * d["atr"])).astype(int)
    treino = d.iloc[:-HORIZONTE_DIRECAO].dropna(subset=features).copy()
    atual = d.iloc[[-1]].dropna(subset=features)
    if len(treino) < 180 or atual.empty:
        return None

    X_treino = treino[features]
    X_atual = atual[features]

    def _prob(col: str) -> float:
        y = treino[col]
        if y.nunique() < 2:
            return float(y.iloc[0])
        m = criar_modelo().fit(X_treino, y)
        return float(m.predict_proba(X_atual)[0][1])

    p_alta = _prob("alvo_alta")
    p_baixa = 1.0 - p_alta
    p_timing_compra = _prob("timing_compra")
    p_timing_venda = _prob("timing_venda")
    p_ativo = _prob("alvo_ativo")
    p_momento_c = _prob("alvo_momento_c")
    p_momento_v = _prob("alvo_momento_v")

    preco = float(atual["close"].iloc[0])
    atr = float(atual["atr"].iloc[0])
    pip = 0.01 if "JPY" in par else 0.0001
    casas = 3 if "JPY" in par else 5

    # Distância de Stop Loss respeitando piso mínimo (Olymptrade) e alvo 1:2
    dist_sl_pct = preco * (SL_MINIMO_PCT_100X / (100.0 * MULTIPLICADOR))
    dist_sl = max(MULT_ATR_SL * atr, SL_MINIMO_PIPS * pip, dist_sl_pct)
    dist_tp = dist_sl * RAZAO_RR

    direcao = None
    prob_dir = 0.0
    prob_tim = 0.0

    if p_ativo < LIMIAR_REGIME:
        print(f"{par} [M5+H1]: ML classificou mercado morto/lateral (P_ativo={p_ativo:.1%})")
        return None

    if p_alta >= LIMIAR_DIRECAO and p_timing_compra >= LIMIAR_TIMING and p_momento_c >= LIMIAR_MOMENTO:
        direcao = "COMPRA"
        prob_dir, prob_tim, prob_mom = p_alta, p_timing_compra, p_momento_c
        zona_min, zona_max = preco - 0.35 * atr, preco + 0.05 * atr
        sl = preco - dist_sl
        tp = preco + dist_tp
    elif p_baixa >= LIMIAR_DIRECAO and p_timing_venda >= LIMIAR_TIMING and p_momento_v >= LIMIAR_MOMENTO:
        direcao = "VENDA"
        prob_dir, prob_tim, prob_mom = p_baixa, p_timing_venda, p_momento_v
        zona_min, zona_max = preco - 0.05 * atr, preco + 0.35 * atr
        sl = preco + dist_sl
        tp = preco - dist_tp

    if not direcao:
        print(f"{par} [M5+H1]: sem janela (Alta={p_alta:.1%}, T_C={p_timing_compra:.1%}, T_V={p_timing_venda:.1%})")
        return None

    brt = timezone(timedelta(hours=-3))
    agora = datetime.now(brt)
    tf_label = 'M5+H1'
    fim_janela = agora + timedelta(minutes=5 * JANELA_CANDLES)

    entrada_ref = zona_min if direcao == "COMPRA" else zona_max
    sl = entrada_ref - dist_sl if direcao == "COMPRA" else entrada_ref + dist_sl
    tp = entrada_ref + dist_tp if direcao == "COMPRA" else entrada_ref - dist_tp
    sl_pips = dist_sl / pip
    tp_pips = dist_tp / pip
    risco_pct_mult = (dist_sl / entrada_ref) * 100.0 * MULTIPLICADOR
    alvo_pct_mult = (dist_tp / entrada_ref) * 100.0 * MULTIPLICADOR
    icone = "🟢" if direcao == "COMPRA" else "🔴"

    return (
        f"{icone} JANELA DE {direcao} | {par} ({tf_label} • {MULTIPLICADOR}x)\n"
        f"📊 Direção: {prob_dir:.1%} | Timing: {prob_tim:.1%} | Ativo: {p_ativo:.1%} | Momento: {prob_mom:.1%}\n"
        f"🎯 Entrada pendente: {entrada_ref:.{casas}f} (faixa {zona_min:.{casas}f} a {zona_max:.{casas}f})\n"
        f"⏱️ Validade: {agora:%H:%M} até {fim_janela:%H:%M} (BRT)\n"
        f"🛑 Stop Loss: -{risco_pct_mult:.1f}% em {MULTIPLICADOR}x ({sl_pips:.1f} pips | {sl:.{casas}f})\n"
        f"✅ Take Profit: +{alvo_pct_mult:.1f}% em {MULTIPLICADOR}x ({tp_pips:.1f} pips | {tp:.{casas}f})"
    )

def enviar_telegram(texto: str) -> None:
    url = "https://" + "api." + f"telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    resp = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": texto}, timeout=15)
    resp.raise_for_status()


def dentro_sessao_londres() -> bool:
    agora_brt = datetime.now(timezone(timedelta(hours=-3)))
    if agora_brt.weekday() >= 5:
        return False
    minutos = agora_brt.hour * 60 + agora_brt.minute
    return (7 * 60) <= minutos < (12 * 60)

def main() -> None:
    if not dentro_sessao_londres():
        agora_brt = datetime.now(timezone(timedelta(hours=-3)))
        print(f"Fora da janela 07:00-12:00 BRT ({agora_brt:%d/%m %H:%M}). Nenhuma chamada feita.")
        return

    for i, par in enumerate(PARES):
        try:
            mensagem = avaliar_par(par)
            if mensagem:
                if "COOLDOWN_MINUTOS" in globals():
                    arq_cd = os.path.join(PASTA_DADOS, f"cooldown_{par.replace('/', '_')}_M5H1.txt")
                    agora_ts = time.time()
                    os.makedirs(PASTA_DADOS, exist_ok=True)
                    pode_enviar = True
                    if os.path.exists(arq_cd):
                        try:
                            ultimo_ts = float(open(arq_cd, encoding="utf-8").read().strip())
                            if (agora_ts - ultimo_ts) < COOLDOWN_MINUTOS * 60:
                                pode_enviar = False
                                print(f"{par} [M5+H1]: em cooldown de {COOLDOWN_MINUTOS} min, alerta repetido ignorado.")
                        except ValueError:
                            pass
                    if pode_enviar:
                        enviar_telegram(mensagem)
                        open(arq_cd, "w", encoding="utf-8").write(str(agora_ts))
                else:
                    enviar_telegram(mensagem)
        except Exception as erro:
            print(f"Falha em {par} [M5+H1]: {erro}")
        if i < len(PARES) - 1:
            time.sleep(PAUSA_API_SEGUNDOS)


if __name__ == "__main__":
    main()
