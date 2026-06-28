
import numpy as np
from scipy.ndimage import uniform_filter1d

def detect_transition(raw, var_win_s=1.6, rcou_gate=1200):
    """Instante da travessia [s, tempo de boot] pelo PICO de variância móvel de
    |Acc|, restrito a janelas com motor ativo (RCOU médio > rcou_gate). A
    interface ar-água gera o maior transiente inercial do ensaio; o baro não a vê.

    var_win_s em SEGUNDOS (convertido p/ amostras pela taxa real do IMU) — corrige
    a janela-em-amostras do monólito antigo."""
    acc, rcou = raw['acc'], raw['rcou']
    t = acc[:, 0]
    fs = 1.0 / np.median(np.diff(t))
    win = max(5, int(round(var_win_s * fs)))
    amag = np.sqrt(acc[:, 1]**2 + acc[:, 2]**2 + acc[:, 3]**2)
    var = uniform_filter1d(amag**2, win) - uniform_filter1d(amag, win)**2
    pwm = np.interp(t, rcou[:, 0], np.nanmean(rcou[:, 1:], axis=1))
    cand = [i for i in np.argsort(var)[::-1] if pwm[i] > rcou_gate]
    if not cand:
        cand = [int(np.argmax(var))]
    return float(t[cand[0]])


# ──────────────────────────────────────────────────────────────────
# FORÇA ESPECÍFICA VERTICAL INERCIAL (acelerômetro + atitude -> up)
# ──────────────────────────────────────────────────────────────────
def specific_force_up_exp(raw):
    """Rotaciona o acelerômetro (corpo FRD) ao inercial usando ATT e devolve a
    força específica VERTICAL (+para cima) [m/s²], nos tempos do IMU. Variável
    NOVA — não toca em raw['acc'].

    Retorna (t_imu, sf_up). Auto-checa o sinal para dar +g em repouso."""
    acc, att = raw['acc'], raw['att']
    t = acc[:, 0]
    ax, ay, az = acc[:, 1], acc[:, 2], acc[:, 3]
    # atitude (rad) interpolada nos tempos do IMU
    roll = np.radians(np.interp(t, att[:, 0], att[:, 1]))
    pitch = np.radians(np.interp(t, att[:, 0], att[:, 2]))
    # componente Down do vetor inercial (FRD->NED) e UP = -Down
    a_down = -np.sin(pitch) * ax + np.cos(pitch) * np.sin(roll) * ay \
        + np.cos(pitch) * np.cos(roll) * az
    sf_up = -a_down
    # auto-chece de sinal: em repouso a força específica vertical ≈ +g
    if np.median(sf_up) < 0:
        sf_up = -sf_up
    return t, sf_up


# ──────────────────────────────────────────────────────────────────
# JANELA EM TORNO DA TRANSIÇÃO + DETREND POR BASELINE (variáveis novas)
# ──────────────────────────────────────────────────────────────────
def _baseline_detrend(t, y, pre, lo=-1.0):
    """Subtrai a média do trecho [-pre, lo) (regime pré-travessia). Remove offset
    de trim/bias do sensor de forma consistente. Se o pré-travessia tiver poucos
    dados (lacuna de log na entrada por corte de throttle), usa o 1º segundo de
    dados disponível na janela como referência. NÃO altera o vetor original."""
    base = y[(t >= -pre) & (t < lo)]
    if len(base) < 5 and len(t):
        base = y[(t >= t.min()) & (t <= t.min() + 1.0)]
    return y - (base.mean() if len(base) else 0.0)


def window_experiment(raw, t_tr=None, pre=6.0, pos=10.0):
    """Recorta o experimento em torno da travessia e devolve as 3 grandezas de
    validação, já em t=0 na travessia e detrendadas por baseline:
        roll [°], pitch [°], força específica vertical [m/s²].
    Todas são VARIÁVEIS NOVAS; os arrays brutos permanecem intactos."""
    if t_tr is None:
        t_tr = detect_transition(raw)

    att = raw['att']
    t_imu, sf_up = specific_force_up_exp(raw)

    # roll/pitch (tempos da ATT)
    ta = att[:, 0] - t_tr
    ma = (ta >= -pre) & (ta <= pos)
    roll = _baseline_detrend(ta[ma], att[ma, 1].copy(), pre)
    pitch = _baseline_detrend(ta[ma], att[ma, 2].copy(), pre)

    # força específica (tempos do IMU)
    tc = t_imu - t_tr
    mc = (tc >= -pre) & (tc <= pos)
    sf = _baseline_detrend(tc[mc], sf_up[mc].copy(), pre)

    return dict(t_tr=t_tr,
                t_att=ta[ma], roll=roll, pitch=pitch,
                t_sf=tc[mc], sf_up=sf,
                fs_att=1.0 / np.median(np.diff(att[:, 0])),
                fs_imu=1.0 / np.median(np.diff(t_imu)))


def window_submerged(raw, t0, t1):
    """Extrai o regime SUBMERSO (natação, log_498) na janela de boot [t0, t1].
    Devolve roll, pitch e força específica vertical, com o tempo recolocado em
    0 no início da janela e a média removida (sem 'trim' de travessia aqui).
    Variáveis novas; o bruto permanece intacto."""
    att = raw['att']
    t_imu, sf_up = specific_force_up_exp(raw)
    ma = (att[:, 0] >= t0) & (att[:, 0] <= t1)
    mc = (t_imu >= t0) & (t_imu <= t1)
    ta = att[ma, 0] - t0
    tc = t_imu[mc] - t0
    roll = att[ma, 1].copy() - att[ma, 1].mean()
    pitch = att[ma, 2].copy() - att[ma, 2].mean()
    sf = sf_up[mc].copy() - sf_up[mc].mean()
    return dict(t_att=ta, roll=roll, pitch=pitch, t_sf=tc, sf_up=sf,
                fs_att=1.0 / np.median(np.diff(att[ma, 0])))


def detrend_sim(sim, pre=6.0):
    """Detrenda as séries simuladas pela MESMA regra de baseline, para comparação
    coerente com o experimento. Variáveis novas; não altera o dict sim original."""
    ts = sim['t'] - sim['t_cross']
    def db(y):
        base = y[(ts >= -pre) & (ts < -1.0)]
        return y - (base.mean() if len(base) else 0.0)
    return dict(t=ts, roll=db(sim['roll'].copy()),
                pitch=db(sim['pitch'].copy()), sf_up=db(sim['sf_up'].copy()))
