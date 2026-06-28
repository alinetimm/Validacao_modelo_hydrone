
import numpy as np
from pymavlink import mavutil


def read_bin(path, types=('ATT', 'IMU', 'RCOU', 'BARO', 'SURF')):
    """Lê um .BIN ArduPilot e devolve arrays BRUTOS em tempo de boot [s].
    IMU usa a unidade primária (I==0). SURF (se existir) traz a profundidade do
    rangefinder — nesta instrumentação não confiável, lida apenas p/ diagnóstico."""
    m = mavutil.mavlink_connection(path)
    out = {'att': [], 'acc': [], 'rcou': [], 'baro': [], 'surf': []}
    while True:
        msg = m.recv_match(type=list(types), blocking=False)
        if msg is None:
            break
        tp = msg.get_type()
        t = getattr(msg, 'TimeUS', None)
        if t is None:
            continue
        t = t / 1e6
        if tp == 'ATT':
            out['att'].append([t, msg.Roll, msg.Pitch, msg.Yaw])
        elif tp == 'IMU' and getattr(msg, 'I', 0) == 0:
            out['acc'].append([t, msg.AccX, msg.AccY, msg.AccZ])
        elif tp == 'RCOU':
            out['rcou'].append([t] + [getattr(msg, f'C{i}', np.nan) for i in range(1, 9)])
        elif tp == 'BARO' and getattr(msg, 'I', 0) == 0:
            out['baro'].append([t, msg.Alt, getattr(msg, 'Press', np.nan)])
        elif tp == 'SURF':
            out['surf'].append([t, getattr(msg, 'Depth', np.nan)])
    return {k: np.array(v) for k, v in out.items() if len(v)}


def read_tlog_attitude(path):
    """Lê ATTITUDE + SYSTEM_TIME de um .tlog e devolve (t_boot, roll°, pitch°).
    SYSTEM_TIME mapeia o wallclock do GCS para time_boot_ms do autopiloto, levando
    o tlog ao MESMO relógio do BIN. Dados BRUTOS (sem filtragem)."""
    m = mavutil.mavlink_connection(path)
    att_wall, att_rp, st = [], [], []
    while True:
        msg = m.recv_match(type=['ATTITUDE', 'SYSTEM_TIME'], blocking=False)
        if msg is None:
            break
        tp = msg.get_type()
        if tp == 'ATTITUDE':
            att_wall.append(msg._timestamp)
            att_rp.append([np.degrees(msg.roll), np.degrees(msg.pitch)])
        elif tp == 'SYSTEM_TIME':
            st.append([msg._timestamp, msg.time_boot_ms / 1e3])
    att_wall = np.array(att_wall); att_rp = np.array(att_rp); st = np.array(st)
    if len(st) < 2:
        raise RuntimeError("tlog sem SYSTEM_TIME suficiente para sincronizar.")
    order = np.argsort(st[:, 0])
    t_boot = np.interp(att_wall, st[order, 0], st[order, 1])
    return t_boot, att_rp[:, 0], att_rp[:, 1]


def sample_rate(t):
    """Taxa de amostragem estimada [Hz] = 1/mediana(dt). Robusta a outliers."""
    t = np.asarray(t)
    return 1.0 / np.median(np.diff(t)) if len(t) > 5 else float('nan')
