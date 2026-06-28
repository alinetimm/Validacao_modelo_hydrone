"""
validation/synchronize.py — Alinhamento temporal honesto
=========================================================
Dois alinhamentos, ambos por CORRELAÇÃO CRUZADA, com o LAG REPORTADO (nunca
escondido no gráfico):

  1) sync_bin_tlog : valida o relógio BIN<->tlog (Parte A). Ambos já em tempo de
     boot via SYSTEM_TIME; o lag residual mede a qualidade do mapa. ~0 => OK.

  2) align_sim_exp : alinha SIMULAÇÃO e EXPERIMENTO pelo MESMO critério físico —
     maximizar a correlação cruzada de um observável comum (força específica
     vertical, ou roll). Corrige a inconsistência do monólito (exp ancorado no
     pico de impacto, sim em z=0). O lag resultante é devolvido e REPORTADO.

Nenhum dos dois desloca dados "por baixo"; o deslocamento é um número explícito.
"""

import numpy as np


def _xcorr_lag(t_a, a, t_b, b, fs, max_lag=4.0):
    """Lag [s] que maximiza a correlação cruzada de a(t) vs b(t). Positivo => b
    atrasado em relação a a. Reamostra ambos numa grade comum a 'fs' Hz."""
    t0 = max(t_a[0], t_b[0]); t1 = min(t_a[-1], t_b[-1])
    if t1 - t0 < 1.0:
        return 0.0, 0.0
    grid = np.arange(t0, t1, 1.0 / fs)
    x = np.interp(grid, t_a, a); y = np.interp(grid, t_b, b)
    x = x - x.mean(); y = y - y.mean()
    if x.std() < 1e-9 or y.std() < 1e-9:
        return 0.0, 0.0
    lags = np.arange(-int(max_lag * fs), int(max_lag * fs) + 1)
    corr = []
    for l in lags:
        if l >= 0:
            xx, yy = x[l:], y[:len(y) - l] if l > 0 else y
        else:
            xx, yy = x[:l], y[-l:]
        n = min(len(xx), len(yy))
        if n < 10:
            corr.append(0.0); continue
        c = np.corrcoef(xx[:n], yy[:n])[0, 1]
        corr.append(0.0 if np.isnan(c) else c)
    corr = np.array(corr)
    k = int(np.argmax(corr))
    return lags[k] / fs, float(corr[k])


def sync_bin_tlog(raw_bin, tlog_path, dof='roll', fs=20.0, max_lag=5.0):
    """Lag residual BIN<->tlog (deveria ser ~0 se SYSTEM_TIME está correto)."""
    from read_logs import read_tlog_attitude
    tb, tr, tp = read_tlog_attitude(tlog_path)
    col = 1 if dof == 'roll' else 2
    sb = tr if dof == 'roll' else tp
    lag, rho = _xcorr_lag(raw_bin['att'][:, 0], raw_bin['att'][:, col],
                          tb, sb, fs, max_lag)
    return {'lag_s': lag, 'rho': rho}


def align_sim_exp(sim_d, exp_d, channel='sf_up', fs=20.0, max_lag=4.0,
                  rho_gate=0.5):
    """Alinha simulação ao experimento por correlação cruzada do canal comum.
    Retorna o lag [s] (positivo => simulação atrasada vs experimento) e ρ no pico.

    GATE DE ρ (correção de auditoria): quando o pico de correlação é fraco
    (ρ < rho_gate) OU encosta no limite de busca (±max_lag), NÃO há forma
    transiente compartilhada — o "lag" seria artefato do otimizador, não atraso
    físico. Nesse caso devolve lag=0 e aligned=False; o gráfico/tabela passam a
    mostrar 'sem correlação significativa' em vez de um número enganoso.

    sim_d, exp_d : dicts de process_data (t, roll, pitch, sf_up), já em t=0 na
    travessia/cruzamento e detrendados."""
    if channel == 'sf_up':
        ta, a = exp_d['t_sf'], exp_d['sf_up']
        tb, b = sim_d['t'], sim_d['sf_up']
    else:
        ta, a = exp_d['t_att'], exp_d[channel]
        tb, b = sim_d['t'], sim_d[channel]
    lag, rho = _xcorr_lag(ta, a, tb, b, fs, max_lag)
    at_bound = abs(abs(lag) - max_lag) < (1.5 / fs)   # lag colado no teto de busca
    aligned = (rho >= rho_gate) and (not at_bound)
    return {'lag_s': (lag if aligned else 0.0), 'lag_raw': lag, 'rho': rho,
            'aligned': aligned, 'channel': channel}
