import numpy as np
from hydrodynamics import buoyancy, weight


# Defaults nominais (sobreponíveis via p['act']) — FLAGADOS como não-medidos.
ACT_DEFAULTS = {
    'tau_ar':   0.08,    # s
    'tau_agua': 0.20,    # s
    'Tmax_ar_kgf_per_W': 2.0,   # Tmax_ar = 2·W
    'Tmax_agua_N': None,        # se None, derivado em get_act()
    'kp_z': 8.0,         # ganho proporcional de posição (×m)
    'kd_z': 4.0,         # ganho derivativo de posição (×m)
}


def get_act(p):
    """Resolve o dicionário de atuadores do veículo (defaults + overrides de
    p['act']). Tmax_agua, se não dado, é dimensionado pela autoridade submersa:
    força líquida p/ afundar + margem de manobra (4× o net)."""
    act = dict(ACT_DEFAULTS)
    act.update(p.get('act', {}))
    W = weight(p)
    act['Tmax_ar'] = act['Tmax_ar_kgf_per_W'] * W
    if act['Tmax_agua_N'] is None:
        Fb_full = p['rho_w'] * p['V'] * p['g']
        net_sub = abs(W - Fb_full)                 # |peso - empuxo| submerso
        act['Tmax_agua'] = max(4.0 * net_sub, 0.5 * W)
    else:
        act['Tmax_agua'] = act['Tmax_agua_N']
    return act


def thrust_command(t, z, w, p, alvo, medium):
    """Empuxo COMANDADO [N] (antes de saturar e antes da dinâmica de 1ª ordem)
    para o conjunto 'medium' ('ar' ou 'agua'). Controlador PD de altitude com
    feedforward próprio do meio.

    ar   : feedforward = peso (hover aéreo).
    agua : feedforward = peso - empuxo(z) (hover submerso do veículo negativamente
           flutuante; só o net precisa ser sustentado pelos T200)."""
    act = get_act(p)
    kp, kd = act['kp_z'] * p['m'], act['kd_z'] * p['m']
    e = alvo(t) - z
    if medium == 'ar':
        T_ff = weight(p)
    else:  # 'agua'
        T_ff = max(weight(p) - buoyancy(z, p), 0.0)
    return T_ff + kp * e - kd * w


def saturate(T_cmd, p, medium):
    """Satura o comando no T_max do conjunto (curva de saturação por meio)."""
    act = get_act(p)
    Tmax = act['Tmax_ar'] if medium == 'ar' else act['Tmax_agua']
    return float(np.clip(T_cmd, 0.0, Tmax))


def thrust_rates(t, z, w, T_ar, T_agua, p, alvo):
    """Derivadas de 1ª ordem dos dois estados de empuxo:
        dT/dt = (T_cmd_saturado - T) / tau
    Retorna (dT_ar/dt, dT_agua/dt)."""
    act = get_act(p)
    Tar_cmd = saturate(thrust_command(t, z, w, p, alvo, 'ar'), p, 'ar')
    Tag_cmd = saturate(thrust_command(t, z, w, p, alvo, 'agua'), p, 'agua')
    dT_ar = (Tar_cmd - T_ar) / act['tau_ar']
    dT_agua = (Tag_cmd - T_agua) / act['tau_agua']
    return dT_ar, dT_agua


def thrust_total(z, T_ar, T_agua, p):
    """Empuxo líquido efetivo [N] com handover por fração submersa:
        T_total = (1 - f)·T_ar + f·T_agua.
    No ar (f=0): só rotores aéreos. Submerso (f=1): só T200. Transição: blend."""
    from transition import frac_sub
    f = frac_sub(z, p)
    return (1.0 - f) * T_ar + f * T_agua
