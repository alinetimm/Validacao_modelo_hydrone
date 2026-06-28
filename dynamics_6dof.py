
import numpy as np
from scipy.integrate import solve_ivp

from transition import frac_sub, medium_label
from hydrodynamics import (
    buoyancy, weight, drag_z, added_mass, added_mass_gradient,
    rigid_body_mass, restoring_moment, rotational_damping_coef,
)
from aerodynamics import ground_effect_moments
from actuators import thrust_rates, thrust_total

COMUM = dict(g=9.8066, rho_w=997.0, z_T=0.15, kp_att=0.6, kd_att=0.25)

# CENÁRIO 1 — drone ~1 kg do paper (Evald et al.). Positivamente flutuante.
PARAMS_PAPER = dict(
    nome='paper_1kg', m=1.3884, V=1.5427e-3, Ixx=0.0142, Iyy=0.0142, Izz=0.0284,
    Zw=0.77, Kp=0.002, Mq=0.002, Zq=0.08, Kpz=0.06,
    BG=0.02, Drot_ar=0.02, Drot_agua=0.3,
    D_ar=0.20, D_agua=25.0, D2_ar=0.0, D2_agua=8.0,
    act={'tau_ar': 0.06, 'tau_agua': 0.15},
    **COMUM)

# CENÁRIO 2 — Hydrone J v1 ~10 kg (CAD). Negativamente flutuante (Fb/W=0,81).
# Inércias = tensor L no CoM (validado). Coeficientes hidro identificados (Parte E).
PARAMS_CAD = dict(
    nome='hydroneJ_10kg', m=10.24966, V=8.32861e-3,
    Ixx=0.34767, Iyy=0.41661, Izz=0.38190,
    Zw=4.0, Kp=0.05, Mq=0.06, Zq=1.83, Kpz=1.45,
    BG=0.0111, Drot_ar=0.05, Drot_agua=2.77,
    D_ar=0.5, D_agua=150.0, D2_ar=0.0, D2_agua=60.0,
    act={'tau_ar': 0.08, 'tau_agua': 0.20},
    **COMUM)

def eom(t, s, p, alvo, ge_on=True):
    """Estado aumentado s = [z, w, φ, p, θ, q, T_ar, T_agua].
    Retorna ds/dt. Resolve M(z)·ν̇ = rhs com rhs já descontando a força de
    variação de massa adicionada (dM_A/dz·ż)·ν."""
    z, w, phi, pr, th, q, T_ar, T_agua = s
    nu = np.array([w, pr, q])

    # --- empuxo efetivo com handover + dinâmica de 1ª ordem ---
    T = thrust_total(z, T_ar, T_agua, p)
    dT_ar, dT_agua = thrust_rates(t, z, w, T_ar, T_agua, p, alvo)

    # --- forças/momentos generalizados τ - D(ν) - G(η) ---
    F_heave = T - weight(p) + buoyancy(z, p) + drag_z(z, w, p)
    drot = rotational_damping_coef(z, p)
    mge_r, mge_p = ground_effect_moments(z, phi, th, T) if ge_on else (0.0, 0.0)
    M_roll = (-p['kp_att'] * phi - p['kd_att'] * pr
              + restoring_moment(z, phi, p) - drot * pr + mge_r)
    M_pitch = (-p['kp_att'] * th - p['kd_att'] * q
               + restoring_moment(z, th, p) - drot * q + mge_p)
    rhs = np.array([F_heave, M_roll, M_pitch])

    dMA = added_mass_gradient(z, p)        # dM_A/dz
    rhs = rhs - (dMA @ nu) * w             # ż = w

    M = rigid_body_mass(p) + added_mass(z, p)
    acc = np.linalg.solve(M, rhs)

    return [w, acc[0], pr, acc[1], q, acc[2], dT_ar, dT_agua]


def specific_force_up(t, z, w, T_ar, T_agua, p):
    """Força específica VERTICAL (inercial, +para cima) [m/s²] = (forças
    não-gravitacionais)/m. Grandeza diretamente comparável ao acelerômetro
    rotacionado ao up inercial (ver data/process_data). Em hover -> g."""
    T = thrust_total(z, T_ar, T_agua, p)
    return (T + buoyancy(z, p) + drag_z(z, w, p)) / p['m']


def simulate(p, alvo, z0, t_end=18.0, n=1800, ge_on=True):
    """Integra o modelo. Estado inicial em repouso na altura z0 (T_ar em hover,
    T_agua em hover submerso). Retorna séries + t_cross (cruzamento da superfície).

    t_cross é o instante z≈0; serve de âncora INTERNA da simulação. O alinhamento
    final sim<->experimento é feito por correlação cruzada (validation/synchronize),
    com o lag REPORTADO — não se usa t_cross como verdade absoluta do overlay."""
    from actuators import get_act
    act = get_act(p)
    T_ar0 = min(weight(p), act['Tmax_ar'])
    T_agua0 = max(weight(p) - p['rho_w'] * p['V'] * p['g'], 0.0) if z0 < 0 else 0.0
    s0 = [z0, 0, 0, 0, 0, 0, T_ar0, T_agua0]

    sol = solve_ivp(eom, [0, t_end], s0, args=(p, alvo, ge_on), method='DOP853',
                    dense_output=True, rtol=1e-7, atol=1e-7, max_step=0.02)
    t = np.linspace(0, t_end, n)
    z, w, phi, pr, th, q, T_ar, T_agua = sol.sol(t)

    az = np.array([specific_force_up(ti, zi, wi, tai, twi, p)
                   for ti, zi, wi, tai, twi in zip(t, z, w, T_ar, T_agua)])
    t_cross = t[np.argmin(np.abs(z))]

    return dict(t=t, z=z, w=w, roll=np.degrees(phi), pitch=np.degrees(th),
                sf_up=az, T_ar=T_ar, T_agua=T_agua, t_cross=t_cross,
                frac=np.array([frac_sub(zi, p) for zi in z]))
