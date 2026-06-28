
import numpy as np

L_ARM = 0.30
_A = L_ARM / np.sqrt(2.0)
ROTORES = [(_A, _A), (_A, -_A), (-_A, _A), (-_A, -_A)]   # (x, y) no corpo [m]

GE = {'k_max': 2.0, 'h_ge': 0.15}   # teto e escala do efeito de solo [-, m]


def ground_effect_gain(h):
    """Amplificação de empuxo de UM rotor pela proximidade da superfície, em
    função da altura real h do rotor [m]. Suave, limitada em [1, k_max].
    h<=0 (rotor na/abaixo da água): 1 (sem efeito de solo aéreo)."""
    if h <= 0:
        return 1.0
    return 1.0 + (GE['k_max'] - 1.0) / (1.0 + (h / GE['h_ge'])**2)


def ground_effect_moments(z_cg, phi, theta, T_total):
    """Momentos diferenciais (roll, pitch) [N·m] do efeito de solo, rotor-a-rotor.
    A parcela uniforme cancela por simetria; sobra a diferencial, estabilizadora.
    O sinal sai da geometria, não é imposto."""
    n = len(ROTORES)
    T0 = T_total / n
    Mx = My = 0.0
    for (x, y) in ROTORES:
        h = z_cg + y * np.sin(phi) - x * np.sin(theta)   # altura inercial do rotor
        Fz = T0 * ground_effect_gain(h)
        Mx += y * Fz       # roll  = Σ  y·Fz
        My += -x * Fz      # pitch = Σ -x·Fz
    return Mx, My


def aero_drag_z(z, w, p):
    """Gancho para arrasto aerodinâmico vertical dedicado [N]. Por ora 0: o
    arrasto aéreo já entra via D_ar interpolado em hydrodynamics.drag_z. Mantido
    separado para extensão (p.ex. arrasto de carenagem em voo de translação)."""
    return 0.0
