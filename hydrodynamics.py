
import numpy as np
from transition import v_sub, frac_sub, dfrac_dz

def buoyancy(z, p):
    """Empuxo hidrostático [N], +para cima."""
    return p['rho_w'] * v_sub(z, p) * p['g']


def weight(p):
    """Peso [N]."""
    return p['m'] * p['g']


def drag_z(z, w, p):
    """Arrasto vertical [N], oposto a w. Coeficiente interpolado ar<->água por
    f(z): linear (D) + quadrático (D2). O quadrático domina na água."""
    f = frac_sub(z, p)
    D1 = (1 - f) * p['D_ar'] + f * p['D_agua']
    D2 = (1 - f) * p.get('D2_ar', 0.0) + f * p.get('D2_agua', 0.0)
    return -(D1 * w + D2 * np.abs(w) * w)

def added_mass_unit(p):
    """Matriz de massa adicionada PLENA (água), 3x3 nos eixos [w, p_roll, q_pitch].

        [ Zw    Kpz   Zq  ]
        [ Kpz   Kp    0   ]
        [ Zq    0     Mq  ]

    Zw  : massa adicionada de heave              [kg]   (~0,5·rho_w·V p/ bluff body)
    Kp  : inércia adicionada de roll             [kg·m²]
    Mq  : inércia adicionada de pitch            [kg·m²]
    Zq  : ACOPLAMENTO heave<->pitch              [kg·m]  <- mecanismo da travessia
    Kpz : ACOPLAMENTO heave<->roll               [kg·m]  <- mecanismo da travessia
    """
    Zw, Kp, Mq, Zq, Kpz = p['Zw'], p['Kp'], p['Mq'], p['Zq'], p['Kpz']
    return np.array([[Zw,  Kpz, Zq],
                     [Kpz, Kp,  0.0],
                     [Zq,  0.0, Mq]])


def added_mass(z, p):
    """Massa adicionada interpolada por submersão: f(z)·M_A_unit (≈0 no ar)."""
    return frac_sub(z, p) * added_mass_unit(p)


def added_mass_gradient(z, p):
    """dM_A/dz = (df/dz)·M_A_unit [SI/m]. Fonte da força de variação de massa
    adicionada (entrada/saída d'água), não-nula só na zona de transição."""
    return dfrac_dz(z, p) * added_mass_unit(p)


def rigid_body_mass(p):
    """Matriz de massa rígida diagonal [m, Ixx, Iyy] nos eixos [w, p_roll, q_pitch].
    Inércias no CoM (tensor L do CAD; produtos de inércia desprezíveis no CoM —
    validado: os grandes produtos do CAD são artefato de eixos paralelos)."""
    return np.diag([p['m'], p['Ixx'], p['Iyy']])


# ──────────────────────────────────────────────────────────────────
# MOMENTOS (roll / pitch)
# ──────────────────────────────────────────────────────────────────
def restoring_moment(z, ang, p):
    """Binário restaurador metacêntrico submerso [N·m]:
        -rho_w·g·V_sub(z)·BG·sin(ang).
    BG é o braço empuxo-peso (vertical). CB alinhado horizontalmente com CG
    (validado) => sem momento de trim estático; só o braço vertical importa."""
    return -p['rho_w'] * p['g'] * v_sub(z, p) * p['BG'] * np.sin(ang)


def rotational_damping_coef(z, p):
    """Coeficiente de arrasto rotacional [N·m·s/rad], interpolado ar<->água."""
    f = frac_sub(z, p)
    return (1 - f) * p['Drot_ar'] + f * p['Drot_agua']
