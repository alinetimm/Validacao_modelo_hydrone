
import numpy as np


def v_sub(z, p):
    """Volume submerso [m^3] em função da altura z (z para cima, superfície 0).

    Forma LINEAR por partes (hipótese do paper). PONTO DE EXTENSÃO: substituir
    o ramo central pela soma analítica esfera (eq.100) + 4 cilindros (eq.101)
    do casulo do Hydrone para a curva de empuxo geometricamente exata."""
    zT, V = p['z_T'], p['V']
    if z >= zT:
        return 0.0
    if z <= -zT:
        return V
    return V * (zT - z) / (2.0 * zT)


def frac_sub(z, p):
    """Fração submersa f(z) em [0, 1]. Interpola arrasto e massa adicionada
    entre os regimes ar (f=0) e água (f=1)."""
    return v_sub(z, p) / p['V']


def dfrac_dz(z, p):
    """Derivada df/dz [1/m]. Não-nula apenas na zona de transição, onde vale
    -1/(2 z_T). É o fator que gera a força impulsiva de massa adicionada
    (efeito de entrada/saída d'água) sem nenhum termo ad-hoc de impacto."""
    zT = p['z_T']
    if -zT < z < zT:
        return -1.0 / (2.0 * zT)
    return 0.0


def medium_label(z, p):
    """Rótulo qualitativo do meio para diagnóstico/log."""
    f = frac_sub(z, p)
    if f <= 1e-6:
        return 'AR'
    if f >= 1.0 - 1e-6:
        return 'AGUA'
    return 'TRANSICAO'
