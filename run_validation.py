
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from dynamics_6dof import PARAMS_PAPER, PARAMS_CAD, simulate
from dynamics_6dof import eom
from generate_results import figura, figura_submerso
from read_logs import read_bin, sample_rate
from process_data import (window_experiment, window_submerged,
                          detrend_sim, detect_transition)
from synchronize import sync_bin_tlog, align_sim_exp
from metrics import build_table, table_to_csv, print_table


def damped_freq_zeta(t, y):
    """Estima (ωn, ζ) de um sinal oscilatório por: frequência dominante (FFT) e
    decremento logarítmico sobre a envoltória de picos. Robusto a sinal ruidoso/
    curto; retorna NaN se não houver oscilação clara."""
    y = np.asarray(y) - np.mean(y)
    if len(y) < 20:
        return float('nan'), float('nan')
    fs = 1.0 / np.median(np.diff(t))
    Y = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1.0 / fs)
    fd = f[1:][np.argmax(Y[1:])] if len(f) > 1 else float('nan')
    wd = 2 * np.pi * fd
    # picos para decremento logarítmico
    from scipy.signal import find_peaks
    pk, _ = find_peaks(np.abs(y), distance=max(1, int(fs / max(fd, 0.1) / 2)))
    if len(pk) >= 3:
        amps = np.abs(y[pk])
        amps = amps[amps > 0]
        if len(amps) >= 3:
            n = len(amps) - 1
            delta = np.log(amps[0] / amps[-1]) / n if amps[-1] > 0 else np.nan
            zeta = delta / np.sqrt(4 * np.pi**2 + delta**2) if np.isfinite(delta) else np.nan
            wn = wd / np.sqrt(1 - zeta**2) if (np.isfinite(zeta) and zeta < 1) else wd
            return float(wn), float(zeta)
    return float(wd), float('nan')

# ── trajetórias de referência (z para cima; z0≈-1 m no submerso, real do ensaio) ──
ALVOS = {
    'AR -> AGUA': dict(alvo=lambda t: 1.0 - 0.6 * t,  z0=1.0),
    'AGUA -> AR': dict(alvo=lambda t: -1.0 + 0.6 * t, z0=-1.0),
}
LOGS = {'AR -> AGUA': ('log_37_UnknownDate.bin', '2026-05-11_16-37-09.tlog'),
        'AGUA -> AR': ('log_38_UnknownDate.bin', '2026-05-11_16-41-20.tlog')}

# ── ÂNCORAS de travessia em TEMPO DE BOOT, do sync de VÍDEO (tabela manual) ──
# Substituem o detector automático: a travessia foi GENTIL (throttle cortado na
# entrada, emersão suave) e NÃO coincide com o pico de variância inercial — este
# último prende em outro evento (~+20 s no log_37: fundo/T200; ~+110 s no log_38:
# decolagem aérea pós 2º arm). As âncoras de vídeo são o evento físico correto.
ANCORAS = {'AR -> AGUA': 204.0, 'AGUA -> AR': 48.0}    # s (boot)
# janela assimétrica: a dinâmica gentil se desenvolve DEPOIS do cruzamento
JANELA = dict(pre=3.0, pos=10.0)

# ── cenário SUBMERSO (natação): log_498, janela de boot da tabela "1:04 a 2:24" ──
LOG_SUBMERSO = dict(bin='log_498_UnknownDate.bin', t0=64.0, t1=144.0)


def simular_cenario(p):
    """Roda as duas travessias para um conjunto de parâmetros; devolve dict
    {linha: sim_detrendado}."""
    out = {}
    for linha, cfg in ALVOS.items():
        sim = simulate(p, cfg['alvo'], cfg['z0'])
        out[linha] = detrend_sim(sim)
    return out


def carregar_experimento(logs_dir):
    """Lê e processa os dois ensaios reais; devolve {linha: exp_d} e o bruto.
    A travessia é ANCORADA no tempo de vídeo (ANCORAS), não no detector
    automático (que prende no evento errado para travessias gentis)."""
    exp, raw_all = {}, {}
    for linha, (binf, _) in LOGS.items():
        path = os.path.join(logs_dir, binf)
        if not os.path.exists(path):
            return None, None
        raw = read_bin(path)
        raw_all[linha] = raw
        exp[linha] = window_experiment(raw, t_tr=ANCORAS[linha],
                                       pre=JANELA['pre'], pos=JANELA['pos'])
    return exp, raw_all


def check_axis_alignment(raw_all, sim_cad):
    """Diagnóstico CAD<->ArduPilot: confere se o eixo de maior excursão de
    atitude na travessia é consistente entre roll e pitch nos dois lados. Não
    reorienta nada — apenas ALERTA se houver suspeita de troca de eixo (X<->Y),
    o único ponto pedido para validar."""
    print("\n[Diagnóstico eixos CAD<->ArduPilot]")
    for linha, raw in raw_all.items():
        e = window_experiment(raw, t_tr=ANCORAS[linha],
                              pre=JANELA['pre'], pos=JANELA['pos'])
        exc_roll = np.ptp(e['roll']); exc_pitch = np.ptp(e['pitch'])
        s = sim_cad[linha]
        m = (s['t'] >= -1) & (s['t'] <= 5)
        sr = np.ptp(s['roll'][m]); sp = np.ptp(s['pitch'][m])
        dom_exp = 'roll' if exc_roll > exc_pitch else 'pitch'
        dom_sim = 'roll' if sr > sp else 'pitch'
        # GUARDA: a comparação de dominância só é válida se as excursões forem de
        # MAGNITUDE comparável. Se o modelo super/subprevê (razão fora de [0.5,2]),
        # o teste de troca de eixo é inconclusivo — não dispara alerta falso.
        emag = max(exc_roll, exc_pitch); smag = max(sr, sp)
        razao = smag / emag if emag > 1e-6 else float('inf')
        if not (0.5 <= razao <= 2.0):
            flag = '  (inconclusivo: magnitudes muito diferentes, razao=%.1fx)' % razao
        elif dom_exp == dom_sim:
            flag = '  OK'
        else:
            flag = '  <-- POSSIVEL TROCA DE EIXO X<->Y'
        print(f"  {linha:12s} exp(Δroll={exc_roll:5.1f}°,Δpitch={exc_pitch:5.1f}°) "
              f"sim(Δroll={sr:5.1f}°,Δpitch={sp:5.1f}°) "
              f"dom: exp={dom_exp}/sim={dom_sim}{flag}")


def _is_free_decay(t, y, min_cycles=3):
    """Detecta se o segmento é DECAIMENTO LIVRE (envoltória de picos monotonicamente
    decrescente) — único caso em que ζ por decremento logarítmico é válido. Dados
    de manobra COMANDADA não passam (envoltória não-decrescente)."""
    from scipy.signal import find_peaks
    yc = np.asarray(y) - np.mean(y)
    pk, _ = find_peaks(np.abs(yc))
    if len(pk) < min_cycles + 1:
        return False
    amps = np.abs(yc[pk])
    # decaimento: maioria dos picos menores que o anterior
    quedas = np.mean(np.diff(amps) < 0)
    return quedas > 0.7


def cenario_submerso(logs_dir, op):
    """Cenário SUBMERSO (natação, log_498): figura do regime REAL (manobra
    comandada). NÃO sobrepõe a resposta livre do modelo — seriam excitações
    diferentes, e a sobreposição sugeria uma comparação que não existe. ζ só é
    reportado se o trecho for decaimento livre genuíno."""
    path = os.path.join(logs_dir, LOG_SUBMERSO['bin'])
    if not os.path.exists(path):
        print("\n[AVISO] log_498 não encontrado; cenário submerso pulado.")
        return
    raw = read_bin(path)
    exp_sub = window_submerged(raw, LOG_SUBMERSO['t0'], LOG_SUBMERSO['t1'])

    # figura: SOMENTE o experimento real (regime submerso de natação)
    figura_submerso(op('resultado_experimento_submerso.pdf'),
                    'CENARIO SUBMERSO - Natacao (manobra comandada) | Hydrone J v1 (log_498)',
                    exp_sub, sim_sub=None)

    print("\n[Cenário submerso - log_498]")
    print(f"  janela boot [{LOG_SUBMERSO['t0']:.0f},{LOG_SUBMERSO['t1']:.0f}]s | "
          f"roll std={np.std(exp_sub['roll']):.1f}° range={np.ptp(exp_sub['roll']):.1f}°")
    if _is_free_decay(exp_sub['t_att'], exp_sub['roll']):
        wn_e, z_e = damped_freq_zeta(exp_sub['t_att'], exp_sub['roll'])
        # referência do modelo: resposta livre submersa (mesmo modo estrutural)
        p = PARAMS_CAD
        from scipy.integrate import solve_ivp
        s0 = [-1.0, 0, 0, 0, np.radians(15), 0, 0, max(weight_net(p), 0)]
        sol = solve_ivp(eom, [0, 18], s0, args=(p, lambda t: -1.0, False),
                        method='DOP853', dense_output=True, rtol=1e-7, atol=1e-7,
                        max_step=0.02)
        ts = np.linspace(0, 18, 1800)
        wn_s, z_s = damped_freq_zeta(ts, np.degrees(sol.sol(ts)[2]))
        print(f"  modal roll  exp: ωn≈{wn_e:.2f} rad/s, ζ≈{z_e:.3f}  |  "
              f"modelo(livre): ωn≈{wn_s:.2f} rad/s, ζ≈{z_s:.3f}")
    else:
        print("  [!] trecho é MANOBRA COMANDADA, não decaimento livre: ζ/ωn não")
        print("      extraíveis aqui. Para validar o modo submerso (ζ≈0,12 esperado),")
        print("      isolar um segmento de PERTURBAÇÃO LIVRE (soltar e deixar oscilar).")
    print("  [OK] resultado_experimento_submerso.pdf  (regime real; sem overlay enganoso)")


def weight_net(p):
    """Empuxo líquido p/ hover submerso (peso - empuxo pleno), >=0."""
    return p['m'] * p['g'] - p['rho_w'] * p['V'] * p['g']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', default='.', help='pasta com .bin/.tlog')
    ap.add_argument('--out', default='.', help='pasta de saída dos PDFs')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    op = lambda f: os.path.join(args.out, f)

    print("=" * 60)
    print("VALIDAÇÃO TRANS-MEIO HYDRONE — pipeline modular")
    print("=" * 60)
    print(f"  Fb/W paper = {PARAMS_PAPER['rho_w']*PARAMS_PAPER['V']/PARAMS_PAPER['m']:.3f} "
          f"(positivamente flutuante)")
    print(f"  Fb/W CAD   = {PARAMS_CAD['rho_w']*PARAMS_CAD['V']/PARAMS_CAD['m']:.3f} "
          f"(negativamente flutuante)")

    # ── CENÁRIOS 1 e 2: simulação (não dependem de log) ──
    sim_paper = simular_cenario(PARAMS_PAPER)
    sim_cad = simular_cenario(PARAMS_CAD)
    figura(op('resultado_simulacao_1kg.pdf'),
           'CENARIO 1 - Simulacao Trans-meio | Drone 1 kg (modelo de Evald)',
           sim=sim_paper)
    figura(op('resultado_simulacao_10kg.pdf'),
           'CENARIO 2 - Simulacao Trans-meio | Hydrone J v1 (10 kg, CAD + handover)',
           sim=sim_cad)
    print("\n[OK] resultado_simulacao_1kg.pdf, resultado_simulacao_10kg.pdf")

    # ── CENÁRIO 3 + overlays: dependem dos logs ──
    exp, raw_all = carregar_experimento(args.logs)
    if exp is None:
        print("\n[AVISO] logs .bin não encontrados em --logs; "
              "gerados apenas os cenários 1 e 2.")
        return

    print(f"\n[Logs] taxas reais: ATT≈{exp['AR -> AGUA']['fs_att']:.0f} Hz, "
          f"IMU≈{exp['AR -> AGUA']['fs_imu']:.0f} Hz")
    for linha, (binf, tlogf) in LOGS.items():
        t_tr = exp[linha]['t_tr']
        tlp = os.path.join(args.logs, tlogf)
        if os.path.exists(tlp):
            s = sync_bin_tlog(raw_all[linha], tlp)
            print(f"  {linha:12s} travessia t_boot={t_tr:.1f}s | "
                  f"sync BIN<->tlog lag={s['lag_s']:+.2f}s (ρ={s['rho']:.2f})")

    figura(op('resultado_experimento_real.pdf'),
           'CENARIO 3 - Experimento Real | Hydrone J v1 (10 kg)',
           exp=exp)

    # alinhamento sim<->exp por correlação cruzada COM GATE DE ρ (lag-artefato
    # zerado e marcado 'sem corr.') + overlays
    def aligns_overlay(sim_d):
        out = {}
        for linha in ALVOS:
            out[linha] = {ch: align_sim_exp(sim_d[linha], exp[linha], channel=ch)
                          for ch in ('sf_up', 'roll', 'pitch')}
        return out

    al_paper = aligns_overlay(sim_paper)
    al_cad = aligns_overlay(sim_cad)

    figura(op('overlay_simulacao_1kg_vs_experimento.pdf'),
           'OVERLAY - Simulacao 1 kg (Evald) x Experimento Real',
           sim=sim_paper, exp=exp, lags=al_paper)
    figura(op('overlay_simulacao_10kg_vs_experimento.pdf'),
           'OVERLAY - Simulacao 10 kg (Hydrone J v1) x Experimento Real',
           sim=sim_cad, exp=exp, lags=al_cad)
    print("[OK] resultado_experimento_real.pdf + 2 overlays")

    # ── métricas (CSV + stdout) — só o overlay 10 kg (modelo do veículo real) ──
    rows = []
    for linha in ALVOS:
        rows += build_table(linha, exp[linha], sim_cad[linha], al_cad[linha])
    table_to_csv(rows, op('metricas_validacao.csv'))
    print_table(rows)
    print(f"\n[OK] metricas_validacao.csv")

    # ── diagnóstico de eixos CAD<->ArduPilot ──
    check_axis_alignment(raw_all, sim_cad)

    # ── CENÁRIO SUBMERSO (log_498) ──
    cenario_submerso(args.logs, op)


if __name__ == '__main__':
    main()
