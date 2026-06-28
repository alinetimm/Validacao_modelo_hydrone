import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

CSV = 'csv_out' 
att = pd.read_csv(f'{CSV}/log_37_UnknownDate__ATT.csv')
imu = pd.read_csv(f'{CSV}/log_37_UnknownDate__IMU.csv')
rcou = pd.read_csv(f'{CSV}/log_37_UnknownDate__RCOU.csv')
imu['AccZ_inv'] = -imu['AccZ']
rcou['PWM_thr'] = rcou[[f'C{i}' for i in range(1, 9)]].mean(axis=1)

# eventos verificados (s)
GAP = (194.32, 207.82)     # lacuna de log (13,5 s) — entrada na água aqui dentro
T_RETOMA = 207.82          # dados voltam
T_ONSET = 209.92           # motores saem de 1000 µs
T_MIXER = 210.42           # canais diferenciados (controle ativo)
T_PITCHMIN = 210.02        # fundo do pitch
T_ACCPK = 211.10           # pico de aceleração (evento de propulsão)

def break_gap(t, y):
    """Insere NaN dentro da lacuna para a linha não atravessar o vazio."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    out_t, out_y = [], []
    for i in range(len(t)):
        out_t.append(t[i]); out_y.append(y[i])
        if i < len(t) - 1 and t[i] < GAP[0] <= t[i+1]:
            out_t.append((GAP[0]+GAP[1])/2); out_y.append(np.nan)
    return np.array(out_t), np.array(out_y)

def shade(ax, win, first):
    """Sombreia as fases físicas dentro da janela [win]."""
    a, b = win
    bands = [
        (180, GAP[0], "#ffff00", 'Aéreo / transportado'),
        (GAP[0], GAP[1], '#dddddd', 'LACUNA DE LOG (13,5 s)'),
        (T_RETOMA, T_ONSET, "#90c6ff", 'Submerso, motores OFF'),
        (T_ONSET, 220, '#ffe0cc', 'Motores ON / controle ativo'),
    ]
    for x0, x1, c, lab in bands:
        xs, xe = max(x0, a), min(x1, b)
        if xe > xs:
            ax.axvspan(xs, xe, color=c, alpha=0.5 if 'LACUNA' in lab else 0.35,
                       hatch='//' if 'LACUNA' in lab else None,
                       label=(lab if first else ""))

def events(ax, win, ymin, ymax):
    a, b = win
    evs = [(T_ONSET, 'motores ON', '#cc5500'), (T_MIXER, 'mixer ativo', '#cc5500'),
           (T_PITCHMIN, 'pitch fundo', '#444'), (T_ACCPK, 'pico acel (propulsão)', '#cc0000')]
    for t, lab, c in evs:
        if a <= t <= b:
            ax.axvline(t, color=c, ls=':', lw=1.2, alpha=0.7)

def painel(win, fname, titulo):
    a, b = win
    fig, axs = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    fig.suptitle(titulo, fontsize=15, fontweight='bold')

    # 1) Thrusters subaquáticos 
    t, y = break_gap(rcou['_timestamp'], rcou['PWM_thr'])
    axs[0].plot(t, y, color='black', lw=1.4)
    axs[0].axhline(1000, color='gray', ls='--', lw=1)
    axs[0].set_ylabel('PWM [µs]')
    axs[0].set_title('Thrusters subaquáticos (C1–C8, Pixhawk da água) — 1000 µs no ar, ativam submerso', fontsize=10)
    shade(axs[0], win, True); events(axs[0], win, *axs[0].get_ylim())
    axs[0].legend(loc='center left', fontsize=8, ncol=2)

    # 2) Força específica 
    t, y = break_gap(imu['_timestamp'], imu['AccZ_inv'])
    axs[1].plot(t, y, color='#ff7f0e', lw=1)
    axs[1].axhline(9.81, color='red', ls=':', lw=1.3, label='1g (9,81)')
    axs[1].set_ylabel('Acel. Z [m/s²]')
    axs[1].set_title('Força vertical específica — fica ~1g; pico de 12,6 m/s² (1,28g) coincide com motores ON', fontsize=10)
    shade(axs[1], win, False); events(axs[1], win, *axs[1].get_ylim())
    if a <= T_ACCPK <= b:
        axs[1].annotate('pico 12,6 m/s²\n(propulsão, não splash)', xy=(T_ACCPK, 12.6),
                        xytext=(T_ACCPK-1.2, 16), fontsize=8, color='#cc0000',
                        arrowprops=dict(arrowstyle='->', color='#cc0000'))
    axs[1].set_ylim(-2, 22); axs[1].legend(loc='upper left', fontsize=8)

    # 3) Roll e Pitch
    for col, c, lab in [('Roll', '#1f77b4', 'Roll'), ('Pitch', '#d62728', 'Pitch')]:
        t, y = break_gap(att['_timestamp'], att[col])
        axs[2].plot(t, y, color=c, lw=1.5, label=lab)
    axs[2].axhline(0, color='gray', ls='--', lw=1)
    axs[2].set_ylabel('Ângulo [°]')
    axs[2].set_title('Atitude lateral/longitudinal — dive do pitch (−5→−11°) é submerso, motores OFF', fontsize=10)
    shade(axs[2], win, False); events(axs[2], win, *axs[2].get_ylim())
    aw = att[(att['_timestamp'] >= a) & (att['_timestamp'] <= b)]
    lo = min(aw['Roll'].min(), aw['Pitch'].min()); hi = max(aw['Roll'].max(), aw['Pitch'].max())
    m = max(2, 0.1*(hi-lo)); axs[2].set_ylim(lo-m, hi+m)
    axs[2].legend(loc='lower left', fontsize=8)

    # 4) Yaw
    t, y = break_gap(att['_timestamp'], att['Yaw'])
    axs[3].plot(t, y, color='#2ca02c', lw=1.5, label='Yaw')
    axs[3].set_ylabel('Yaw [°]')
    axs[3].set_title('Dinâmica direcional (yaw) — sem restauração hidrostática', fontsize=10)
    shade(axs[3], win, False); events(axs[3], win, *axs[3].get_ylim())
    m = max(3, 0.1*(aw['Yaw'].max()-aw['Yaw'].min())); axs[3].set_ylim(aw['Yaw'].min()-m, aw['Yaw'].max()+m)
    axs[3].set_xlabel('Tempo do ensaio [s]', fontsize=12, fontweight='bold')
    axs[3].legend(loc='lower left', fontsize=8)

    for ax in axs:
        ax.grid(True, alpha=0.3); ax.set_xlim(a, b)
    plt.tight_layout()
    plt.savefig(fname, dpi=200, format='pdf', bbox_inches='tight'); plt.close(fig)
    print(f"[OK] {fname}")

painel((205, 213), 'Dados do Experimento_zoom.pdf',
       'Dados do Experimento (zoom 205–213 s): Transição e Eventos Reais')
painel((180, 220), 'Dados do Experimento_panorama.pdf',
       'Dados do Experimento (panorama 180–220 s): Voo, Lacuna e Submersão')
