import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

CSV = 'csv_out'  # ajuste para a sua pasta de CSVs
att = pd.read_csv(f'{CSV}/log_37_UnknownDate__ATT.csv')
imu = pd.read_csv(f'{CSV}/log_37_UnknownDate__IMU.csv')
imu['AccZ_inv'] = -imu['AccZ']

T0 = 207.82        # retomada do log 
T_MOTOR = 209.92   # thrusters ligam -> fim da janela passiva
T_END = 211.0
W0 = -0.3          # m/s, sink ~terminal (pós-lacuna; NÃO -2.5 de entrada)

P = dict(m=10.24966, Ixx=0.34766, Iyy=0.41660, V=7.29152e-3, BG=0.01111,
         Zw=3.64, Kp=0.05, Mq=0.06, D_agua=150.0, D2_agua=60.0, Drot_agua=0.6,
         rho_w=997.0, g=9.8066)

# CI real no instante de retomada
phi0 = np.radians(np.interp(T0, att['_timestamp'], att['Roll']))
th0 = np.radians(np.interp(T0, att['_timestamp'], att['Pitch']))
p0 = np.interp(T0, imu['_timestamp'], imu['GyrX'])
q0 = np.interp(T0, imu['_timestamp'], imu['GyrY'])
s0 = [0.0, W0, phi0, p0, th0, q0]

def torque_hipotese(t):
    """Torque de arfagem AJUSTADO (hipótese, não validação), só na janela OFF."""
    return -0.25 if T0 <= t <= T0 + 0.5 else 0.0

def eom(t, s, p, hipotese):
    z, w, phi, pr, th, q = s
    Fb = p['rho_w']*p['g']*p['V']; W = p['m']*p['g']
    F_heave = -W + Fb - (p['D_agua']*w + p['D2_agua']*abs(w)*w)
    k = p['rho_w']*p['g']*p['V']*p['BG']
    tau = torque_hipotese(t) if hipotese else 0.0
    M_roll = -k*np.sin(phi) - p['Drot_agua']*pr
    M_pitch = -k*np.sin(th) - p['Drot_agua']*q + tau
    M_RB = np.diag([p['m'], p['Ixx'], p['Iyy']])
    M_A = np.array([[0.5*p['rho_w']*p['V'], 0, 0], [0, p['Kp'], 0], [0, 0, p['Mq']]])
    acc = np.linalg.solve(M_RB + M_A, np.array([F_heave, M_roll, M_pitch]))
    return [w, acc[0], pr, acc[1], q, acc[2]]

te = np.linspace(T0, T_END, 300)
S_frozen = solve_ivp(lambda t, y: eom(t, y, P, False), (T0, T_END), s0, t_eval=te, rtol=1e-8, atol=1e-8)
S_hip = solve_ivp(lambda t, y: eom(t, y, P, True), (T0, T_END), s0, t_eval=te, rtol=1e-8, atol=1e-8)

# dados reais e máscara da janela OFF
sub = (att['_timestamp'] >= T0) & (att['_timestamp'] <= T_END)
off = (att['_timestamp'] >= T0) & (att['_timestamp'] <= T_MOTOR)
ts = att[sub]['_timestamp']; isub = (imu['_timestamp'] >= T0) & (imu['_timestamp'] <= T_END)
te_off = te <= T_MOTOR


real_pitch_off = att[off]['Pitch']
fz_pitch_off = np.degrees(S_frozen.y[4])[te_off]
hp_pitch_off = np.degrees(S_hip.y[4])[te_off]
tabela = [
    ["Pitch no fim da janela OFF (209,9 s)", f"{att[off]['Pitch'].iloc[-1]:.1f}°",
     f"{fz_pitch_off[-1]:+.1f}°", f"{hp_pitch_off[-1]:+.1f}°"],
    ["Pitch mín na janela OFF", f"{real_pitch_off.min():.1f}°",
     f"{fz_pitch_off.min():+.1f}°", f"{hp_pitch_off.min():+.1f}°"],
    ["Sentido do pitch (OFF)", "desce (nariz)", "sobe (volta eq.)", "desce (ajustado)"],
    ["Aceleração Z na janela OFF", "~1g (sem impacto)", "~1g", "~1g"],
    ["Recuperação após 209,9 s", "motores (ativo)", "n/a (passivo)", "n/a (passivo)"],
]
colunas = ["Métrica (janela OFF 207,8–209,9 s)", "Real (Log)", "Modelo sem distúrbio", "Hipótese (ajustada)"]


fig = plt.figure(figsize=(14, 15))
fig.suptitle('Transição Ar-Água — Modelo sem distúrbio vs Hipótese de Distúrbio',
             fontsize=15, fontweight='bold')

def faixas(ax):
    ax.axvspan(T0, T_MOTOR, color='#cce5ff', alpha=0.4, label='Janela OFF ')
    ax.axvspan(T_MOTOR, T_END, color='#ffe0cc', alpha=0.4, label='Motores ON (controle ativo)')
    ax.axvline(T_MOTOR, color='#cc5500', ls=':', lw=1.5)

# 1) PITCH 
ax1 = plt.subplot(5, 1, 1)
ax1.plot(ts, att[sub]['Pitch'], color='#d62728', lw=2.5, label='Pitch Real')
ax1.plot(te, np.degrees(S_frozen.y[4]), color='#1f77b4', ls='--', lw=2, label='Modelo sem distúrbio')
ax1.plot(te, np.degrees(S_hip.y[4]), color='#ff7f0e', ls='-.', lw=2.5, label='Hipótese (+τ=-0,25 N·m AJUSTADO)')
faixas(ax1); ax1.set_ylabel('Pitch [°]'); ax1.set_ylim(-13, 5)
ax1.set_title('Arfagem — na janela OFF o congelado volta ao eq.; real mergulha; hipótese aproxima (ajustada)', fontsize=10)
ax1.grid(alpha=0.4); ax1.legend(loc='lower right', fontsize=8, ncol=2)

# 2) ROLL
ax2 = plt.subplot(5, 1, 2, sharex=ax1)
ax2.plot(ts, att[sub]['Roll'], color='#1f77b4', lw=2.5, label='Roll Real')
ax2.plot(te, np.degrees(S_frozen.y[2]), color='#27db0f', ls='--', lw=2, label='Modelo sem distúrbio')
faixas(ax2); ax2.set_ylabel('Roll [°]'); ax2.set_ylim(-8, 5)
ax2.set_title('Rolagem — quase nula (sem excitação): comparação não-informativa', fontsize=10)
ax2.grid(alpha=0.4); ax2.legend(loc='lower left', fontsize=8, ncol=3)

# 3) ACEL Z 
ax3 = plt.subplot(5, 1, 3, sharex=ax1)
ax3.plot(imu[isub]['_timestamp'], imu[isub]['AccZ_inv'], color='#d62728', lw=1.5, label='Real (Log)')
ax3.axhline(9.81, color='gray', ls=':', lw=1.3, label='1g')
faixas(ax3); ax3.set_ylabel('Acel. Z [m/s²]'); ax3.set_ylim(0, 16)
pk_t = imu[isub].loc[imu[isub]['AccZ_inv'].idxmax(), '_timestamp']
ax3.annotate('pico = propulsão\n(motores ON, fora da janela)', xy=(pk_t, 12.6),
             xytext=(pk_t-1.6, 14.5), fontsize=8, color='#cc5500',
             arrowprops=dict(arrowstyle='->', color='#cc5500'))
ax3.set_title('Força vertical — ~1g na janela OFF (sem impacto); pico em ~211 s é propulsão', fontsize=10)
ax3.grid(alpha=0.4); ax3.legend(loc='upper left', fontsize=8)

# 4) YAW 
ax4 = plt.subplot(5, 1, 4, sharex=ax1)
ax4.plot(ts, att[sub]['Yaw'], color='#2ca02c', lw=2.5, label='Yaw Real (não modelado)')
faixas(ax4); ax4.set_ylabel('Yaw [°]')
ax4.set_title('Guinada — sem restauração hidrostática (omitida do modelo)', fontsize=10)
ax4.set_xlabel('Tempo do ensaio (s)', fontsize=12, fontweight='bold')
ax4.grid(alpha=0.4); ax4.legend(loc='lower left', fontsize=8)

# 5) TABELA
ax5 = plt.subplot(5, 1, 5); ax5.axis('off')
tb = ax5.table(cellText=tabela, colLabels=colunas, loc='center', cellLoc='center')
tb.scale(1, 2.3); tb.auto_set_font_size(False); tb.set_fontsize(11)
for i in range(len(colunas)):
    tb[(0, i)].set_facecolor('#40466e'); tb[(0, i)].set_text_props(color='white', weight='bold')

plt.tight_layout()
plt.savefig('transicao.pdf', dpi=200, format='pdf', bbox_inches='tight')
print("[OK] transicao.pdf")
print(f"\nPitch fim OFF: real={att[off]['Pitch'].iloc[-1]:.1f}  frozen={fz_pitch_off[-1]:+.1f}  hip={hp_pitch_off[-1]:+.1f}")
print(f"Pitch min OFF: real={real_pitch_off.min():.1f}  frozen={fz_pitch_off.min():+.1f}  hip={hp_pitch_off.min():+.1f}")
