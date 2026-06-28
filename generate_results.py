
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 11, 'axes.titlesize': 12,
    'axes.labelsize': 11, 'legend.fontsize': 9, 'figure.titlesize': 15,
    'axes.grid': True, 'grid.color': '#dee2e6', 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
})
COR_SIM = '#1864ab'
COR_EXP = '#e8590c'
COR_EVT = '#c92a2a'

LINHAS = ['AR -> AGUA', 'AGUA -> AR']
COLUNAS = [('sf_up', 'Forca especifica vertical  [m/s2]', (-40, 40)),
           ('roll', 'Roll  [graus]', (-25, 25)),
           ('pitch', 'Pitch [graus]', (-25, 25))]
XLIM = (-6, 10)


def _eixo_x(d, chave):
    """Eixo de tempo correto por canal (sf_up no tempo do IMU; roll/pitch na ATT
    para experimento; para simulação tudo compartilha 't')."""
    if 't_sf' in d and chave == 'sf_up':
        return d['t_sf']
    if 't_att' in d and chave in ('roll', 'pitch'):
        return d['t_att']
    return d['t']


def _lag_text(item):
    """Texto honesto de alinhamento a partir de um float (lag) ou de um dict de
    align_sim_exp ({lag_s, rho, aligned})."""
    if isinstance(item, dict):
        if not item.get('aligned', False):
            return f"sem corr. (ρ={item.get('rho', float('nan')):.2f})", 0.0
        return f"lag={item['lag_s']:+.2f}s (ρ={item.get('rho', float('nan')):.2f})", item['lag_s']
    return (f"lag={item:+.2f}s" if abs(item) > 1e-3 else ''), float(item)


def figura(nome_arquivo, titulo, sim=None, exp=None, lags=None):
    """Desenha a figura 2x3. sim/exp são dicts já detrendados (process_data).
    lags: dict {linha: {canal: float|align_dict}}. Quando o alinhamento não é
    significativo (ρ baixo / lag no teto), a curva simulada NÃO é deslocada e o
    painel marca 'sem corr.' — o lag-artefato deixa de enganar."""
    lags = lags or {}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    fig.suptitle(titulo, fontweight='bold')
    for r, linha in enumerate(LINHAS):
        s = sim[linha] if (sim and linha in sim) else None
        e = exp[linha] if (exp and linha in exp) else None
        lg = lags.get(linha, {}) if isinstance(lags.get(linha, {}), dict) else {}
        for c, (chave, rotulo, ylim) in enumerate(COLUNAS):
            ax = axes[r, c]
            if e is not None:
                ax.plot(_eixo_x(e, chave), e[chave], color=COR_EXP, lw=1.4,
                        ls='-', label='Experimento (real)')
            if s is not None:
                txt, lag = _lag_text(lg.get(chave, 0.0))
                ax.plot(s['t'] + lag, s[chave], color=COR_SIM, lw=2.4, ls='--',
                        label='Simulacao (modelo)')
                if e is not None and txt:
                    ax.text(0.02, 0.04, txt, transform=ax.transAxes,
                            fontsize=8, color=COR_SIM)
            ax.axvline(0, color=COR_EVT, ls=':', lw=1.4, label='Travessia (t=0)')
            ax.set_xlim(*XLIM); ax.set_ylim(*ylim)
            ax.set_xlabel('Tempo relativo a travessia [s]')
            if c == 0:
                ax.set_ylabel(linha, fontweight='bold')
            ax.set_title(rotulo, fontsize=10)
            if r == 0 and c == 2:
                h, l = ax.get_legend_handles_labels()
                ax.legend(h, l, loc='upper right', framealpha=0.9)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(nome_arquivo, bbox_inches='tight')
    plt.close(fig)
    return nome_arquivo


def figura_submerso(nome_arquivo, titulo, exp_sub, sim_sub=None):
    """Figura do regime SUBMERSO (natação, log_498): 1x3 (roll, pitch, força
    específica). O experimento é o sinal real submerso; a simulação, se dada, é
    a RESPOSTA LIVRE do modelo (mesma classe de modo, excitação diferente) —
    comparação ESTRUTURAL/modal, não ponto-a-ponto."""
    cols = [('roll', 'Roll  [graus]'), ('pitch', 'Pitch [graus]'),
            ('sf_up', 'Forca especifica vertical  [m/s2]')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle(titulo, fontweight='bold')
    for ax, (chave, rotulo) in zip(axes, cols):
        tx = exp_sub['t_sf'] if chave == 'sf_up' else exp_sub['t_att']
        ax.plot(tx, exp_sub[chave], color=COR_EXP, lw=1.2, label='Experimento (real)')
        if sim_sub is not None and chave in sim_sub:
            ax.plot(sim_sub['t'], sim_sub[chave], color=COR_SIM, lw=2.0, ls='--',
                    label='Modelo (resposta livre)')
        ax.set_xlabel('Tempo na janela submersa [s]')
        ax.set_title(rotulo, fontsize=10)
        ax.legend(loc='upper right', framealpha=0.9)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(nome_arquivo, bbox_inches='tight')
    plt.close(fig)
    return nome_arquivo
