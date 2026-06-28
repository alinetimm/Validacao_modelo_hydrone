"""
validation/metrics.py — Métricas quantitativas de validação
=============================================================
Para cada canal (roll, pitch, força específica vertical) e cada ensaio:

    RMSE   erro quadrático médio              [unidade do canal]
    MAE    erro absoluto médio                [unidade do canal]
    NRMSE  RMSE normalizado pela amplitude exp (range) [-]
    R²     coeficiente de determinação        [-]
    TheilU coeficiente de desigualdade de Theil (0=perfeito; <0,3 bom)  [-]
    lag    atraso sim<->exp por correlação cruzada [s]

As séries são reamostradas numa grade comum (na janela transitória) APÓS aplicar
o lag estimado — o erro reportado é o do modelo já alinhado, com o lag à parte.

Anotação de OBSERVABILIDADE por canal, para o escopo de validação do artigo:
  roll, pitch  -> observável (ATT)           => validação quantitativa
  sf_up        -> proxy de força específica  => validação estrutural (sem profundidade)
"""

import numpy as np

OBSERVABILIDADE = {
    'roll':  'observável (ATT) — quantitativa',
    'pitch': 'observável (ATT) — quantitativa',
    'sf_up': 'proxy força específica — estrutural (sem profundidade medida)',
}
UNIDADE = {'roll': '°', 'pitch': '°', 'sf_up': 'm/s²'}


def _resample_common(t_e, y_e, t_s, y_s, win=(-1.0, 5.0), fs=20.0):
    """Grade comum na janela transitória; interpola exp e sim. win em segundos
    relativo à travessia."""
    t0 = max(win[0], t_e[0], t_s[0]); t1 = min(win[1], t_e[-1], t_s[-1])
    grid = np.arange(t0, t1, 1.0 / fs)
    return grid, np.interp(grid, t_e, y_e), np.interp(grid, t_s, y_s)


def channel_metrics(t_e, y_e, t_s, y_s, lag=0.0, win=(-1.0, 9.0), fs=20.0):
    """Métricas de um canal. 'lag' (s) desloca a simulação para casar a fase
    antes de medir amplitude/forma (o lag em si é reportado à parte). Janela
    transitória ampliada p/ (-1,+9)s para conter dinâmicas que se desenvolvem
    alguns segundos após a travessia gentil."""
    grid, ye, ys = _resample_common(t_e, y_e, t_s + lag, y_s, win, fs)
    if len(grid) < 5:
        return {k: float('nan') for k in
                ['RMSE', 'MAE', 'NRMSE', 'R2', 'TheilU', 'lag', 'n']}
    err = ys - ye
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    rng = float(ye.max() - ye.min())
    nrmse = rmse / rng if rng > 1e-9 else float('nan')
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((ye - ye.mean())**2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')
    denom = np.sqrt(np.mean(ys**2)) + np.sqrt(np.mean(ye**2))
    theil = rmse / denom if denom > 1e-9 else float('nan')
    return {'RMSE': rmse, 'MAE': mae, 'NRMSE': nrmse, 'R2': r2,
            'TheilU': theil, 'lag': lag, 'n': len(grid)}


def _verdict(m, rho, aligned):
    """Veredito legível por canal, para não deixar R²=-30000 ser lido como
    'modelo razoável mas com erro'. Distingue ausência de correlação (eventos
    diferentes / input idealizado) de erro de amplitude."""
    if not np.isfinite(m.get('R2', float('nan'))):
        return 'sem dados'
    if not aligned or rho < 0.3:
        return 'sem correlacao (forma/instante divergentes)'
    if m['R2'] > 0.5 and m['TheilU'] < 0.3:
        return 'bom'
    if m['R2'] > 0:
        return 'parcial'
    return 'fraco (amplitude/fase divergem)'


def build_table(ensaio_label, exp_d, sim_d, aligns, win=(-1.0, 9.0), fs=20.0):
    """Monta as linhas de métrica de um ensaio (3 canais). 'aligns' é dict
    {canal: dict de align_sim_exp (lag_s, rho, aligned)}. Retorna lista de dicts."""
    rows = []
    canais = [('roll', exp_d['t_att'], 'roll'),
              ('pitch', exp_d['t_att'], 'pitch'),
              ('sf_up', exp_d['t_sf'], 'sf_up')]
    for nome, te, key in canais:
        ye = exp_d[key]
        ts, ys = sim_d['t'], sim_d[key]
        al = aligns.get(nome, {'lag_s': 0.0, 'rho': float('nan'), 'aligned': False})
        m = channel_metrics(te, ye, ts, ys, lag=al['lag_s'], win=win, fs=fs)
        m['rho'] = al.get('rho', float('nan'))
        m['valido'] = _verdict(m, al.get('rho', 0.0), al.get('aligned', False))
        rows.append({'ensaio': ensaio_label, 'canal': nome,
                     'unidade': UNIDADE[nome],
                     'observabilidade': OBSERVABILIDADE[nome], **m})
    return rows


def table_to_csv(rows, path):
    """Salva as métricas em CSV (importável em planilha/Taiga). Não usa pandas
    para manter dependência mínima aqui."""
    import csv
    cols = ['ensaio', 'canal', 'unidade', 'RMSE', 'MAE', 'NRMSE', 'R2',
            'TheilU', 'rho', 'lag', 'n', 'valido', 'observabilidade']
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        for r in rows:
            wr.writerow({c: (f"{r[c]:.4f}" if isinstance(r.get(c), float) else r.get(c))
                         for c in cols})


def print_table(rows):
    """Imprime a tabela de métricas formatada no stdout."""
    print(f"\n{'ensaio':14s} {'canal':6s} {'RMSE':>8s} {'MAE':>8s} "
          f"{'NRMSE':>7s} {'R²':>9s} {'TheilU':>7s} {'rho':>6s} {'lag[s]':>7s}  veredito")
    print('-' * 96)
    for r in rows:
        print(f"{r['ensaio']:14s} {r['canal']:6s} {r['RMSE']:8.3f} {r['MAE']:8.3f} "
              f"{r['NRMSE']:7.3f} {r['R2']:9.2f} {r['TheilU']:7.3f} "
              f"{r.get('rho', float('nan')):6.2f} {r['lag']:7.2f}  {r.get('valido','')}")
