#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#



import os
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.lines as mlines

from ...constants import*


def pareto_DFT(dictionary, train_temps, validation_ratios,
                             x_subtitle='Limpa', y_subtitle='Contaminada',
                             x_interval=(0, 10), y_interval=(0, 10),
                             x_label='Eixo X', y_label='Eixo Y', 
                             plot_type='mean', annotate_epsilon=False,
                             filter_epsilon=None, 
                             save_filename=None):
    """
    Plota os resultados das temperaturas em uma grade horizontal (1xN).
    Versão silenciosa (sem impressões de valores no console).
    """

    if not train_temps:
        return

    n_temps = len(train_temps)
    ncols = n_temps
    nrows = 1
    figsize = (ncols * 7, nrows * 9) 

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True)
    
    if n_temps == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    available_markers = ['o', 's', '^', 'D', 'v', 'P', '*', 'X']
    marker_map = {ratio: available_markers[i % len(available_markers)] for i, ratio in enumerate(validation_ratios)}

    predefined_color_map = {
        0.01: 'lightpink', 0.05: 'yellow', 0.1: 'green',
        0.2: 'purple', 0.5: 'blue', 0.9: 'red'
    }
    
    all_epsilons = sorted(list(set(e for tt in dictionary for r in dictionary[tt] for e in dictionary[tt][r].keys() if e != 0)))
    
    color_map = {
        epsilon: predefined_color_map.get(epsilon, 'grey') 
        for epsilon in all_epsilons
    }
    
    is_clean_vs_clean = (x_subtitle == 'Limpa' and y_subtitle == 'Limpa')

    for i, temp_train in enumerate(train_temps):
        ax = axes[i]
        
        results_for_train_temp = dictionary.get(temp_train, {})

        if is_clean_vs_clean:
            for ratio in validation_ratios:
                if not results_for_train_temp.get(ratio) or 0 not in results_for_train_temp[ratio]:
                    continue
                
                dados_limpos = results_for_train_temp[ratio][0].get("val", {}).get('accuracy', [])
                x_values = dados_limpos[x_interval[0]:x_interval[1]]
                y_values = dados_limpos[y_interval[0]:y_interval[1]]

                if not x_values or not y_values: continue

                if plot_type == 'mean':
                    idx = np.argmax([x + y for x, y in zip(x_values, y_values)])
                    x_point, y_point = x_values[idx], y_values[idx]
                else:
                    x_point, y_point = np.median(x_values), np.median(y_values)

                marker = marker_map.get(ratio, 'x')
                ax.scatter(x_point, y_point, marker=marker, c='blue', s=150, alpha=0.9, edgecolors='black', zorder=2)

        else:
            for epsilon in all_epsilons:
                points_for_this_epsilon = []
                
                for ratio in validation_ratios:
                    temp_val = temp_train * ratio 
                    
                    if not results_for_train_temp.get(ratio) or not results_for_train_temp[ratio].get(epsilon):
                        continue
                    
                    dados_limpos = results_for_train_temp.get(ratio, {}).get(0, {}).get("val", {}).get('accuracy', [])
                    x_data_source = dados_limpos if x_subtitle == 'Limpa' else results_for_train_temp[ratio][epsilon]["val"]['accuracy']
                    y_data_source = dados_limpos if y_subtitle == 'Limpa' else results_for_train_temp[ratio][epsilon]["val"]['accuracy']

                    x_values = x_data_source[x_interval[0]:x_interval[1]]
                    y_values = y_data_source[y_interval[0]:y_interval[1]]
                    if not x_values or not y_values: continue

                    if plot_type == 'mean':
                        idx = np.argmax([x + y for x, y in zip(x_values, y_values)])
                        x_point, y_point = x_values[idx], y_values[idx]
                    else:
                        x_point, y_point = np.median(x_values), np.median(y_values)
                    
                    points_for_this_epsilon.append({
                        'x': x_point, 'y': y_point, 'ratio': ratio, 'temp_val': temp_val, 'epsilon': epsilon
                    })
                
                if points_for_this_epsilon:
                    points_for_this_epsilon.sort(key=lambda p: p['temp_val'])
                    x_coords = [p['x'] for p in points_for_this_epsilon]
                    y_coords = [p['y'] for p in points_for_this_epsilon]
                    
                    ax.plot(x_coords, y_coords, color=color_map.get(epsilon, 'grey'), linestyle='--', marker='None', zorder=1)

                    for point in points_for_this_epsilon:
                        marker = marker_map.get(point['ratio'], 'x')
                        ax.scatter(point['x'], point['y'], marker=marker, c=[color_map.get(epsilon, 'grey')],
                                   s=150, alpha=0.9, edgecolors='black', zorder=2)
                        if annotate_epsilon:
                            ax.annotate(f'ε={epsilon}', (point['x'], point['y']),
                                        textcoords="offset points", xytext=(0, -22), ha='center', fontsize=9)
        
        # --- APLICAÇÃO DOS TEXTOS DINÂMICOS ---
        ax.set_xlabel(x_label, fontsize=12)
        
        if i == 0:
            ax.set_ylabel(y_label, fontsize=12)
            
        ax.set_title(f'Temperatura de Treino = {temp_train}', fontsize=14, weight='bold')
        ax.grid(True, linestyle='--', alpha=0.6)

    final_xlims = axes[0].get_xlim()
    final_ylims = axes[0].get_ylim()
    
    global_min = min(final_xlims[0], final_ylims[0])
    global_max = max(final_xlims[1], final_ylims[1])

    for ax in axes:
        ax.plot([global_min, global_max], [global_min, global_max], 
                color='red', linestyle='-', alpha=0.5, zorder=0, label='y=x (Ideal)')
        ax.set_xlim(global_min, global_max)
        ax.set_ylim(global_min, global_max)
        ax.tick_params(axis='x', labelbottom=True)
        ax.tick_params(axis='y', labelleft=True)
    
    legend_handles_ratios = []
    for ratio in validation_ratios:
        label = f'Razão = {ratio:.2f}'
        legend_handles_ratios.append(
            mlines.Line2D([], [], markerfacecolor='white', markeredgecolor='black', markeredgewidth=1.5, marker=marker_map[ratio], linestyle='None',
                          markersize=10, label=label)
        )

    legend_handles_epsilons = []
    if not is_clean_vs_clean and all_epsilons:
        legend_handles_epsilons = [mlines.Line2D([], [], color=color_map[e], marker='s', linestyle='None',
                                                 markersize=10, label=f'Epsilon={e}') for e in all_epsilons]

    leg1 = fig.legend(handles=legend_handles_ratios, title="Razões", 
                      loc='lower center', bbox_to_anchor=(0.5, 0.08), 
                      fontsize='medium', ncol=len(legend_handles_ratios))

    if legend_handles_epsilons:
        leg2 = fig.legend(handles=legend_handles_epsilons, title="Força de Ataque", 
                          loc='lower center', bbox_to_anchor=(0.5, 0.01), 
                          fontsize='medium', ncol=len(legend_handles_epsilons))
    
    plt.tight_layout(rect=[0, 0.15, 1, 0.90]) 

    if save_filename:
        try:
            fig.savefig(save_filename, format='eps', bbox_inches='tight', dpi=300)
        except Exception as e:
            pass # Falha silenciosa para manter o terminal limpo

    plt.show()




def all_plots_DFT(caminho_dos_dados, dictionary):
    """
    Função universal para gerar e salvar todos os 6 gráficos de Pareto da defesa DFT.
    Lê o caminho de origem (ex: RUNS/DFT/...) e espelha o salvamento em (PLOTS/DFT/...).
    """
    # 1. Mapeamento do diretório de saída
    pasta_relativa = os.path.relpath(caminho_dos_dados, start='./RUNS')
    diretorio_plots = os.path.join('.', 'PLOTS', pasta_relativa)
    
    os.makedirs(diretorio_plots, exist_ok=True)
    print(f"\n🎨 Iniciando a geração de gráficos DFT. Serão salvos em: {diretorio_plots}")
    
    # Helper para organizar o salvamento
    def salvar_em(nome):
        return os.path.join(diretorio_plots, nome)

    # Suas listas de temperaturas
    train_temps_list = [1, 100]
    train_temps_list1 = [10, 50] 

    # ---------------------------------------------------------
    # 1. Gráficos: Após Defesa 1
    # ---------------------------------------------------------
    pareto_DFT(
         dictionary=dictionary, 
         train_temps=train_temps_list, validation_ratios=temperatures_ratio,
         x_subtitle='Contaminada', y_subtitle='Contaminada',
         x_interval=(50, 75), y_interval=(150, 175), 
         x_label='Desempenho Após Primeiro Ataque',
         y_label='Desempenho Após Primeira Mudança na Temperatura de Teste',
         plot_type='mean', annotate_epsilon=False, filter_epsilon=0.5,
         save_filename=salvar_em('apos_def1.eps')
    )

    pareto_DFT(
         dictionary=dictionary, 
         train_temps=train_temps_list1, validation_ratios=temperatures_ratio,
         x_subtitle='Contaminada', y_subtitle='Contaminada',
         x_interval=(50, 75), y_interval=(150, 175), 
         x_label='Desempenho Após Primeiro Ataque',
         y_label='Desempenho Após Primeira Mudança na Temperatura de Teste',
         plot_type='mean', annotate_epsilon=False, filter_epsilon=0.5,
         save_filename=salvar_em('apos_def1_AP.eps')
    )

    # ---------------------------------------------------------
    # 2. Gráficos: Temperatura de Treino
    # ---------------------------------------------------------
    pareto_DFT(
         dictionary=dictionary, 
         train_temps=train_temps_list, validation_ratios=temperatures_ratio,
         x_subtitle='Contaminada', y_subtitle='Contaminada',
         x_interval=(150, 175), y_interval=(175, 200), 
         x_label='Desempenho Após Primeira Mudança na Temperatura de Teste',
         y_label='Desempenho Após Temperatura de Treino Fixa = 1',
         plot_type='mean', annotate_epsilon=False, filter_epsilon=0.5,
         save_filename=salvar_em('Ttreino.eps')
    )

    pareto_DFT(
         dictionary=dictionary, 
         train_temps=train_temps_list1, validation_ratios=temperatures_ratio,
         x_subtitle='Contaminada', y_subtitle='Contaminada',
         x_interval=(150, 175), y_interval=(175, 200), 
         x_label='Desempenho Após Primeira Mudança na Temperatura de Teste',
         y_label='Desempenho Após Temperatura de Treino Fixa = 1',
         plot_type='mean', annotate_epsilon=False, filter_epsilon=0.5,
         save_filename=salvar_em('Ttreino_AP.eps')
    )

    # ---------------------------------------------------------
    # 3. Gráficos: Temperatura de Teste
    # ---------------------------------------------------------
    pareto_DFT(
         dictionary=dictionary, 
         train_temps=train_temps_list, validation_ratios=temperatures_ratio,
         x_subtitle='Contaminada', y_subtitle='Contaminada',
         x_interval=(150, 175), y_interval=(225, 250), 
         x_label='Desempenho Após Primeira Mudança na Temperatura de Teste',
         y_label='Desempenho Após Temperatura de Teste Fixa = 1',
         plot_type='mean', annotate_epsilon=False, filter_epsilon=0.5,
         save_filename=salvar_em('Tteste.eps')
    )

    pareto_DFT(
         dictionary=dictionary, 
         train_temps=train_temps_list1, validation_ratios=temperatures_ratio,
         x_subtitle='Contaminada', y_subtitle='Contaminada',
         x_interval=(150, 175), y_interval=(225, 250), 
         x_label='Desempenho Após Primeira Mudança na Temperatura de Teste',
         y_label='Desempenho Após Temperatura de Teste Fixa = 1',
         plot_type='mean', annotate_epsilon=False, filter_epsilon=0.5,
         save_filename=salvar_em('Tteste_AP.eps')
    )
    
    print("✅ Todos os gráficos da Defesa DFT gerados com sucesso!\n")