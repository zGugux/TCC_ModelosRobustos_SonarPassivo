#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#


import os
import pickle
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mticker

from ...constants import*


def pareto_TAI(ax, lista_de_resultados, lista_de_rotulos, train_key, plot_title, 
                      x_type, y_type, x_interval, y_interval, 
                      x_label, y_label, x_limit, y_limit,
                      plot_type='mean', annotate_epsilon=False, show_ylabel=True):
    """
    Plota os resultados de um único grid (Eixo).
    """
    # --- Validações ---
    valid_subtitles = ['Limpa', 'Contaminada']
    if x_type not in valid_subtitles or y_type not in valid_subtitles:
        print(f"Erro: x_type e y_type devem ser 'Limpa' ou 'Contaminada'.")
        return
    if len(lista_de_resultados) != len(lista_de_rotulos):
        print(f"Erro: O número de resultados não corresponde ao de rótulos.")
        return

    # --- Preparação Visual ---
    markers = ['o', 's', '^', 'D', 'v', 'P', '*', 'X']
    epsilon_list = sorted([e for res in lista_de_resultados for e in res.get(train_key, {}).keys()])
    epsilons_contaminados = sorted(list(set([e for e in epsilon_list if e != 0])))

    mapa_cor_epsilon_fixo = {
        0.01: 'lightpink', 0.05: 'yellow', 0.1: 'green',
        0.2: 'purple', 0.5: 'blue', 0.9: 'red'
    }
    
    mapa_cor_epsilon = {
        epsilon: mapa_cor_epsilon_fixo.get(epsilon, 'black') 
        for epsilon in epsilons_contaminados
    }

    # --- Loops e Plotagem ---
    for i_modelo, final_results in enumerate(lista_de_resultados):
        marker_atual = markers[i_modelo % len(markers)]
        nome_modelo_atual = lista_de_rotulos[i_modelo]

        if train_key not in final_results:
             continue
        
        dados_limpos = final_results[train_key].get(0, {}).get("val", {}).get('accuracy', [])
        
        if ('Limpa' in [x_type, y_type] and not dados_limpos):
            continue

        pontos_info_do_modelo = []

        # Caso especial: Plot "Limpa vs Limpa"
        if x_type == 'Limpa' and y_type == 'Limpa':
            x_values = dados_limpos[x_interval[0]:x_interval[1]]
            y_values = dados_limpos[y_interval[0]:y_interval[1]]
            if not x_values: continue

            if plot_type == 'mean':
                idx = np.argmax([x + y for x, y in zip(x_values, y_values)])
                x_point, y_point = x_values[idx], y_values[idx]
            else:
                x_point, y_point = np.median(x_values), np.median(y_values)
            
            pontos_info_do_modelo.append({'x': x_point, 'y': y_point, 'epsilon': 0}) 
        
        else:
            # Caso Padrão
            for epsilon in epsilons_contaminados:
                if epsilon not in final_results[train_key]:
                    continue
                
                x_data_source = dados_limpos if x_type == 'Limpa' else final_results[train_key][epsilon]["val"]['accuracy']
                y_data_source = dados_limpos if y_type == 'Limpa' else final_results[train_key][epsilon]["val"]['accuracy']
                
                x_values = x_data_source[x_interval[0]:x_interval[1]]
                y_values = y_data_source[y_interval[0]:y_interval[1]]
                if not x_values or not y_values: continue
                
                if plot_type == 'mean':
                    idx = np.argmax([x + y for x, y in zip(x_values, y_values)])
                    x_point, y_point = x_values[idx], y_values[idx]
                else:
                    x_point, y_point = np.median(x_values), np.median(y_values)
                
                pontos_info_do_modelo.append({'x': x_point, 'y': y_point, 'epsilon': epsilon})

        if pontos_info_do_modelo:
            x_coords = [p['x'] for p in pontos_info_do_modelo]
            y_coords = [p['y'] for p in pontos_info_do_modelo]

            if not (x_type == 'Limpa' and y_type == 'Limpa'):
                ax.plot(x_coords, y_coords, color='grey', linestyle='--', marker='None', zorder=1) 

            for ponto in pontos_info_do_modelo:
                if x_type == 'Limpa' and y_type == 'Limpa':
                    cor_ponto = 'grey'
                else:
                    cor_ponto = mapa_cor_epsilon.get(ponto['epsilon'], 'black') 

                ax.scatter(ponto['x'], ponto['y'], marker=marker_atual, c=[cor_ponto], 
                           s=150, alpha=0.9, edgecolors='black', zorder=2)
                
                if annotate_epsilon:
                    ax.annotate(f'ε={ponto["epsilon"]}', (ponto['x'], ponto['y']),
                                textcoords="offset points", xytext=(0, -20),
                                ha='center', fontsize=9)

    # --- Configurações Finais do Eixo ---
    ax.plot([y_limit[0], y_limit[1]], [y_limit[0], y_limit[1]], 
            color='red', linestyle='-', label='y=x (Ideal)', alpha=0.7, zorder=0)

    # Usa os limites dinâmicos passados como parâmetro
    ax.set_xlim(*x_limit)
    ax.set_ylim(*y_limit)
    
    ax.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax.set_xlabel(x_label, fontsize=10)
    
    if show_ylabel:
        ax.set_ylabel(y_label, fontsize=10)
    
    ax.set_title(plot_title, fontsize=12) 
    ax.grid(True, linestyle='--', alpha=0.6)



def all_paretos_TAI(lista_de_resultados, lista_de_rotulos, epsilons_para_plotar, 
                        x_type, y_type, x_interval, y_interval, x_label, y_label, 
                        x_limit, y_limit, nome_arquivo):
    """
    Cria a figura, organiza os subplots, gera as legendas globais e salva o arquivo.
    """
    num_plots = len(epsilons_para_plotar)
    ncols = num_plots
    nrows = 1

    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 9 * nrows), sharey=True) 

    if nrows > 1 or ncols > 1:
        axes = axes.flatten()
    else:
        axes = np.ravel(axes)

    # --- Plotagem nos Subplots ---
    for i, interactive_train_key in enumerate(epsilons_para_plotar):
        ax_atual = axes[i]
        show_ylabel_ax = (i == 0)

        pareto_TAI(
            ax=ax_atual,
            lista_de_resultados=lista_de_resultados, 
            lista_de_rotulos=lista_de_rotulos,
            train_key=interactive_train_key, 
            plot_title=f"Força de Defesa = {interactive_train_key}", 
            x_type=x_type,
            y_type=y_type,
            x_interval=x_interval,
            y_interval=y_interval,
            x_label=x_label,          
            y_label=y_label,          
            x_limit=x_limit,          
            y_limit=y_limit,          
            plot_type='median',
            annotate_epsilon=False,
            show_ylabel=show_ylabel_ax 
        )
        
        ax_atual.tick_params(axis='y', labelleft=True)

    # --- Limpeza de eixos extras ---
    for j in range(num_plots, len(axes)):
        axes[j].axis('off')

    # --- Legendas ---
    markers = ['o', 's', '^', 'D', 'v', 'P', '*', 'X']
    legend_modelos = [mlines.Line2D([], [],markerfacecolor='white', markeredgecolor='black', markeredgewidth=1.5, marker=markers[i % len(markers)], 
                                    linestyle='None', markersize=10, label=nome_modelo) 
                      for i, nome_modelo in enumerate(lista_de_rotulos)]

    mapa_cor_epsilon_legenda = {
        0.01: 'lightpink', 0.05: 'yellow', 0.1: 'green',
        0.2:  'purple', 0.5: 'blue', 0.9: 'red'
    }
    legend_epsilons = [mlines.Line2D([], [], color=cor, marker='s', 
                                     linestyle='None', markersize=10, label=f'Epsilon {epsilon}') 
                       for epsilon, cor in mapa_cor_epsilon_legenda.items()
                       if epsilon in [0.01, 0.05, 0.1, 0.2, 0.5, 0.9]]

    leg1 = fig.legend(handles=legend_modelos, title="Proporção de Contaminação", 
                      loc='lower center', bbox_to_anchor=(0.5, 0.08),
                      fontsize='medium', ncol=len(legend_modelos))

    leg2 = fig.legend(handles=legend_epsilons, title="Força de Ataque", 
                      loc='lower center', bbox_to_anchor=(0.5, 0.01), 
                      fontsize='medium', ncol=len(legend_epsilons))

    fig.add_artist(leg1)
    plt.tight_layout(rect=[0, 0.15, 1, 0.90]) 

    # --- Salvar e Mostrar ---
    plt.savefig(nome_arquivo, format='eps', dpi=300, bbox_inches='tight')
    plt.show()




def all_plots_TAI(caminho_dos_dados):
    """
    Lê os dados de RUNS/... e salva os gráficos em PLOTS/... replicando a estrutura.
    """
    # 1. Mapeamento do diretório de saída
    # Se caminho_dos_dados for './RUNS/TAI/TESTE', 
    # a pasta_relativa será 'TAI/TESTE'
    pasta_relativa = os.path.relpath(caminho_dos_dados, start='./RUNS')
    diretorio_plots = os.path.join('.', 'PLOTS', pasta_relativa)
    
    os.makedirs(diretorio_plots, exist_ok=True)
    print(f"📊 Gráficos serão salvos em: {diretorio_plots}")

    lista_de_rotulos = ["100%", "75%", "50%", "25%", "10%", "1%"]
    lista_de_resultados = []

    # 2. Carrega todos os dados do disco (idêntico ao anterior)
    for p in CONTAMINATION_PERCENTS:
        p_suffix = "" if p == 1 else f"_{int(p * 100)}"
        pasta_modelo = f"SONAR{p_suffix}_2x_interactive"
        dicionario_deste_percentual = {}
        
        for eps in epsilon_list:
            nome_arquivo = f"result_SONAR{p_suffix}_2x_interactive_{eps}.pkl"
            caminho_completo = os.path.join(caminho_dos_dados, pasta_modelo, nome_arquivo)
            
            if os.path.exists(caminho_completo):
                with open(caminho_completo, 'rb') as f:
                    dicionario_deste_percentual[eps] = pickle.load(f)
            else:
                print(f"⚠️ Arquivo não encontrado: {caminho_completo}")
                
        lista_de_resultados.append(dicionario_deste_percentual)

    if not any(d for d in lista_de_resultados if d):
        print("❌ Erro: Nenhum dado foi carregado.")
        return

    # Helper para organizar o salvamento
    def salvar_em(nome):
        return os.path.join(diretorio_plots, nome)

    # 3. Geração dos Gráficos (com nomes únicos para evitar sobrescrita)
    config_comum = {
        'lista_de_resultados': lista_de_resultados,
        'lista_de_rotulos': lista_de_rotulos,
        'epsilons_para_plotar': [0.1, 0.5, 0.9],
        'x_limit': (0, 100),
        'y_limit': (0, 100)
    }

    all_paretos_TAI(**config_comum,
        x_type='Limpa', y_type='Limpa',
        x_interval=(101, 126), y_interval=(151, 176),
        x_label='Desempenho sem Defesa', y_label='Desempenho Após Defesa 1',
        nome_arquivo=salvar_em("limpa_vs_def1.eps")
    )

    all_paretos_TAI(**config_comum,
        x_type='Limpa', y_type='Limpa',
        x_interval=(101, 126), y_interval=(226, 251),
        x_label='Desempenho sem Defesa', y_label='Desempenho Após Defesa 2',
        nome_arquivo=salvar_em("limpa_vs_def2.eps")
    )

    all_paretos_TAI(**config_comum,
        x_type='Contaminada', y_type='Contaminada',
        x_interval=(101, 126), y_interval=(151, 176),
        x_label='Desempenho Antes Defesa 1', y_label='Desempenho Após Defesa 1',
        nome_arquivo=salvar_em("antes_def1_vs_apos_def1.eps")
    )

    all_paretos_TAI(**config_comum,
        x_type='Contaminada', y_type='Contaminada',
        x_interval=(151, 175), y_interval=(226, 251),
        x_label='Desempenho Após Defesa 1', y_label='Desempenho Após Defesa 2',
        nome_arquivo=salvar_em("apos_def1_vs_apos_def2.eps")
    )