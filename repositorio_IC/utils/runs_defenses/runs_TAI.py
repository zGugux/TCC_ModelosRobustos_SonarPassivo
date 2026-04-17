#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/utils/runs_defenses/runs_TAI - Responsavel pelas runs e auxiliares da contra-medida TAI"""



import os
import pickle
import torch
import torch.optim as optim


from ...print_markdown import*
from ...constants import*
from ...network.network import CNN_SONAR
from ..logics_defenses.interactive_logic import*


def create_base_models_dictionary(base_model_key):
    for p in CONTAMINATION_PERCENTS:
        # 1. Define o sufixo de porcentagem (Ex: "", "_75", "_50")
        p_suffix = "" if p == 1 else f"_{int(p * 100)}"
        
        # 2. Define os nomes das variáveis globais para esta porcentagem
        nome_dict_models = f"SONAR{p_suffix}_models"
        nome_dict_opts   = f"SONAR{p_suffix}_optimizers"
        nome_base_model  = f"SONAR{p_suffix}_base_model"

        # 3. Inicializa os containers globais (Dicionários e o Modelo Base)
        globals()[nome_dict_models] = {}
        globals()[nome_dict_opts]   = {}
        globals()[nome_base_model]  = CNN_SONAR(INPUT_FEATURES_DENSE, 8).to(device)

        # Criamos variáveis locais que apontam para os globais para facilitar o código abaixo
        current_models_dict = globals()[nome_dict_models]
        current_opts_dict   = globals()[nome_dict_opts]
        base_instance       = globals()[nome_base_model]

        # 4. Configura o modelo de origem (o "base") dentro dos dicionários
        current_models_dict[base_model_key] = base_instance
        current_opts_dict[base_model_key]   = optim.Adam(
            base_instance.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )

        # 5. Loop de prefixos e sufixos para criar as réplicas
        for prefix in MODEL_PREFIXES:
            for suffix in MODEL_SUFFIXES:
                model_key = f"{prefix}{suffix}"

                # Pula se for o modelo base (ele já foi criado acima)
                if model_key == base_model_key:
                    continue

                # Cria a nova instância (réplica)
                new_model = CNN_SONAR(INPUT_FEATURES_DENSE, 8).to(device)
                
                # Carrega os pesos da instância base desta porcentagem específica
                new_model.load_state_dict(base_instance.state_dict())
                
                # Armazena nos dicionários dinâmicos
                current_models_dict[model_key] = new_model
                current_opts_dict[model_key] = optim.Adam(
                    new_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
                )

        print(f"Estrutura SONAR{p_suffix} criado e inicializado a partir de '{base_model_key}'.")



def run_training_with_checkpointing(
    models_dict,
    train_keys,
    save_path,
    output_dir,
    training_function,
    training_params
):
    """
    Executa um processo de treinamento para múltiplos modelos, utilizando um sistema de checkpointing
    para evitar re-treinamento.

    Args:
        models_dict (dict): Dicionário onde as chaves são identificadores de treino (ex: 0.1, 0.5)
                            e os valores são tuplas contendo (modelo, otimizador).
                            Ex: {0.1: (model_01, optimizer_01)}
        train_keys (list): Lista de chaves do 'models_dict' para iterar e treinar.
        output_dir (str): O nome da pasta base para salvar os checkpoints de resultados (.pkl) e modelos (.pth).
        training_function (function): A função que executa o treinamento real (no seu caso, 'complete_interactive_train').
                                      Esta função deve retornar 'stopping_epoch' e 'best_epoch'.
        training_params (dict): Um dicionário contendo todos os outros parâmetros necessários
                                para a 'training_function'.

    Returns:
        dict: Um dicionário contendo os resultados de todos os treinamentos concluídos.
    """

    percent = training_params.get('contamination_percentage') * 100
    # Dicionário principal para armazenar todos os resultados
    final_results = {}


    # Cria a pasta de output se ela não existir
    caminho_final = os.path.join(save_path, output_dir)
    os.makedirs(caminho_final, exist_ok=True)

    # Loop principal sobre as chaves de treinamento (ex: 0.1, 0.5, 0.9)
    for train_key in train_keys:
        
        # Define os nomes dos arquivos de checkpoint
        results_checkpoint_path = os.path.join(caminho_final, f"result_{output_dir}_{train_key}.pkl")
        model_checkpoint_path = os.path.join(caminho_final, f"model_{output_dir}_{train_key}.pth")

        # VERIFICAÇÃO: O checkpoint de resultados já existe?
        if os.path.exists(results_checkpoint_path):
            print(f"✔ Checkpoint encontrado para train_key={train_key}. Carregando de '{results_checkpoint_path}'...")
            with open(results_checkpoint_path, 'rb') as f:
                final_results[train_key] = pickle.load(f)
            continue # Pula para a próxima iteração

        # SE NÃO EXISTIR: Prossiga com o treinamento
        print(f"🚀 Nenhum checkpoint para train_key={train_key}. Iniciando treinamento...")

        print(f"Chave que estamos procurando: {train_key} | Tipo: {type(train_key)}")
        print(f"Chaves que existem no dicionário: {models_dict.keys()}")
        
        # Pega o modelo e o otimizador correspondentes a esta chave
        model, optimizer = models_dict[train_key]

        final_results[train_key] = {}

        # O loop interno sobre os valores de epsilon
        for epsilon in epsilon_list:
            
            # Inicializa a estrutura para o epsilon atual
            final_results[train_key][epsilon] = {}
            for data_type in types_datas:
                final_results[train_key][epsilon][data_type] = {
                    'accuracy': [], 'loss': [], 'mean_accuracy': [], 'mean_loss': []
                }
            final_results[train_key][epsilon]['test'] = {
                'accuracy': [], 'loss': [], 'mean_accuracy': [], 'mean_loss': [], 'predictions': []
            }
        
        # O dicionário 'final_results' é passado para a função de treinamento,
        # que será responsável por preenchê-lo com os dados.
        
        print_markdown(f'### Iniciando Treinamento para o Modelo: {train_key} com {percent}% de Contaminação')

        training_function(
            model=model,
            optimizer=optimizer,
            dictionary=final_results, # Passando o dicionário principal
            inter_train=train_key, # A chave da iteração atual
            **training_params # Desempacota os outros parâmetros de treino
        )

        # SALVAMENTO: Salva os resultados e o modelo após o treino
        print(f"Treinamento para train_key={train_key} concluído. Salvando resultados em '{results_checkpoint_path}'...")
        with open(results_checkpoint_path, 'wb') as f:
            pickle.dump(final_results[train_key], f)

        print(f"Salvando o estado do modelo em '{model_checkpoint_path}'...")
        torch.save(model.state_dict(), model_checkpoint_path)

    print("\n✅ Processo de treinamento e carregamento concluído!")
    print("Chaves do dicionário final:", list(final_results.keys()))
    
    return final_results



def runs_TAI(**kwargs):
    # 1. Pega os parâmetros
    train_times = kwargs.get('train_times')
    p = kwargs.get('contamination_percentage') # Pega apenas o percentual atual
    
    p_suffix = "" if p == 1 else f"_{int(p * 100)}"
    nome_dict_model = f'SONAR{p_suffix}_{train_times}x_models_dict'
    source_models = f'SONAR{p_suffix}_models'
    source_opts = f'SONAR{p_suffix}_optimizers'

    # 2. Puxa os dicionários originais direto da memória global do Notebook
    dict_modelos = globals().get(source_models, {})
    dict_otimizadores = globals().get(source_opts, {})

    base_name = f'interactive_{train_times}x' # Ex: 'interactive_2x'
    
    # 3. CONSTRUÇÃO DO DICIONÁRIO USANDO ZIP DAS CONSTANTES GLOBAIS
    novo_models_dict = {}
    
    # zip() une epsilon_list e MODEL_SUFFIXES par a par na ordem exata
    for eps, suffix in zip(epsilon_list, MODEL_SUFFIXES):
        chave = f"{base_name}{suffix}" # Ex: 'interactive_2x_001'
        
        # Se a chave existir no dicionário original, nós a salvamos com a chave numérica
        if chave in dict_modelos and chave in dict_otimizadores:
            novo_models_dict[eps] = (dict_modelos[chave], dict_otimizadores[chave])
        else:
            print(f"⚠️ Atenção: A chave '{chave}' não foi encontrada em {source_models}.")

    # Salva o novo dicionário montado na memória
    globals()[nome_dict_model] = novo_models_dict

    # 4. Diretórios e variáveis de saída
    current_out_dir = f'SONAR{p_suffix}_{train_times}x_interactive'
    var_name_results = f'SONAR{p_suffix}_{train_times}x_interactive_results'

    print(f"Iniciando processo para: {current_out_dir}")

    # 5. Executar o treinamento
    results = run_training_with_checkpointing(
        models_dict=globals()[nome_dict_model], 
        train_keys=epsilon_list,
        save_path=kwargs.get('save_path'), 
        output_dir=current_out_dir,
        training_function=interactive_logic,
        training_params=kwargs 
    )
    
    globals()[var_name_results] = results