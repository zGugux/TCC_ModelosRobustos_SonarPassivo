#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/utils/logics_defenses/distilled_logic - Responsavel pela lógica da contra-medida DFT"""


import os
import pickle
import torch
from ...print_markdown import*
from ...constants import device, epsilon_list, loss_fn
from ..manipulated_data.cont import create_contaminated_dataloader
from ..dictionarys import distilled_train, distilled_validation_test



def distillation_logic(model, atacked_model, optimizer, num_epochs, dictionary, temp_train, 
                                  validation_ratios, **kwargs):
    
    save_path = kwargs.get('save_path')
    clean_data = kwargs.get('clean_data')



    # --- ETAPA 1: VERIFICAR SE O MODELO JÁ FOI TREINADO ---
    os.makedirs(save_path, exist_ok=True)
    model_filename = f"model_base_{temp_train}.pth"
    dict_filename = f"training_dict_temperature_{temp_train}.pkl"


    model_path = os.path.join(save_path, model_filename)
    dict_path = os.path.join(save_path, dict_filename)


    # Se os arquivos já existem, apenas carregue-os e retorne
    if os.path.exists(model_path) and os.path.exists(dict_path):
        print_markdown(f'### Arquivos para T_treino={temp_train} já existem. Carregando do disco...')
        
        # Carrega o checkpoint do modelo
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        model.to(device)
        
        # Carrega o dicionário de resultados
        with open(dict_path, 'rb') as f:
            # 1. Carrega o dicionário do arquivo para uma variável temporária
            loaded_dict = pickle.load(f)


        # 2. MESCLA o dicionário carregado (loaded_dict) no dicionário
        #    que já estava na memória (o 'dictionary' passado como argumento)
        dictionary.update(loaded_dict)

            
        print_markdown("👍 Modelo carregado e dicionário MESCLADO com sucesso.")
        # Agora retorna o dicionário completo e mesclado
        return model, dictionary

    temp_val_list_proportional = [temp_train * ratio for ratio in validation_ratios]


    # Saída: [5.0, 2.5, 0.5, 0.05]
    # --- ETAPA 2: SE NÃO EXISTIR, INICIE O TREINAMENTO ---
    print_markdown(f'Arquivos não encontrados. Iniciando novo treinamento para T_treino: {temp_train}')
    print_markdown(f'Temperaturas de Validação a serem testadas: {temp_val_list_proportional}')
    
    model = model.to(device)


    temp_val_list = sorted(list(set(temp_val_list_proportional + [1])))

    print_markdown(f'### Temperatura de Treino: {temp_train}')
    print_markdown(f'### Temperaturas de Validação Finais: {temp_val_list}')


    

    if temp_train not in dictionary:
        dictionary[temp_train] = {}

    for temp_val in validation_ratios:
        if temp_val not in dictionary[temp_train]:
            dictionary[temp_train][temp_val] = {}
            for epsilon in epsilon_list:
                dictionary[temp_train][temp_val][epsilon] = {
                    'train': {'loss': [], 'accuracy': []},
                    'val': {'loss': [], 'accuracy': []},
                    'test': {'loss': [], 'accuracy': []}
                }

    contamination_steps = (num_epochs // 50) - 1
    stage_val_counter = 0
    contamination_data = None

    use_temp_val = temp_train

    # --- LOOP DE TREINAMENTO (CÓDIGO ORIGINAL) ---
    for epoch in range(num_epochs):
        print(f'\n--- Época [{epoch + 1}/{num_epochs}] ---')

        # GERAÇÃO DE CONTAMINAÇÕES
        if epoch != 0 and epoch != 150 and epoch % 50 == 0:
            stage_contamination = f'Etapa [{stage_val_counter + 1}/{contamination_steps}]'
            print(f'\n>>> GERANDO NOVAS CONTAMINAÇÕES: {stage_contamination.upper()} <<<')
            contamination_data = create_contaminated_dataloader(atacked_model, clean_data, temp_val_list=temp_val_list, **kwargs)
            stage_val_counter += 1

        # Lógica condicional de cálculo e registro
        if epoch < 150:
            print(f'>>> Modo de Validação (Época < 150): Calculando com T={use_temp_val} e propagando os resultados.')
            print(f'\n>>> VALIDAÇÃO LIMPA (ε=0) PARA T={use_temp_val}')
            # VALIDAÇÃO LIMPA (ε=0)
            distilled_validation_test(model, dictionary, temp_train, 1, use_temp_val, 0, num_epochs, epoch, loss_fn, clean_data)
            
            # Propagação dos resultados limpos
            last_val_loss = dictionary[temp_train][1][0]['val']['loss'][-1]
            last_val_acc = dictionary[temp_train][1][0]['val']['accuracy'][-1]
            last_test_loss = dictionary[temp_train][1][0]['test']['loss'][-1]
            last_test_acc = dictionary[temp_train][1][0]['test']['accuracy'][-1]
            for temp_val in validation_ratios:
                if temp_val != 1:
                    dictionary[temp_train][temp_val][0]['val']['loss'].append(last_val_loss)
                    dictionary[temp_train][temp_val][0]['val']['accuracy'].append(last_val_acc)
                    dictionary[temp_train][temp_val][0]['test']['loss'].append(last_test_loss)
                    dictionary[temp_train][temp_val][0]['test']['accuracy'].append(last_test_acc)

            # VALIDAÇÃO CONTAMINADA (com lógica de status)
            for epsilon in epsilon_list:
                if epsilon > 0:
                    if contamination_data is None:
                        status = f"VALIDAÇÃO LIMPA (pré-contaminação) ε={epsilon}"
                        data_to_use = clean_data
                    else:
                        status = f"VALIDAÇÃO CONTAMINADA ε={epsilon}"
                        data_to_use = contamination_data[epsilon][use_temp_val]
                    print(f'\n>>> {status}')

                    distilled_validation_test(model, dictionary, temp_train, 1, use_temp_val, epsilon, num_epochs, epoch, loss_fn, data_to_use)

                    # Propagação dos resultados contaminados
                    last_val_loss = dictionary[temp_train][1][epsilon]['val']['loss'][-1]
                    last_val_acc = dictionary[temp_train][1][epsilon]['val']['accuracy'][-1]
                    last_test_loss = dictionary[temp_train][1][epsilon]['test']['loss'][-1]
                    last_test_acc = dictionary[temp_train][1][epsilon]['test']['accuracy'][-1]
                    for temp_val in validation_ratios:
                        if temp_val != 1:
                            dictionary[temp_train][temp_val][epsilon]['val']['loss'].append(last_val_loss)
                            dictionary[temp_train][temp_val][epsilon]['val']['accuracy'].append(last_val_acc)
                            dictionary[temp_train][temp_val][epsilon]['test']['loss'].append(last_test_loss)
                            dictionary[temp_train][temp_val][epsilon]['test']['accuracy'].append(last_test_acc)

        elif 150 <= epoch < 225:
            # --- MODO NORMAL (Época >= 150) ---
            print(f'>>> Modo de Validação (Época >= 150): Calculando individualmente para cada temperatura.')
            print('\n>>> VALIDAÇÃO LIMPA (ε=0) PARA MÚLTIPLAS TEMPERATURAS')
            for ratio in validation_ratios:
                # 3. Calcule o temp_val correspondente para a avaliação
                temp_val = temp_train * ratio

                # Validação limpa (epsilon = 0)
                # Passamos 'ratio' para ser a chave e 'temp_val' para a avaliação
                distilled_validation_test(model, dictionary, temp_train, ratio, temp_val, 0, num_epochs, epoch, loss_fn, clean_data)
                
                # Validação contaminada (com lógica de status)
                for epsilon in epsilon_list:
                    if epsilon > 0:
                        if contamination_data is None:
                            status = f"VALIDAÇÃO LIMPA (pré-contaminação) ε={epsilon}"
                            data_to_use = clean_data
                        else:
                            status = f"VALIDAÇÃO CONTAMINADA ε={epsilon}"
                            # A chave aqui ainda é temp_val, pois os dados foram gerados com base nela
                            data_to_use = contamination_data[epsilon][temp_val]
                        print(f'\n>>> {status}')

                        distilled_validation_test(model, dictionary, temp_train, ratio, temp_val, epsilon, num_epochs, epoch, loss_fn, data_to_use)

        else:
            print(f'>>> Modo de Validação (Época > 225): Calculando com T=1 e propagando os resultados.')
            print(f'\n>>> VALIDAÇÃO LIMPA (ε=0) PARA T=1')
            # VALIDAÇÃO LIMPA (ε=0)
            distilled_validation_test(model, dictionary, temp_train, 1, 1, 0, num_epochs, epoch, loss_fn, clean_data)

            # Propagação dos resultados limpos
            last_val_loss = dictionary[temp_train][1][0]['val']['loss'][-1]
            last_val_acc = dictionary[temp_train][1][0]['val']['accuracy'][-1]
            last_test_loss = dictionary[temp_train][1][0]['test']['loss'][-1]
            last_test_acc = dictionary[temp_train][1][0]['test']['accuracy'][-1]
            for temp_val in validation_ratios:
                if temp_val != 1:
                    dictionary[temp_train][temp_val][0]['val']['loss'].append(last_val_loss)
                    dictionary[temp_train][temp_val][0]['val']['accuracy'].append(last_val_acc)
                    dictionary[temp_train][temp_val][0]['test']['loss'].append(last_test_loss)
                    dictionary[temp_train][temp_val][0]['test']['accuracy'].append(last_test_acc)

            # VALIDAÇÃO CONTAMINADA (com lógica de status)
            for epsilon in epsilon_list:
                if epsilon > 0:
                    if contamination_data is None:
                        status = f"VALIDAÇÃO LIMPA (pré-contaminação) ε={epsilon}"
                        data_to_use = clean_data
                    else:
                        status = f"VALIDAÇÃO CONTAMINADA ε={epsilon}"
                        data_to_use = contamination_data[epsilon][1]
                    print(f'\n>>> {status}')

                    distilled_validation_test(model, dictionary, temp_train, 1, 1, epsilon, num_epochs, epoch, loss_fn, data_to_use)

                    # Propagação dos resultados contaminados
                    last_val_loss = dictionary[temp_train][1][epsilon]['val']['loss'][-1]
                    last_val_acc = dictionary[temp_train][1][epsilon]['val']['accuracy'][-1]
                    last_test_loss = dictionary[temp_train][1][epsilon]['test']['loss'][-1]
                    last_test_acc = dictionary[temp_train][1][epsilon]['test']['accuracy'][-1]
                    for temp_val in validation_ratios:
                        if temp_val != 1:
                            dictionary[temp_train][temp_val][epsilon]['val']['loss'].append(last_val_loss)
                            dictionary[temp_train][temp_val][epsilon]['val']['accuracy'].append(last_val_acc)
                            dictionary[temp_train][temp_val][epsilon]['test']['loss'].append(last_test_loss)
                            dictionary[temp_train][temp_val][epsilon]['test']['accuracy'].append(last_test_acc)


        if temp_train != 1 and epoch == 175:
            current_temp_train = 1
            print(f'Temperatura : {temp_train}, Alterada para {current_temp_train}')
        else:
            current_temp_train = temp_train

        distilled_train(model, dictionary, num_epochs, epoch, temp_train, current_temp_train, 1, loss_fn, optimizer, clean_data)

    print("\n--- Finalizado ---")

    # --- ETAPA 3: SALVAMENTO AO FINAL DO TREINO ---
    print("\n>>> Salvando modelo e dicionário...")
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'temperature': temp_train,
        'epochs': num_epochs,
        'final_epoch': epoch
    }, model_path)

    with open(dict_path, 'wb') as f:
        pickle.dump(dictionary, f)

    
    print(f"✅ Modelo salvo em: {model_path}")
    print(f"✅ Dicionário salvo em: {dict_path}")

    
    return model, dictionary