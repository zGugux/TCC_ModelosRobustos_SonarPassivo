#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/utils/logics_defenses/interactive_logic - Responsavel pela lógica da contra-medida TAI"""


from ...constants import epsilon_list, loss_fn
from ..manipulated_data.cont import create_contaminated_dataloader, create_mixed_dataloader
from  ..dictionarys import interactive_train, interactive_validation_test


def interactive_logic(
    model, optimizer, dictionary, num_epochs, inter_train, clean_data, train_times,
    use_mixed_training=False,
    contamination_percentage=1,
    **kwargs):
    """
    Treina o modelo com controles flexíveis para early stopping.

    A lógica de early stopping foi modificada para usar uma média da métrica de validação
    em dados limpos e dados contaminados (no nível de 'interactive_train').
    """

    # --- INICIALIZAÇÃO DAS VARIÁVEIS DE RETORNO ---

    contamination_steps = (num_epochs // 50) - 1
    stage_val_counter = 0
    contamination_stage = None
    contamination_stage_train = None


    for epoch in range(num_epochs):
        final_epoch = epoch
        print(f'\n--- Época [{epoch + 1}/{num_epochs}] ---')

        # --- ETAPA 1: VALIDAÇÃO LIMPA (SEMPRE ACONTECE) ---
        print('\n>>> VALIDAÇÃO LIMPA (p/ Early Stopping e Log)')
        interactive_validation_test(model, dictionary, inter_train, 0, num_epochs, epoch, loss_fn, clean_data)


        # --- ETAPA 3: GERAÇÃO DE CONTAMINAÇÃO E VALIDAÇÃO ADVERSARIAL (PARA LOG) ---
        if epoch != 0 and epoch != 150 and epoch % 50 == 0:
            stage_contamination = f'Etapa [{stage_val_counter + 1}/{contamination_steps}]'
            print(f'\n>>> GERANDO CONTAMINAÇÃO NA VALIDACAO: {stage_contamination.upper()} <<<')
            contamination_stage = create_contaminated_dataloader(model, clean_data, **kwargs)
            stage_val_counter += 1

        status = "VALIDAÇÃO CONTAMINADA (p/ Log)" if contamination_stage else "VALIDAÇÃO LIMPA (p/ Log)"

        # Este laço agora serve principalmente para registrar o desempenho em todos os epsilons
        for interactive_epsilon in epsilon_list:
            if interactive_epsilon != 0:                
                data = contamination_stage[interactive_epsilon] if contamination_stage else clean_data
                print(f'\n>>> {status} - EPSILON {interactive_epsilon}')
                interactive_validation_test(model, dictionary, inter_train, interactive_epsilon, num_epochs, epoch, loss_fn, data)

        # --- ETAPA 4: TREINAMENTO ---
        # A lógica de treino permanece a mesma
        if train_times == 1:
            if epoch < 150 or inter_train == 0:
                print(f'\n >>> TREINO LIMPO (INTERATIVO {inter_train})')
                data_loader = clean_data
            else:
                if epoch == 150:
                    print(f'\n>>> GERANDO CONTAMINAÇÃO NO TREINO: [{(epoch - 75)//50 + 1}] <<<')
                    contamination_stage_train = create_contaminated_dataloader(model, clean_data, **kwargs)
                # --- INÍCIO DA ADIÇÃO ---
                if use_mixed_training:
                    percentage_str = f"{contamination_percentage*100:.0f}% Cont. / {100-contamination_percentage*100:.0f}% Limpo"
                    print(f'\n>>> TREINO MISTO ({percentage_str})')
                  
                    mixed_data = create_mixed_dataloader(
                        clean_data=clean_data,
                        contaminated_data=contamination_stage_train,
                        contamination_percentage=contamination_percentage
                    )
                    data_loader = mixed_data[inter_train]
                else:
                    # Comportamento original
                    print(f'\n>>> TREINO 100% CONTAMINADO (Epsilon: {inter_train})')
                    data_loader = contamination_stage_train[inter_train]
                # --- FIM DA ADIÇÃO ---
                
        elif train_times == 2:
            if epoch < 150 or inter_train == 0:
                print(f'\n >>> TREINO LIMPO (INTERATIVO {inter_train})')
                data_loader = clean_data
            else:
                if epoch == 150 or epoch == 225:
                    print(f'\n>>> GERANDO CONTAMINAÇÃO NO TREINO: [{(epoch/75) -1}] <<<')
                    contamination_stage_train = create_contaminated_dataloader(model, clean_data, **kwargs)
                                 # --- INÍCIO DA ADIÇÃO (lógica idêntica à de cima) ---
                if use_mixed_training:
                    percentage_str = f"{contamination_percentage*100:.0f}% Cont. / {100-contamination_percentage*100:.0f}% Limpo"
                    print(f'\n>>> TREINO MISTO ({percentage_str})')
                  
                    mixed_data = create_mixed_dataloader(
                        clean_data=clean_data,
                        contaminated_data=contamination_stage_train,
                        contamination_percentage=contamination_percentage
                    )
                    data_loader = mixed_data[inter_train]
                else:
                    # Comportamento original
                    print(f'\n>>> TREINO 100% CONTAMINADO (Epsilon: {inter_train})')
                    data_loader = contamination_stage_train[inter_train]


        interactive_train(model, dictionary, num_epochs, epoch, inter_train, loss_fn, optimizer, data_loader)


    print("\n--- Treinamento finalizado. ---")

    return

