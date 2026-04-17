#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/utils/runs_defenses/runs_DFT - Responsavel pelas runs e auxiliares da contra-medida DFT"""


from ...network.network import CNN_SONAR
import torch.optim as optim
from ...constants import INPUT_FEATURES_DENSE, LEARNING_RATE, device, temperatures_ratio, temp_train_list
from ..logics_defenses.distilled_logic import*

def create_models_and_optimizers():
    """Cria dicionários contendo instâncias independentes de modelos e otimizadores."""
    models_dict = {}
    optimizers_dict = {}

    print("Criando dicionários de modelos e otimizadores...")

    for key in temp_train_list:
        print(f"  Instanciando modelo e otimizador para a chave: {key}")
        
        # Cria uma NOVA instância do modelo para esta chave (ex: temperatura)
        model = CNN_SONAR(input_features=INPUT_FEATURES_DENSE, num_classes=8).to(device)
        
        # Cria um NOVO otimizador associado a ESTE modelo específico
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        
        # Armazena nos dicionários
        models_dict[key] = model
        optimizers_dict[key] = optimizer

    print("\n✅ Dicionários criados com sucesso!")
    return models_dict, optimizers_dict


def runs_DFT(**kwargs):
    d_models = kwargs.get('distillated_models')
    d_opt = kwargs.get('distillated_optimizers')
    d_dict = kwargs.get('distillated_dictionary')

    for ratio in temperatures_ratio:
        real_temp = int(ratio * 100)
        d_models[real_temp], d_dict = distillation_logic(model = d_models[real_temp],
                                                         atacked_model=d_models[real_temp],
                                                         optimizer=d_opt[real_temp],
                                                         dictionary=d_dict,
                                                         temp_train=real_temp,
                                                         validation_ratios=temperatures_ratio,
                                                         **kwargs)