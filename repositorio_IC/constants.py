#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Constantes usadas ao Longo do Trabalho"""

import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

INPUT_FEATURES_DENSE = 128 * 121

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-5

loss_fn = nn.CrossEntropyLoss(reduction="mean")

epsilon_list = [0, 0.01, 0.05, 0.1, 0.2, 0.5, 0.9]

types_datas = ['train', 'val', 'test']



base_model_key = 'interactive'

CONTAMINATION_PERCENTS = [1, 0.75, 0.5, 0.25, 0.1, 0.01]

MODEL_PREFIXES = ['interactive', 'interactive_2x']

MODEL_SUFFIXES = ['', '_001', '_005', '_01', '_02', '_05', '_09']



temp_train_list = [0.01, 0.1, 1, 10, 50, 100]

temperatures_ratio = [1, 0.5, 0.1, 0.01]

