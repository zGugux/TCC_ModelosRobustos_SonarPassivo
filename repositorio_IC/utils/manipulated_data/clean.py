#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/utils/manipulated_data/clean - Responsavel pela manipulação dos dados limpos"""


import torch
from torch.utils.data import TensorDataset, DataLoader
from ...constants import epsilon_list


def transform_np_2_dataLoader (x_np, y_np):
    x_fgm_tensor = torch.from_numpy(x_np)
    y_fgm_tensor = torch.from_numpy(y_np)

    dataset = TensorDataset (x_fgm_tensor, y_fgm_tensor)

    dataLoader = DataLoader(dataset, batch_size= 128)

    return dataLoader

def create_dataloaders_dictionary(type, type_contaminated, combined = False, y_combined = None):
    dataloaders = {}
    
    for epsilon in epsilon_list:
        if epsilon == 0:
            continue
        if combined == True:
            dataloaders[epsilon] = transform_np_2_dataLoader(type_contaminated[epsilon], y_combined)
        else:
            dataloaders[epsilon] = transform_np_2_dataLoader(type_contaminated[epsilon][0], type_contaminated[epsilon][1])

    return dataloaders

