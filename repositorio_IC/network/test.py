#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/network - Responsavel pela criação da função de teste"""


import torch
from sklearn.metrics import balanced_accuracy_score
from ..constants import device

def test_model(model, data_loader_infected, temperature=1.0, predictions=False):

    model.eval() 

    # A lógica de 'running_adv_acc' foi removida
    # Nova lógica: Coletar todos os rótulos e predições
    all_labels_list = []
    all_preds_list = []

    with torch.no_grad():
        for x_test, y_test in data_loader_infected:
            x_test, y_test = x_test.to(device), y_test.to(device)
            
            # --- LÓGICA DA DESTILAÇÃO (Mantida) ---
            # 1. Obtém os logits do modelo
            logits = model(x_test)
            # 2. Escala os logits com a temperatura de defesa
            scaled_logits = logits / temperature
            # 3. Faz a predição com base nos logits escalados
            _, output_fgm = scaled_logits.max(1)
            
            # --- LÓGICA DA ACURÁCIA (Modificada) ---
            # Salva os rótulos e predições de todos os lotes
            all_labels_list.extend(y_test.cpu().numpy())
            all_preds_list.extend(output_fgm.cpu().numpy()) # Usa a predição escalada

    # A Acurácia Balanceada é calculada UMA VEZ no final
    test_accuracy_balanced = balanced_accuracy_score(all_labels_list, all_preds_list) * 100

    # Como 'running_adv_acc' não existe mais, 'test_error_value' (o std)
    # não é aplicável. Retornamos 0.0 para manter o formato.
    test_error_value = 0.0 
    test_accuracy = test_accuracy_balanced

    if not predictions:
        return test_error_value, test_accuracy
    else:
        # Retorna (erro, acurácia, predições)
        return test_error_value, test_accuracy, all_preds_list