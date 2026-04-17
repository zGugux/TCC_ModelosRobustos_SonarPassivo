#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/network - Responsavel pela criação da função de validação"""

import torch
from sklearn.metrics import balanced_accuracy_score
from ..constants import device


def validate_model(model, loss_fn, data_loader, temperature=1.0):
    
    model.eval() 

    validation_loss = 0.0
    
    # Listas para guardar todos os rótulos e previsões
    all_labels = []
    all_preds = []
            
    with torch.no_grad():
        for x_validation, y_validation in data_loader:
            x_validation, y_validation = x_validation.to(device), y_validation.to(device)

            outputs = model(x_validation)
            
            # --- LÓGICA DA DESTILAÇÃO (Mantida) ---
            # Escala os logits antes de obter a predição
            scaled_outputs = outputs / temperature
            _, predicted = torch.max(scaled_outputs, 1)

            # A perda ainda é calculada com os logits originais
            loss = loss_fn(outputs, y_validation)
            validation_loss += loss.item()
            
            # --- LÓGICA DA ACURÁCIA (Modificada) ---
            # Guarda os rótulos e previsões de CADA lote
            all_labels.append(y_validation.cpu())
            all_preds.append(predicted.cpu()) # Usa a predição escalada
        
    val_loss_value = validation_loss / len(data_loader)
    
    # Concatena todos os lotes em um único tensor
    all_labels_tensor = torch.cat(all_labels)
    all_preds_tensor = torch.cat(all_preds)
    
    # Calcula a Acurácia Balanceada UMA VEZ com todos os dados
    val_accuracy_balanced = balanced_accuracy_score(all_labels_tensor.numpy(), 
                                                all_preds_tensor.numpy())
        
    # Retorna o valor em porcentagem
    return val_loss_value, (val_accuracy_balanced * 100)