#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/network - Responsavel pela criação da função de treino"""

from ..constants import device

def train_model(model, optimizer, loss_fn, data_loader, temperature=1.0):
    """
    Função de treinamento que aplica um fator de temperatura aos logits.
    
    Args:
        model (nn.Module): O modelo a ser treinado.
        optimizer (torch.optim.Optimizer): O otimizador.
        loss_fn: A função de perda (ex: nn.CrossEntropyLoss).
        data_loader (DataLoader): O DataLoader para os dados de treino.
        temperature (float): O fator de temperatura (T_treino). 
                             O padrão é 1.0 (treinamento convencional).
    """
    model.train() 

    train_loss = 0.0
    train_accuracy = 0.0
    
    # Adicionado para garantir que a temperatura seja um valor válido
    if temperature <= 0:
        raise ValueError("A temperatura deve ser um número positivo.")

    for x_train, y_train in data_loader:
        x_train, y_train = x_train.to(device), y_train.to(device)
        
        optimizer.zero_grad()
        outputs = model(x_train)
        
        # === ALTERAÇÃO PRINCIPAL AQUI ===
        # Divide os logits pela temperatura antes de calcular a perda.
        # [cite_start]Isso "suaviza" a distribuição de probabilidade, conforme proposto no artigo[cite: 149, 152].
        if temperature == 1.0:
            loss = loss_fn(outputs, y_train)
        else:
            scaled_outputs = outputs / temperature
            loss = loss_fn(scaled_outputs, y_train)
        
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        # A acurácia é calculada com os logits originais, pois a escala
        # não muda qual é o maior valor (o argmax é o mesmo).
        train_accuracy += (outputs.argmax(1) == y_train).sum().item()
    
    train_loss_value = train_loss / len(data_loader)
    train_accuracy_value = (100 * train_accuracy / len(data_loader.dataset))
    return train_loss_value, train_accuracy_value