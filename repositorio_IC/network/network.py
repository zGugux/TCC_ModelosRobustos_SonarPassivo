#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/network - Responsavel pela criação da rede neural"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelWithTemperature(nn.Module):
    """
    Invólucro que pega um modelo existente e aplica um fator de
    temperatura à sua saída (logits) no método forward.
    """
    def __init__(self, model, temperature=1.0):
        super(ModelWithTemperature, self).__init__()
        if temperature <= 0:
            raise ValueError("A temperatura deve ser um número positivo.")
        self.model = model
        self.temperature = temperature

    def forward(self, x):
        # Pega os logits do modelo original
        logits = self.model(x)
        # Retorna os logits escalados pela temperatura
        return logits / self.temperature
    


class CNN_SONAR(nn.Module):
    def __init__(self, input_features, num_classes):
        super(CNN_SONAR, self).__init__()
        
        # Sua arquitetura original permanece a mesma
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=128, kernel_size=71),
            nn.ReLU(), # Adicionado ReLU conforme tabelas do paper
            nn.MaxPool1d(kernel_size=4),
            nn.Dropout(p=0.5)
        )

        self.flatten = nn.Flatten()
        # O paper usa duas camadas densas, mas seguindo a sua estrutura:
        self.dense_layer = nn.Linear(in_features=input_features, out_features=75)
        self.output_layer = nn.Linear(in_features=75, out_features=num_classes)

    def forward(self, x):
        """
        Este é o forward pass padrão, usado para o TREINAMENTO.
        Ele retorna os logits brutos, que é o esperado pela função de custo nn.CrossEntropyLoss.
        """
        x = self.conv_block(x)
        x = self.flatten(x)
        # É comum ter uma ativação ReLU após as camadas densas, exceto a última
        x = F.relu(self.dense_layer(x)) 
        x = self.output_layer(x)
        
        return x

    def forward_with_defense(self, x, temperature=1.0):
        """
        Este é o forward pass modificado, usado para INFERÊNCIA/TESTE com a defesa.
        Ele aplica a temperatura aos logits antes da função softmax.
        """
        # 1. Obtém os logits brutos do forward pass normal
        logits = self.forward(x)
        
        # 2. Aplica o fator de temperatura
        # A temperatura "suaviza" a saída do softmax [cite: 149]
        scaled_logits = logits / temperature
        
        # 3. Retorna as probabilidades finais após o softmax
        return F.softmax(scaled_logits, dim=1)