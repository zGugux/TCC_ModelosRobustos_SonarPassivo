#
#  TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/data/create_data - Responsavel pela criação dados"""


#
#  TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/data/create_data - Responsavel pela criação dados"""




import torch
from torch.utils.data import Dataset, DataLoader
from easydict import EasyDict

class SonarDataset(Dataset):

    def __init__(self, data_samples, labels, transform=None):
        self.transform = transform
        self.data_samples = data_samples
        self.labels = labels

    def __len__(self):
        return len(self.data_samples)

    def __getitem__(self, idx):
        sample = self.data_samples[idx]
        label = self.labels[idx]

        if self.transform:
            sample = self.transform(sample)
        
        # Mantém a sua lógica original do unsqueeze para a Conv1d
        return sample.unsqueeze(0), label


def load_sonar(data_dir='DATASET', batch_size=128, seed=42):
    """
    Função orquestradora atualizada.
    Ela lê o arquivo .pt preparado pelo script gerador e faz a divisão em Treino/Validação/Teste.
    """
    # Aponta diretamente para o arquivo gerado
    caminho_arquivo = f"{data_dir}/sonar_pronto.pt"
    
    try:
        # Carrega o dicionário com os tensores já processados
        dados_salvos = torch.load(caminho_arquivo)
    except FileNotFoundError:
        raise FileNotFoundError(f"Arquivo não encontrado em {caminho_arquivo}! Rode o script gerar_dataset.py primeiro.")

    transform = None

    # Instancia o novo Dataset passando as listas que estavam dentro do .pt
    full_dataset = SonarDataset(
        data_samples=dados_salvos['data_samples'], 
        labels=dados_salvos['labels'],
        transform=transform
    )

    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    val_size = int(0.10 * total_size)
    test_size = total_size - train_size - val_size
    
    print(f"Dividindo {total_size} amostras em: Treino={train_size}, Validação={val_size}, Teste={test_size}")

    train_set, val_set, test_set = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return EasyDict(train=train_loader, test=test_loader, validation=validation_loader)