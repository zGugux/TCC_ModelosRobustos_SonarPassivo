#
# TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/utils/manipulated_data/cont - Responsavel pela criação e manipulação dos dados contaminados"""


import torch
import numpy as np
import random
from torch.utils.data import TensorDataset, DataLoader,  Subset, ConcatDataset

from easydict import EasyDict
from cleverhans.torch.attacks.fast_gradient_method import fast_gradient_method
from cleverhans.torch.attacks.projected_gradient_descent import projected_gradient_descent

from ...constants import device, epsilon_list
from ...network.network import ModelWithTemperature


def contaminator(
    model, 
    dataloader, 
    epsilon, 
    attack_type,      # 'fgsm' ou 'pgd'
    defense_type,     # 'TAI' (modelo puro) ou 'DFT' (com temperatura)
    pgd_iter=None, 
    eps_iter=None,    # se eps_iter == 'VAR' ele vai fazer epsilon/10
    rand_init=True, 
    return_tensor=False,
    temperature=1.0,  # Usado apenas se defense_type == 'DFT'
    **kwargs
):
    """
    Função unificada para gerar dados adversariais.
    - TAI: Usa o modelo original (Traditional Adversarial Instruction/Input).
    - DFT: Usa o modelo com Temperature Scaling (Defensive Fine-Tuning/Temperature).
    """
    
    # Configuração inicial do epsilon iterativo
    if eps_iter == 'VAR':
        eps_iter = epsilon / 10
        
    # 1. Preparação do Dispositivo e Modo de Avaliação
    model.to(device)
    model.eval()

    # --- LÓGICA DE SELEÇÃO DE DEFESA ---
    # Aqui decidimos qual "versão" do modelo os ataques vão tentar enganar
    if defense_type.upper() == "DFT":
        # Assume que ModelWithTemperature está definido no escopo
        target_model = ModelWithTemperature(model, temperature)
    elif defense_type.upper() == "TAI":
        target_model = model
    else:
        raise ValueError("O parâmetro 'defense_type' deve ser 'TAI' ou 'DFT'.")

    x_contamined_list = []
    y_contamined_list = []

    # 2. Iteração sobre os dados
    for data, target in dataloader:
        data, target = data.to(device), target.to(device)

        # 3. Aplicação do Ataque usando o 'target_model' definido acima
        if attack_type.lower() == "fgsm":
            x_contamined = fast_gradient_method(
                model_fn=target_model, 
                x=data, 
                eps=epsilon, 
                norm=np.inf
            )
            
        elif attack_type.lower() == "pgd":
            x_contamined = projected_gradient_descent(
                model_fn=target_model,
                x=data,
                eps=epsilon,
                eps_iter=eps_iter,
                nb_iter=pgd_iter,
                rand_init=rand_init,
                norm=np.inf
            )
        else:
            raise ValueError("O parâmetro 'attack_type' deve ser 'fgsm' ou 'pgd'.")

        # 4. Ajuste de Limites (Clamping) e armazenamento
        x_contamined = torch.clamp(x_contamined, 0, 1)
        x_contamined_list.append(x_contamined)
        y_contamined_list.append(target)

    # 5. Concatenação e Formatação de Saída
    x_contamined_tensor = torch.cat(x_contamined_list)
    y_contamined_tensor = torch.cat(y_contamined_list)

    if return_tensor:
        return x_contamined_tensor, y_contamined_tensor
    
    return (x_contamined_tensor.detach().cpu().numpy(), 
            y_contamined_tensor.detach().cpu().numpy())


def generate_contaminated_dictionary(model, dataloader, defense_type, temp_val_list=None, **kwargs):
    """
    Gera um dicionário de dados contaminados baseado no tipo de defesa.
    
    Estrutura de retorno:
    - Se TAI: {epsilon: (x, y)}
    - Se DFT: {epsilon: {temp: (x, y)}}
    """
    # 1. Inicialização do dicionário (usa epsilon_list global ou passado via kwargs)
    epsilons = [e for e in epsilon_list if e > 0]
    contaminated_data = {}

    print(f"Iniciando geração de contaminados [Modo: {defense_type}]")

    for epsilon in epsilons:
        print(f"  Processando ε = {epsilon}...")

        if defense_type.upper() == "TAI":
            # Lógica simples: uma chamada por epsilon
            x_cont, y_cont = contaminator(
                model=model, 
                dataloader=dataloader, 
                epsilon=epsilon,
                defense_type="TAI",
                **kwargs
            )
            contaminated_data[epsilon] = (x_cont, y_cont)

        elif defense_type.upper() == "DFT":
            # Lógica aninhada: uma chamada para cada temperatura dentro de cada epsilon
            if temp_val_list is None:
                raise ValueError("Para o modo 'DFT', você deve fornecer a lista 'temp_val_list'.")
            
            contaminated_data[epsilon] = {} # Cria o sub-dicionário para as temperaturas
            
            for temp in temp_val_list:
                print(f"    -> Contaminando para Defesa T = {temp}")
                x_cont, y_cont = contaminator(
                    model=model, 
                    dataloader=dataloader, 
                    epsilon=epsilon,
                    defense_type="DFT",
                    temperature=temp,
                    **kwargs
                )
                contaminated_data[epsilon][temp] = (x_cont, y_cont)
        
        else:
            raise ValueError("defense_type deve ser 'TAI' ou 'DFT'.")

    return contaminated_data



# --- FUNÇÃO AUXILIAR ---
def create_dataloader_from_data(contaminated_tuple, batch_size=128):
    """Cria um DataLoader a partir de uma tupla (x_contamined, y_contamined)."""
    if contaminated_tuple is None:
        return None
        
    x_cont, y_cont = contaminated_tuple
    
    # Converte de volta para tensor se estiver em numpy
    if isinstance(x_cont, np.ndarray):
        x_cont = torch.from_numpy(x_cont).float()
    if isinstance(y_cont, np.ndarray):
        y_cont = torch.from_numpy(y_cont).long()
        
    dataset = TensorDataset(x_cont, y_cont)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)

# --- FUNÇÃO PRINCIPAL ---
def create_contaminated_dataloader(
    model, 
    data, 
    defense_type,  
    temp_val_list=None, 
    batch_size=128, 
    **kwargs
):
    """
    Orquestra a contaminação de todos os splits (treino, teste, validação) 
    e os empacota em DataLoaders, respeitando o tipo de defesa (TAI ou DFT).
    """
    tipo_ataque = kwargs.get('attack_type', 'Desconhecido')
    print(f"\n🚀 Gerando dados contaminados | Ataque: {tipo_ataque.upper()} | Defesa: {defense_type.upper()}")

    # 1. Função interna para não repetir código ao gerar os dicionários
    def process_split(split_name, split_data):
        if split_data is None:
            return None
        print(f"\n--- Processando split: {split_name.upper()} ---")
        return generate_contaminated_dictionary(
            model=model, 
            dataloader=split_data, 
            defense_type=defense_type,
            temp_val_list=temp_val_list,
            **kwargs
        )

    # Coleta os dados de forma segura (se 'train' não existir no modo DFT, retorna None)
    train_dict = process_split('train', getattr(data, 'train', None))
    val_dict   = process_split('validation', getattr(data, 'validation', None))
    test_dict  = process_split('test', getattr(data, 'test', None))

    # 2. Inicializa o dicionário final
    data_all_sets = {}
    epsilons_validos = [e for e in epsilon_list if e > 0]

    # 3. Empacotamento baseado no tipo de defesa
    if defense_type.upper() == "TAI":
        for eps in epsilons_validos:
            data_all_sets[eps] = EasyDict({
                'train': create_dataloader_from_data(train_dict[eps] if train_dict else None, batch_size),
                'validation': create_dataloader_from_data(val_dict[eps] if val_dict else None, batch_size),
                'test': create_dataloader_from_data(test_dict[eps] if test_dict else None, batch_size)
            })

    elif defense_type.upper() == "DFT":
        if temp_val_list is None:
            raise ValueError("Para o modo 'DFT', a 'temp_val_list' é obrigatória.")
            
        for eps in epsilons_validos:
            data_all_sets[eps] = {} # Cria o sub-dicionário para as temperaturas
            
            for temp in temp_val_list:
                data_all_sets[eps][temp] = EasyDict({
                    'train': create_dataloader_from_data(train_dict[eps][temp] if train_dict else None, batch_size),
                    'validation': create_dataloader_from_data(val_dict[eps][temp] if val_dict else None, batch_size),
                    'test': create_dataloader_from_data(test_dict[eps][temp] if test_dict else None, batch_size)
                })
    else:
        raise ValueError("O parâmetro 'defense_type' deve ser 'TAI' ou 'DFT'.")

    print("\n✅ Todos os DataLoaders contaminados foram criados com sucesso!")
    return data_all_sets


def create_mixed_dataloader(clean_data, contaminated_data, contamination_percentage):
    """
    Cria dataloaders mistos, garantindo a compatibilidade de tipo entre os datasets.
    """
    if not 0.0 <= contamination_percentage <= 1.0:
        raise ValueError("O 'contamination_percentage' deve estar entre 0.0 e 1.0.")

    mixed_data_all_sets = {}

    for epsilon, contaminated_sets in contaminated_data.items():
        mixed_data_for_epsilon = {}
        
        for split in ['train', 'validation', 'test']:
            clean_dataloader = clean_data[split]
            contaminated_dataloader = contaminated_sets[split]
            
            # --- INÍCIO DA CORREÇÃO: PADRONIZAÇÃO DOS DATASETS ---
            
            # 1. O dataset contaminado já está no formato correto (TensorDataset).
            contaminated_dataset = contaminated_dataloader.dataset

            # 2. Convertemos o dataset limpo para o mesmo formato (TensorDataset).
            # Isso é feito extraindo todos os dados e rótulos do dataloader limpo.
            clean_all_data = []
            clean_all_labels = []
            for data, labels in clean_dataloader:
                clean_all_data.append(data)
                clean_all_labels.append(labels)
            
            clean_all_data_tensor = torch.cat(clean_all_data)
            clean_all_labels_tensor = torch.cat(clean_all_labels)
            
            # Agora criamos um novo dataset limpo que é garantidamente um TensorDataset.
            clean_dataset = TensorDataset(clean_all_data_tensor, clean_all_labels_tensor)
            
            # --- FIM DA CORREÇÃO ---

            # Agora que ambos os datasets são do tipo TensorDataset, a lógica de mistura original
            # com Subset e ConcatDataset funcionará de forma segura e eficiente.
            
            total_size = len(clean_dataset)
            if len(contaminated_dataset) != total_size:
                raise ValueError(f"Os datasets para o split '{split}' têm tamanhos diferentes.")

            num_contaminated = int(total_size * contamination_percentage)
            num_clean = total_size - num_contaminated

            indices = list(range(total_size))
            random.shuffle(indices)

            clean_indices = indices[:num_clean]
            contaminated_indices = indices[num_clean:]

            clean_subset = Subset(clean_dataset, clean_indices)
            contaminated_subset = Subset(contaminated_dataset, contaminated_indices)

            mixed_dataset = ConcatDataset([clean_subset, contaminated_subset])
            
            mixed_dataloader = DataLoader(
                mixed_dataset,
                batch_size=clean_dataloader.batch_size,
                shuffle=True,
                num_workers=getattr(clean_dataloader, 'num_workers', 0),
                pin_memory=getattr(clean_dataloader, 'pin_memory', False)
            )
            
            mixed_data_for_epsilon[split] = mixed_dataloader
            
        mixed_data_all_sets[epsilon] = EasyDict(mixed_data_for_epsilon)

    return mixed_data_all_sets