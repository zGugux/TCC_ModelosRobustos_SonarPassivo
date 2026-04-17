import os
import glob
import torch
from scipy.io import loadmat

def preparar_dados(pasta_origem, pasta_destino):
    print("Iniciando leitura e conversão dos arquivos .mat...")
    
    label_map = {chr(ord('A') + i): i for i in range(8)}
    data_samples = []
    labels = []

    # Sua lógica idêntica de busca e extração
    for file_path in glob.glob(os.path.join(pasta_origem, '*.mat')):
        filename = os.path.basename(file_path)
        class_char = filename[0]
        label_numeric = label_map[class_char]
        
        mat_contents = loadmat(file_path)
        data_matrix = mat_contents['ent_norm'] 
        
        for row in data_matrix:
            data_samples.append(torch.from_numpy(row).float())
            labels.append(label_numeric)
            
    print(f"Leitura concluída. Total de {len(data_samples)} amostras.")
    
    # Cria a pasta DATASET se ela não existir
    os.makedirs(pasta_destino, exist_ok=True)
    caminho_salvo = os.path.join(pasta_destino, 'sonar_pronto.pt')
    
    # Salva apenas os tensores já extraídos
    torch.save({
        'data_samples': data_samples,
        'labels': labels
    }, caminho_salvo)
    
    print(f"Sucesso! Arquivo leve gerado em: {caminho_salvo}")

if __name__ == '__main__':
    # Roda a extração apontando da pasta original para a pasta final
    preparar_dados('Dados_Sonar', 'DATASET')