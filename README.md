# 🌊 Modelos Neurais Robustos para Sonar Passivo

Repositório do projeto de pesquisa e Trabalho de Conclusão de Curso (TCC) em Engenharia Eletrônica e de Computação pela Escola Politécnica da Universidade Federal do Rio de Janeiro (UFRJ).

## 🎯 Objetivo
Este projeto implementa um pipeline de Deep Learning utilizando Redes Neurais Convolucionais (CNN-SONAR) para a classificação de assinaturas acústicas de embarcações a partir de dados de sonar passivo. 

Além da classificação padrão, o repositório contém implementações de **Adversarial Machine Learning**, avaliando a robustez da rede contra ataques (como FGSM e PGD) e aplicando intervenções de defesa (como Treinamento Adversarial Interativo - TAI e defesas baseadas em Temperatura - DFT) durante as épocas de treinamento.

## Estrutura de Diretórios e Segurança de Dados

Os dados brutos utilizados neste projeto são fornecidos pela Marinha do Brasil e **não estão disponíveis publicamente** neste repositório por questões de segurança e confidencialidade. 

A arquitetura do projeto foi desenhada para separar o código-fonte dos dados sensíveis:

* `trabalho_ic.ipynb`: Notebook principal contendo o pipeline de treinamento, avaliação de acurácia robusta e inferência do modelo.
* `gerar_dataset.py`: Script extrator que processa os arquivos `.mat` originais e gera um arquivo de tensores `.pt` otimizado para o PyTorch.
* `DATASET/`: Diretório destino para o arquivo compilado `.pt` gerado localmente.
* `PLOTS/`: Gráficos de desempenho e curvas de treinamento.
* `RUNS/`: Logs e pesos salvos dos modelos experimentais.

## 🚀 Como Executar o Projeto

Para reproduzir os dados ou treinamentos localmente, é necessário ter acesso prévio aos dados brutos (`.mat`) dentro da pasta 'Dados_Sonar/'

### 1. Preparação do Ambiente
Clone este repositório e crie um ambiente virtual com as dependências necessárias (PyTorch, SciPy, NumPy):
```bash
git clone [https://github.com/SeuUsuario/Trabalho_IC_Repositorio.git](https://github.com/SeuUsuario/Trabalho_IC_Repositorio.git)
cd Trabalho_IC_Repositorio
