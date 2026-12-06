# Projeto de Classificação: MLP e CNN

Este repositório contém a implementação dos modelos de aprendizado profundo Multi-Layer Perceptron (MLP) e Rede Neural Convolucional (CNN) desenvolvidos em Python com PyTorch, avaliados no conjunto de dados SIGNS (sinais de mão).

---

## Integrantes do Grupo
Trabalho acadêmico desenvolvido em colaboração pelos integrantes:

-   **Integrante 1** - Luís Emílio Gonçalves Mendes
-   **Integrante 2** - Nicholas Fernandez Garcia

---

## 1. Estrutura de Arquivos

Para a correta execução dos experimentos, garanta que o arquivo de código e as bases de dados estejam no mesmo diretório:

```text
.
├── codigo.py                 # Implementação, treino, validação cruzada e avaliação (MLP e CNN)
├── Signs_Data_Training.h5    # Base de dados de treino (1.080 imagens)
└── Signs_Data_Testing.h5     # Base de dados de teste (120 imagens)
```

---

## 2. Requisitos e Instalação

O projeto requer **Python 3.8** ou superior. As dependências necessárias podem ser instaladas via terminal com o comando:

```bash
pip install torch numpy h5py matplotlib scikit-learn
```

---

## 3. Carregamento das Bases de Dados

As bases são carregadas automaticamente pelo script através da biblioteca `h5py`, buscando os arquivos `.h5` no diretório de execução:

- **SIGNS (`Signs_Data_Training.h5` e `Signs_Data_Testing.h5`):** Carregados em `codigo.py`. A base contém imagens coloridas (RGB) de $64 \times 64$ pixels divididas em 6 classes balanceadas (dígitos de 0 a 5 representados com as mãos), com 1.080 amostras para treino/validação e 120 para teste. O script normaliza os pixels para o intervalo $[-1, 1]$ e reorganiza as dimensões para o formato esperado pelo PyTorch (`N, C, H, W`), utilizando achatamento (*flatten*) na entrada da MLP e validação cruzada estratificada (*Stratified K-Fold* com 5 folds) para busca de hiperparâmetros.

Certifique-se de que os nomes dos arquivos `.h5` correspondam aos indicados acima antes de iniciar a execução.

---

## 4. Como Executar os Experimentos

### Experimento: SIGNS (Classificação Multiclasse - 6 Classes)
Execute o script correspondente no terminal:

```bash
python codigo.py
```

- **Saídas geradas:**
  - Métricas de Acurácia, Precisão, Recall e F1-Score (macro) na validação cruzada (5-fold) e no conjunto de teste, além da contagem de parâmetros impressas no terminal para ambos os modelos.
  - Curvas de perda (treino x validação): `curva_loss.png`.
  - Curvas de acurácia (treino x validação): `curva_acuracia.png`.
  - Matrizes de confusão $6 \times 6$ (MLP e CNN): `matriz_confusao.png`.

## Artigo
Se deseja saber mais sobre o nosso projeto, acesse o documento abaixo:

-   [📘 Artigo Científico - (PDF)](documentos/Relatorio_Tecnico.pdf)
