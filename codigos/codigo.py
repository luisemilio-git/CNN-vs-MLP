import pandas as pd
import numpy as np
import h5py
import matplotlib.pyplot as plt
from itertools import product
from functools import partial

import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

SEED = 42
NUM_CLASSES = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------ Manipulacao de dados ------------

def preparar_imagens (X):
    X = X.astype(np.float32) / 255.0
    X = (X - 0.5) / 0.5
    return np.ascontiguousarray(X.transpose(0, 3, 1, 2))

def preparar_rotulos (Y):
    Y = np.asarray(Y)
    if Y.ndim == 2 and Y.shape[1] == NUM_CLASSES:
        return Y.argmax(axis=1).astype(np.int64)
    return Y.reshape(-1).astype(np.int64)

def carregar_signs (caminho_treino='Signs_Data_Training.h5', caminho_teste='Signs_Data_Testing.h5'):
    with h5py.File(caminho_treino, 'r') as f:
        X_treino = np.array(f['train_set_x'])
        Y_treino = np.array(f['train_set_y'])
    with h5py.File(caminho_teste, 'r') as f:
        X_teste = np.array(f['test_set_x'])
        Y_teste = np.array(f['test_set_y'])

    return (preparar_imagens(X_treino), preparar_rotulos(Y_treino),
            preparar_imagens(X_teste), preparar_rotulos(Y_teste))


# ------------ Modelos ------------

# CNN
class CNN (nn.Module):
    def __init__(self, in_channels = 3, num_classes = NUM_CLASSES, canais = (8, 16)):
        super(CNN, self).__init__()

        # camada convolucional 1
        self.conv1 = nn.Conv2d(in_channels, canais[0], kernel_size=3, padding=1)

        # max pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # camada convolucional 2
        self.conv2 = nn.Conv2d(canais[0], canais[1], kernel_size=3, padding=1)
        
        # camada final
        self.fc1 = nn.Linear(canais[1] * 16 * 16, num_classes)

    def forward (self, x):

        # passa pelas camadas convolucionais intercalando com pooling
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)

        # achatamento        
        x = x.flatten(1)
        x = self.fc1(x)

        return x


def criar_cnn(arq):
    return CNN(canais=arq)


def criar_mlp(arq):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 64 * 64, arq[0]), nn.ReLU(),
        nn.Linear(arq[0], arq[1]), nn.ReLU(),
        nn.Linear(arq[1], NUM_CLASSES)
    )


# treina os modelos
def treinar (criar_modelo, X, Y, lr=0.001, weight_decay=0.0, batch_size=64, epochs=200, paciencia=15, seed=SEED, verbose=False):
    torch.manual_seed(seed)

    # separação 80% treino e 20% validação
    X_treino, X_val, Y_treino, Y_val = train_test_split(X, Y, test_size=0.2, random_state=seed, stratify=Y)

    X_val_t = torch.from_numpy(X_val).to(DEVICE)
    Y_val_t = torch.from_numpy(Y_val).to(DEVICE)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_treino), torch.from_numpy(Y_treino)), batch_size=batch_size, shuffle=True)

    # separa em mini-batches
    dataset_treino = TensorDataset(torch.from_numpy(X_treino), torch.from_numpy(Y_treino))
    loader = DataLoader(dataset_treino, batch_size=batch_size, shuffle=True)

    # arquitetura da rede: 2 hidden layers com ReLU
    model = criar_modelo().to(DEVICE)

    # função de perda CCE por ser problema multiclasse e otimizador
    loss_func = nn.CrossEntropyLoss()
    otimizador = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    melhor_val = float('inf')
    melhor_estado = None
    sem_melhora = 0
    historico_loss = []
    historico_val = []

    # loop de treinamento
    for epoch in range(epochs):
        model.train()
        loss_epoca = 0.0

        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            loss = loss_func(model(xb), yb)

            otimizador.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) 
            otimizador.step()

            loss_epoca += loss.item() * xb.size(0)

        historico_loss.append(loss_epoca / len(X_treino))

        model.eval()
        with torch.no_grad():
            loss_val = loss_func(model(X_val_t), Y_val_t).item()
        historico_val.append(loss_val)

        # early stopping
        if loss_val < melhor_val - 1e-3:
            melhor_val = loss_val
            sem_melhora = 0
            melhor_estado = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}")
                break

    # pega os pesos da melhor época
    model.load_state_dict(melhor_estado)
    model.eval()
    return model, historico_loss, historico_val


# usada no conjunto de teste
def prever (model, X, batch_size=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(DEVICE)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())

    return np.concatenate(preds)

def metricas (y_real, y_pred):
    acc = accuracy_score(y_real, y_pred)
    prec = precision_score(y_real, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_real, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_real, y_pred, average='macro', zero_division=0)

    return {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1}


# cross-validation
def cv (criar_modelo, X, Y, skf, **params):
    resultado = {'acc': [], 'prec': [], 'rec': [], 'f1': []}

    for id_treino, id_aval in skf.split(X, Y):
        model, _, _ = treinar(criar_modelo, X[id_treino], Y[id_treino], **params)
        m = metricas(Y[id_aval], prever(model, X[id_aval]))
        for k in resultado:
            resultado[k].append(m[k])
    return resultado


def busca(nome, criar, grade, X, Y, skf):
    resultados = []
    for valores in product(*grade.values()):
        params = dict(zip(grade.keys(), valores))
        arq = params.pop('arq')
        m = cv(partial(criar, arq), X, Y, skf, **params)
        print(f"[{nome}] arq={arq} {params} -> Acc {np.mean(m['acc']):.4f} ± {np.std(m['acc']):.4f}"
              f" | F1 {np.mean(m['f1']):.4f}")
        resultados.append((arq, params, m))

    # classes balanceadas (180 por classe) -> escolhe pela maior acurácia média na CV
    return max(resultados, key=lambda r: np.mean(r[2]['acc']))


if __name__ == "__main__":
    X_treino, Y_treino, X_teste, Y_teste = carregar_signs()
    print("Treino:", X_treino.shape, Y_treino.shape, "| Teste:", X_teste.shape, Y_teste.shape)
    print("Classes no treino:", np.bincount(Y_treino))

    # mesmos folds para os dois modelos
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    experimentos = {
        'MLP': (criar_mlp, {
            'arq': [(64, 32), (128, 64), (256, 128)],
            'lr': [0.0003, 0.001, 0.003],
            'weight_decay': [0.0, 1e-4, 1e-3, 1e-2],
        }),
        'CNN': (criar_cnn, {
            'arq': [(4,8),(8, 16), (16, 32), (32,64)],
            'lr': [0.0003, 0.001, 0.003],
            'weight_decay': [0.0, 1e-4, 1e-3, 1e-2],
        }),
    }
    
    resumo, previsoes, curvas = {}, {}, {}

    for nome, (criar, grade) in experimentos.items():
        arq, params, m_cv = busca(nome, criar, grade, X_treino, Y_treino, skf)
        print(f"\n[{nome}] Best: arq={arq} {params}")

        # retreina com todo o treino (80/20 interno p early stopping) e avalia no teste
        model, h_loss, h_val = treinar(partial(criar, arq), X_treino, Y_treino, **params, verbose=True)
        y_pred = prever(model, X_teste)

        resumo[nome] = {
            'cv': {k: (np.mean(v), np.std(v)) for k, v in m_cv.items()},
            'teste': metricas(Y_teste, y_pred),
            'n_params': sum(p.numel() for p in model.parameters()),
        }
        previsoes[nome] = y_pred
        curvas[nome] = (h_loss, h_val)

# ------------ Resultados ------------

    print("\n=== Comparação ===")
    for nome, r in resumo.items():
        cv_acc, cv_std = r['cv']['acc']
        t = r['teste']
        print(f"{nome}: parâmetros={r['n_params']:,}")
        print(f"  CV (5-fold)  Acc {cv_acc:.4f} ± {cv_std:.4f}")
        print(f"  Teste (120)  Acc {t['acc']:.4f} | Prec {t['prec']:.4f} | Rec {t['rec']:.4f} | F1 {t['f1']:.4f}")

    # matrizes de confusão do teste
    fig, eixos = plt.subplots(1, len(previsoes), figsize=(5 * len(previsoes), 4.5))
    for ax, (nome, y_pred) in zip(np.atleast_1d(eixos), previsoes.items()):
        ConfusionMatrixDisplay(confusion_matrix(Y_teste, y_pred, labels=range(NUM_CLASSES))).plot(
            ax=ax, colorbar=False)
        ax.set_title(f"{nome} (Acc = {resumo[nome]['teste']['acc']:.4f})")
    plt.tight_layout()
    plt.savefig('matriz_confusao.png', bbox_inches='tight', dpi=200)
    plt.close()

    # curvas de perda (treino x validação)
    fig, eixos = plt.subplots(1, len(curvas), figsize=(5 * len(curvas), 4))
    for ax, (nome, (h_loss, h_val)) in zip(np.atleast_1d(eixos), curvas.items()):
        ax.plot(h_loss, label='Training')
        ax.plot(h_val, label='Validation')
        ax.set_title(nome)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Cross-entropy')
        ax.legend()
    plt.tight_layout()
    plt.savefig('curva_loss.png', bbox_inches='tight', dpi=200)
    plt.close()

