import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from itertools import product

import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import torchvision
import torch.nn.funcional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import torchmetrics


from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# CNN
class CNN (nn.module):
    def __init__(self, in_channels, num_classes):
        super(CNN, self).__init__()

        # camada convolucional 1
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=8, kernel_size=3, padding=1)

        # max pooling
        self.pool = nn.MaxPool2d(kernek_size=2, stride=2)

        # camada convolucional 2
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        
        # camada final
        self.fc1 = nn.Linear(16 * 16 * 16, num_classes)

    def forward (self, x):

        # passa pelas camadas convolucionais intercalando com pooling
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)

        # achatamento        
        x = x.reshape(X.shape[0], -1)
        x = self.fc1(x)

        return x





# treina a MLP
def treinar_mlp (X, Y, hidden=(64,32), lr=0.001, weight_decay=0.0, batch_size=32, epochs=200, paciencia=15, seed=42, verbose=False):
    torch.manual_seed(seed)

    # separação 80% treino e 20% validação
    X_treino, X_val, Y_treino, Y_val = train_test_split(X, Y, test_size=0.2, random_state=seed)

    # coloca a mediana nos valores ausentes e padroniza os dados
    preproce = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())

    X_treino_t = torch.tensor(preproce.fit_transform(X_treino), dtype=torch.float32)
    X_val_t = torch.tensor(preproce.transform(X_val), dtype=torch.float32)

    # padroniza o target
    y_media = Y_treino.mean()
    y_desvio = Y_treino.std()
    Y_treino_t = torch.tensor((Y_treino - y_media) / y_desvio, dtype=torch.float32).unsqueeze(1)
    Y_val_t = torch.tensor((Y_val - y_media) / y_desvio, dtype=torch.float32).unsqueeze(1)

    # separa em mini-batches
    dataset_treino = TensorDataset(X_treino_t, Y_treino_t)
    loader = DataLoader(dataset_treino, batch_size=batch_size, shuffle=True)

    # arquitetura da rede: 2 hidden layers com ReLU
    model = nn.Sequential(
        nn.Linear(X_treino_t.shape[1], hidden[0]), nn.ReLU(), 
        nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        nn.Linear(hidden[1], 1)
    )

    # função de perda (MSE) e otimizador
    loss_func = nn.MSELoss()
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
            pred = model(xb)
            loss = loss_func(pred, yb)

            otimizador.zero_grad()
            loss.backward()
            otimizador.step()

            loss_epoca += loss.item() * xb.size(0)

        historico_loss.append(loss_epoca / len(dataset_treino))

        model.eval()
        with torch.no_grad():
            loss_val = loss_func(model(X_val_t), Y_val_t).item()
        historico_val.append(loss_val)

        # early stopping
        if loss_val < melhor_val - 1e-4:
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
    return model, preproce, y_media, y_desvio, historico_loss, historico_val


# usada no conjunto de teste, desfaz padronização do target
def prever_mlp (model, preproce, y_media, y_desvio, X):
    X_t = torch.tensor(preproce.transform(X), dtype=torch.float32)
    with torch.no_grad():
        return model(X_t).squeeze(1).numpy() * y_desvio + y_media

# cross-validation
def cv_mlp (X, Y, kf, **params):
    metricas = {'rmse': [], 'mae': [], 'r2': []}

    for id_treino, id_aval in kf.split(X):
        # dados do fold atual
        X_treino = X[id_treino]
        X_aval = X[id_aval]
        Y_treino = Y[id_treino]
        Y_aval = Y[id_aval]

        # treina no fold
        model_fold, prep_fold, mu, sigma, _, _ = treinar_mlp(X_treino, Y_treino, **params)
        y_pred = prever_mlp(model_fold, prep_fold, mu, sigma, X_aval)

        # registra métricas do fold
        metricas['rmse'].append(np.sqrt(mean_squared_error(Y_aval, y_pred)))
        metricas['mae'].append(mean_absolute_error(Y_aval, y_pred))
        metricas['r2'].append(r2_score(Y_aval, y_pred))
    
    return metricas

# grafico previsto x real dos 3 modelos
def grafico_previsto_real(Y_real, previsoes, nome_arquivo='previsto_real.png'):
    """previsoes: dict {nome_do_modelo: array de previsões}"""
    n = len(previsoes)
    fig, eixos = plt.subplots(1, n, figsize=(4.5 * n, 4.5), sharex=True, sharey=True)
    if n == 1:
        eixos = [eixos]

    lim_min = min(Y_real.min(), *(p.min() for p in previsoes.values()))
    lim_max = max(Y_real.max(), *(p.max() for p in previsoes.values()))

    for ax, (nome, y_pred) in zip(eixos, previsoes.items()):
        ax.scatter(Y_real, y_pred, s=12, alpha=0.5)
        ax.plot([lim_min, lim_max], [lim_min, lim_max], 'r--', linewidth=1, label='Perfect prediction')
        ax.set_title(f"{nome} (R² = {r2_score(Y_real, y_pred):.4f})")
        ax.set_xlabel('Actual calories')
        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_aspect('equal', adjustable='box')

    eixos[0].set_ylabel('Predicted calories')
    eixos[0].legend()
    plt.tight_layout()
    plt.savefig(nome_arquivo, bbox_inches='tight', dpi=200)
    plt.close()


if __name__ == "__main__":
    df = pd.read_csv('gym.csv')

    # separar campos de entrada e saída
    colunas_features = ['Age', 'Weight (kg)', 'Height (m)', 'Max_BPM', 'Avg_BPM', 'Resting_BPM',
    'Session_Duration (hours)', 'Fat_Percentage', 'Water_Intake (liters)',
    'Workout_Frequency (days/week)', 'Experience_Level', 'BMI']
    # one-hot para features categóricas
    one_hot = pd.get_dummies(df[['Gender', 'Workout_Type']], dtype=float, dummy_na=True)
    X_temp = pd.concat ([df[colunas_features], one_hot], axis=1)
    X = X_temp.values

    Y = df['Calories_Burned'].values.astype(float)

#--------------------------------------------------------------

    # divisao dos dados (80% - Treino/Cross Validation e 20% - teste)
    X_treino_val, X_teste, Y_treino_val, Y_teste = train_test_split(X, Y, test_size=0.20, random_state=42)


#--------------------------------------------------------------

    # MLP com Cross Validation

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # grade de hiperparâmetros
    grade = {
        'hidden': [(32, 16), (64, 32), (128, 64)],
        'lr': [0.001, 0.003, 0.01, 0.03],
        'weight_decay': [0.0, 1e-4]
    }

    resultados = []

    for valores in product(*grade.values()):
        params = dict(zip(grade.keys(), valores))
        m = cv_mlp(X_treino_val, Y_treino_val, kf, **params)
        rmse_medio = np.mean(m['rmse'])
        rmse_std = np.std(m['rmse'])
        resultados.append((params, rmse_medio))
        print(f"{params} -> RMSE {rmse_medio:.4f} ± {rmse_std:.4f} | R2 {np.mean(m['r2']):.4f}")
    
    # escolhe combinação com menor RMSE
    melhor_params = min(resultados, key=lambda r: r[1])[0]
    print("\nBest Hyperparameters:", melhor_params)

    # treina com os melhores pesos e hiperparâmetros no conjunto de teste
    model, preproce, y_media, y_desvio, historico_loss, historico_val = treinar_mlp(X_treino_val, Y_treino_val, **melhor_params, verbose=True)
    y_pred_mlp = prever_mlp(model, preproce, y_media, y_desvio, X_teste)
    previsoes['MLP'] = y_pred_mlp

    # grafico previsto x real dos 3 modelos
    grafico_previsto_real(Y_teste, {'MLP': previsoes['MLP']})

    # Curvas de perda (treino x validação)
    plt.plot(historico_loss, label='Training')
    plt.plot(historico_val, label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('MSE (standardised target)')
    plt.legend()
    plt.savefig('curva_loss.png', bbox_inches='tight')
    plt.close()

    # métricas da MLP
    rmse_mlp = np.sqrt(mean_squared_error(Y_teste, y_pred_mlp))
    mae_mlp = mean_absolute_error(Y_teste, y_pred_mlp)
    r2_mlp = r2_score(Y_teste, y_pred_mlp)

    print("- MLP (PyTorch)")
    print(f"RMSE: {rmse_mlp:.4f} | MAE: {mae_mlp:.4f} | R2: {r2_mlp:.4f}")


#--------------------------------------------------------------

    # CNN

    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = transform.Compose(
        [transform.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )

    Treino = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    
    Teste = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    Treino_loader = DataLoader(Treino, batch_size=64, shuffle=True)
    Teste_loader = DataLoader(Teste, batch_size=64, shuffle=False)

    model = CNN(in_channels=1, num_classes=10).to(device)
    print(model)

    # define CCE como função de erro
    func_erro = nn.CrossEntropyLoss()

    # otimizador Adam
    otimizador = optim.Adam(model.parameters(), lr=0.001)

    # treinamento
    num_epocas = 10

    for epoca in range(num_epocas):
        print(f"Epoca [{epoca + 1}/{num_epocas}]")

        for batch_index, (data, targets) in enumerate(tqdm(dataloader_train)):
            data = data.to(device)
            targets = targets.to(device)
            scores = model(data)
            erro = func_erro(scores, target)
            otimizador.zero_grad()
            erro.backward()
            otimizador.step()


    acuracia = Accuracy(task="multiclass", num_classes=10)

    model.eval()
    with torch.no_grad():
        for images, labels in dataloader_test:

            saidas = model(images)
            _, preds = torch.max(saidas, 1)
            acuracia(preds, labels)
            precision(preds, labels)
            recall(preds, labels)

        teste_acc = acuracia.compute()
        teste_prec = precision.compute()
        teste_recall = recall.compute()
        print(f"Acurácia do teste: {teste_acc}")
        print(f"Precisão do teste: {teste_prec}")
        print(f"Recall do teste: {teste_recall}")
