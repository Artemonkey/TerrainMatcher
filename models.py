# models.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from config import EPOCHS, LEARNING_RATE, NOISE_RANGE

class FCNTerrainMatcher(nn.Module):
    """
    Полносвязная сверточная сеть для сопоставления рельефов.
    Сравнивает зашумленный паттерн с эталонными паттернами.
    """
    
    def __init__(self, num_units):
        """
        Инициализация архитектуры сети.
        """
        super().__init__()
        
        # Энкодер для извлечения признаков из эталонов рельефа
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),  # 32 фильтра, ядро 3
            nn.ReLU(),                                   # Функция активации
            nn.Conv1d(32, 64, kernel_size=3, padding=1), # 64 фильтра, ядро 3
            nn.ReLU(),                                   # Функция активации
            nn.Conv1d(64, 128, kernel_size=3, padding=1), # 128 фильтров, ядро 3
            nn.ReLU()                                    # Функция активации
        )
        
        # Корреляционный слой для сравнения признаков
        self.corr_layer = nn.Conv1d(128, 128, kernel_size=1, groups=128, bias=False)
        
        # Декодер для классификации и получения итоговой оценки схожести
        self.decoder = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=3, padding=1),  # 64 фильтра, ядро 3
            nn.ReLU(),                                     # Функция активации
            nn.Conv1d(64, 32, kernel_size=3, padding=1),   # 32 фильтра, ядро 3
            nn.ReLU(),                                     # Функция активации
            nn.AdaptiveAvgPool1d(1),                       # Глобальное усреднение
            nn.Flatten(),                                  # Вытягивание в вектор
            nn.Linear(32, 1),                              # Полносвязный слой
            nn.Sigmoid()                                   # Сигмоида для получения вероятности
        )
        
    def forward(self, ref, target):
        """
        Прямой проход через сеть.
        """
        # Извлечение признаков из эталонного и целевого паттернов
        ref_features = self.encoder(ref)
        target_features = self.encoder(target)
        
        # Вычисление разности признаков
        diff = ref_features - target_features
        
        # Применение корреляционного слоя
        corr = self.corr_layer(diff)
        
        # Получение итоговой оценки схожести
        similarity = self.decoder(corr)
        return similarity.squeeze()
    
    def train_network(self, matrix):
        """
        Обучение нейронной сети на сгенерированных данных.
        """
        optimizer = optim.Adam(self.parameters(), lr=LEARNING_RATE)
        
        for epoch in range(EPOCHS):
            # Случайный выбор эталонного эталона
            pattern_idx = np.random.randint(0, matrix.shape[0])
            pattern = matrix[pattern_idx]
            
            # Генерация шума в заданном диапазоне
            noise_level = np.random.uniform(NOISE_RANGE[0], NOISE_RANGE[1])
            noise = np.random.normal(0, noise_level, pattern.shape)
            noisy_pattern = pattern + noise
            
            # Подготовка данных в формате PyTorch
            ref_tensor = torch.tensor(matrix, dtype=torch.float32).unsqueeze(1)
            target_tensor = torch.tensor(noisy_pattern, dtype=torch.float32).unsqueeze(0).unsqueeze(1)
            
            # Повторяем целевой эталон для сравнения со всеми эталонами
            target_tensor = target_tensor.repeat(matrix.shape[0], 1, 1)
            
            # Прямой проход и вычисление потерь
            optimizer.zero_grad()
            output = self.forward(ref_tensor, target_tensor)
            
            # Создание целевого вектора (1 для правильного паттерна, 0 для остальных)
            target = torch.zeros(matrix.shape[0])
            target[pattern_idx] = 1.0
            
            # Вычисление потерь и обратное распространение
            loss = F.binary_cross_entropy(output, target)
            loss.backward()
            optimizer.step()
            
            # Вывод прогресса обучения
            if epoch % 100 == 0:
                print(f'Epoch {epoch}/{EPOCHS}, Loss: {loss.item():.4f}')

    def predict(self, matrix, noisy_pattern):
        """
        Предсказание наиболее подходящего эталонного паттерна.
        """
        with torch.no_grad():
            # Подготовка данных
            ref_tensor = torch.tensor(matrix, dtype=torch.float32).unsqueeze(1)
            target_tensor = torch.tensor(noisy_pattern, dtype=torch.float32).unsqueeze(0).unsqueeze(1)
            target_tensor = target_tensor.repeat(matrix.shape[0], 1, 1)
            
            # Прямой проход через сеть
            output = self.forward(ref_tensor, target_tensor)
            
            # Нахождение индекса с максимальной схожестью
            predicted_index = torch.argmax(output).item()
            return predicted_index