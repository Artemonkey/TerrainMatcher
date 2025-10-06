# terrain_generator.py
import numpy as np
from numpy.fft import fft2, ifft2
from config import MIN_VAL, MAX_VAL, NOISE_SCALE, LAMBDA, SEED

class TerrainGenerator:
    """
    Класс для генерации реалистичных рельефов местности.
    """
    
    def __init__(self, num_patterns, num_units, seed=None):
        """
        Инициализация генератора рельефа.
        """
        self.num_patterns = num_patterns
        self.num_units = num_units
        self.min_val = MIN_VAL
        self.max_val = MAX_VAL
        self.matrix = self.generate_terrain(
            size=(num_patterns, num_units),
            lambda_=LAMBDA,
            noise_scale=NOISE_SCALE,
            seed=seed if seed is not None else SEED
        )
    
    def generate_terrain(self, size, lambda_, noise_scale, seed):
        """
        Генерация реалистичного рельефа с использованием фильтрации Фурье.
        """
        np.random.seed(seed)
        
        # Генерация белого шума
        white_noise = np.random.normal(0, 1, size)
        
        # Создание координатной сетки
        x = np.linspace(-size[0]//2, size[0]//2, size[0])
        y = np.linspace(-size[1]//2, size[1]//2, size[1])
        X, Y = np.meshgrid(x, y)
        
        # Расчет гауссовой корреляционной функции
        corr_func = np.exp(-(X**2 + Y**2) / (2 * lambda_**2))
        
        # Применение преобразования Фурье для создания фильтра
        S_ZZ = fft2(corr_func)
        H = np.sqrt(np.abs(S_ZZ))
        
        # Применение фильтра к белому шуму
        terrain = np.real(ifft2(H.T * fft2(white_noise)))
        
        # Нормализация и масштабирование рельефа
        terrain = MAX_VAL * (terrain - np.min(terrain)) / (np.max(terrain) - np.min(terrain))
        
        return np.round(terrain, 2)
    
    def add_noise(self, pattern_idx, noise_level):
        """
        Добавление шума к паттерну. Для noise_level=0 возвращает исходный эталон.
        """
        pattern = self.matrix[pattern_idx].copy()
        if noise_level == 0:
            return pattern  # Возвращаем исходный эталон без изменений
        noise = np.random.normal(0, noise_level, pattern.shape)
        return pattern + noise
    
    def get_matrix(self):
        return self.matrix
        
    def print_matrix(self, max_rows=10, max_cols=10):
        matrix = self.matrix
        print(f"Матрица рельефа ({self.num_patterns}x{self.num_units}):")
        print("-" * 50)
        
        rows_to_show = min(max_rows, self.num_patterns)
        cols_to_show = min(max_cols, self.num_units)
        
        for i in range(rows_to_show):
            row_str = ""
            for j in range(cols_to_show):
                row_str += f"{matrix[i, j]:6.2f} "
            if cols_to_show < self.num_units:
                row_str += "..."
            print(row_str)
        
        if rows_to_show < self.num_patterns:
            print("...")
        
        print(f"\nПолный размер: {self.num_patterns} эталонов x {self.num_units} точек")