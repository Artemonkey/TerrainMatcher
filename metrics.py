# metrics.py
import numpy as np
from config import MIN_VAL, MAX_VAL, NOISE_LEVELS

def calculate_formula_prediction(matrix, noisy_pattern):
    """
    Вычисление наиболее подходящего паттерна с использованием формулы
    минимальной среднеквадратичной ошибки.
    """
    # Вычисление квадрата разности между эталонами и зашумленным эталоном
    diff = (matrix - noisy_pattern) ** 2
    
    # Суммирование различий по каждому эталону
    row_sums = diff.sum(axis=1)
    
    # Нахождение индекса эталона с минимальной суммой квадратов различий
    return np.argmin(row_sums)

def calculate_q_values():
    """
    Вычисление отношения сигнал/шум (q-values) для различных уровней шума.
    Для нулевого шума возвращаем большое число (условная бесконечность).
    """
    q_values = []
    for nl in NOISE_LEVELS:
            q_values.append((MIN_VAL + MAX_VAL) / (2 * nl))
    return q_values