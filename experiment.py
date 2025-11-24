# experiment.py
import numpy as np
import matplotlib.pyplot as plt
from models import FCNTerrainMatcher
from terrain_generator import TerrainGenerator
from metrics import calculate_formula_prediction, calculate_q_values
from config import (
    PATTERN_SIZES,
    UNIT_SIZES,
    NOISE_LEVELS,
    TEST_PATTERN_INDEX,
    NUM_TESTS,
    NUM_TERRAINS_PER_SIZE,
    SEED,
)


def plot_terrain_heatmaps(terrains_dict):
    """
    Создание тепловых карт рельефов для всех комбинаций размеров.
    !!!!Для каждого размера отображается первый рельеф из сгенерированных!!!!.
    """
    plt.figure(figsize=(20, 15))
    plt.suptitle("Тепловые карты рельефов для разных размеров матриц", fontsize=16)

    for i, num_patterns in enumerate(PATTERN_SIZES):
        for j, num_units in enumerate(UNIT_SIZES):
            idx = i * len(UNIT_SIZES) + j
            ax = plt.subplot(3, 3, idx + 1)

            # Получение первого рельефа для данного размера
            terrain = terrains_dict[(num_patterns, num_units)][0]
            matrix = terrain.get_matrix()
            im = ax.imshow(matrix, cmap="terrain", aspect="auto")
            plt.colorbar(im, ax=ax, label="Высота")

            # Настройка заголовка и меток
            ax.set_title(f"{num_patterns}x{num_units} паттернов")
            ax.set_xlabel("Точки рельефа")
            ax.set_ylabel("Индекс паттерна")

    plt.tight_layout()
    plt.savefig("terrain_heatmaps.png")
    plt.show()


def run_single_experiment(terrain):
    """
    Проведение отдельного эксперимента для одного рельефа.
    Эталнные рельефы без добавления шума включительно!!!!
    """
    matrix = terrain.get_matrix()
    _, num_units = matrix.shape[0], matrix.shape[1]

    # обучение нейронной сети
    fcn_net = FCNTerrainMatcher(num_units)
    fcn_net.train_network(matrix)

    # Вычисляется отношение сигнал/шум
    q_values = calculate_q_values()

    # Проведение тестов для каждого уровня шума
    neuro_results = []
    formula_results = []

    for noise_level in NOISE_LEVELS:
        correct_neuro = 0
        correct_formula = 0

        for _ in range(NUM_TESTS):
            # Добавление шума к тестовому эталону
            noisy_pattern = terrain.add_noise(TEST_PATTERN_INDEX, noise_level)

            # Предсказание с использованием нейронной сети
            predicted_idx = fcn_net.predict(matrix, noisy_pattern)
            if predicted_idx == TEST_PATTERN_INDEX:
                correct_neuro += 1

            # Предсказание с использованием КЭА
            formula_idx = calculate_formula_prediction(matrix, noisy_pattern)
            if formula_idx == TEST_PATTERN_INDEX:
                correct_formula += 1

        neuro_results.append(correct_neuro / NUM_TESTS)
        formula_results.append(correct_formula / NUM_TESTS)

    # Тестирование эталонных эталонах без шума
    correct_neuro_no_noise = 0
    correct_formula_no_noise = 0

    for _ in range(NUM_TESTS):
        # Используем эталонный эталон без шума
        pattern = matrix[TEST_PATTERN_INDEX]

        # Предсказание с использованием нейронной сети
        predicted_idx = fcn_net.predict(matrix, pattern)
        if predicted_idx == TEST_PATTERN_INDEX:
            correct_neuro_no_noise += 1

        # Предсказание с использованием формулы
        formula_idx = calculate_formula_prediction(matrix, pattern)
        if formula_idx == TEST_PATTERN_INDEX:
            correct_formula_no_noise += 1

    accuracy_neuro_no_noise = correct_neuro_no_noise / NUM_TESTS
    accuracy_formula_no_noise = correct_formula_no_noise / NUM_TESTS

    return (
        q_values,
        neuro_results,
        formula_results,
        accuracy_neuro_no_noise,
        accuracy_formula_no_noise,
    )


def run_full_experiment():
    """
    Проведение экспериментов для всех конфигураций рельефа.
    Также отображает в виде звездочки и точки эталонный рельеф без шума.
    """
    # Создание словаря для хранения рельефов по размерам
    terrains_dict = {}

    for num_patterns in PATTERN_SIZES:
        for num_units in UNIT_SIZES:
            terrains_list = []
            for terrain_idx in range(NUM_TERRAINS_PER_SIZE):
                # Генерация рельефа с различными seed для разнообразия
                terrain = TerrainGenerator(
                    num_patterns, num_units, seed=SEED + terrain_idx
                )
                terrains_list.append(terrain)

                # Вывод информации о созданном рельефе
                print(f"\n{'=' * 60}")
                print(
                    f"Рельеф {terrain_idx + 1}/{NUM_TERRAINS_PER_SIZE} для размера {num_patterns}x{num_units}:"
                )
                print(f"{'=' * 60}")
                terrain.print_matrix()

            terrains_dict[(num_patterns, num_units)] = terrains_list

    # Визуализация тепловых карт (по одному рельефу для каждого размера)
    plot_terrain_heatmaps(terrains_dict)

    # Проведение экспериментов и построение графиков точности
    plt.figure(figsize=(20, 15))

    # Создание отдельного графика для результатов без шума
    # plt_no_noise = plt.figure(figsize=(15, 10))
    # ax_no_noise = plt_no_noise.add_subplot(111)

    # Массивы для хранения результатов без шума
    neuro_no_noise_results = {}
    formula_no_noise_results = {}

    for i, num_patterns in enumerate(PATTERN_SIZES):
        for j, num_units in enumerate(UNIT_SIZES):
            idx = i * len(UNIT_SIZES) + j
            ax = plt.subplot(3, 3, idx + 1)

            # Получение всех рельефов для текущего размера
            terrains_list = terrains_dict[(num_patterns, num_units)]

            # Массивы для хранения результатов по всем рельефам
            all_neuro_results = []
            all_formula_results = []
            all_neuro_no_noise = []
            all_formula_no_noise = []

            # Проведение экспериментов для каждого рельефа
            for terrain in terrains_list:
                (
                    q_values,
                    neuro_results,
                    formula_results,
                    neuro_no_noise,
                    formula_no_noise,
                ) = run_single_experiment(terrain)
                all_neuro_results.append(neuro_results)
                all_formula_results.append(formula_results)
                all_neuro_no_noise.append(neuro_no_noise)
                all_formula_no_noise.append(formula_no_noise)

            # Усреднение результатов по всем рельефам
            avg_neuro = np.mean(all_neuro_results, axis=0)
            avg_formula = np.mean(all_formula_results, axis=0)

            # Усредненные результаты для эталонных эталонов без шума
            avg_neuro_no_noise = np.mean(all_neuro_no_noise)
            avg_formula_no_noise = np.mean(all_formula_no_noise)

            # Сохранение результатов без шума для отдельного графика
            neuro_no_noise_results[f"{num_patterns}x{num_units}"] = avg_neuro_no_noise
            formula_no_noise_results[f"{num_patterns}x{num_units}"] = (
                avg_formula_no_noise
            )

            # Построение графиков усредненных результатов с зашумленными данными
            ax.plot(q_values, avg_neuro, "o-", label="FCN (с шумом)")
            ax.plot(q_values, avg_formula, "*-", label="Formula (с шумом)")

            # Добавление точек "бесконечность" для эталонных эталонов без шума
            # Размещаем их справа от всех точек с q-значениями
            max_q = max(q_values) if q_values else 10
            ax.plot(
                max_q * 1.1,
                avg_neuro_no_noise,
                "*",
                markersize=10,
                label="FCN (без шума, q=∞)",
            )
            ax.plot(
                max_q * 1.1,
                avg_formula_no_noise,
                "s",
                markersize=8,
                label="Formula (без шума, q=∞)",
            )

            ax.set_title(
                f"{num_patterns}x{num_units} Matrix (avg of {NUM_TERRAINS_PER_SIZE} terrains)"
            )
            ax.set_xlabel("Signal/Noise (q)")
            ax.set_ylabel("Recognition Probability")
            ax.legend()
            ax.grid()

            # Устанавливаем пределы по оси X, чтобы точки "бесконечность" были видны
            ax.set_xlim(0, max_q * 1.2)

    plt.tight_layout()
    plt.savefig("experiment_results.png")
    plt.show()


if __name__ == "__main__":
    run_full_experiment()
