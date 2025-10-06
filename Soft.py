# Soft.py
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib import colors
from PyQt5.QtWidgets import (QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, 
                             QHBoxLayout, QComboBox, QSlider, QLabel, QPushButton, 
                             QGroupBox, QSpinBox, QDoubleSpinBox, QFileDialog, QMessageBox,
                             QSplitter, QSizePolicy, QCheckBox, QLineEdit, QScrollArea,
                             QGridLayout, QFrame, QDialog, QDialogButtonBox, QInputDialog)
from PyQt5.QtCore import Qt, QSize, QThread, pyqtSignal
import json
import pickle
from datetime import datetime
import os
import time

# Импортируем ваши модули
from terrain_generator import TerrainGenerator
from models import FCNTerrainMatcher
from metrics import calculate_formula_prediction, calculate_q_values
from config import *

# Модифицируем TerrainGenerator для поддержки параметра lambda и seed
class TerrainGenerator(TerrainGenerator):
    def __init__(self, num_patterns, num_units, lambda_val, seed=SEED):
        self.num_patterns = num_patterns
        self.num_units = num_units
        self.min_val = MIN_VAL
        self.max_val = MAX_VAL
        self.matrix = self.generate_terrain(
            size=(num_patterns, num_units),
            lambda_=lambda_val,
            noise_scale=NOISE_SCALE,
            seed=seed
        )

# Поток для выполнения эксперимента в фоне
class ExperimentThread(QThread):
    progress = pyqtSignal(int, str)  # прогресс и сообщение
    finished = pyqtSignal(dict)  # результаты эксперимента
    error = pyqtSignal(str)  # сообщение об ошибке
    
    def __init__(self, params, terrain):
        super().__init__()
        self.params = params
        self.terrain = terrain
        self._is_running = True
        
    def stop(self):
        self._is_running = False
        
    def run(self):
        try:
            self.progress.emit(0, "Подготовка к эксперименту...")
            
            if not self._is_running:
                return
                
            matrix = self.terrain.get_matrix()
            self.progress.emit(10, "Инициализация нейронной сети...")
            
            # Обновляем конфигурацию для эксперимента
            global MIN_VAL, MAX_VAL, NOISE_SCALE, EPOCHS, LEARNING_RATE, TEST_PATTERN_INDEX, NUM_TESTS
            MIN_VAL = self.params['min_val']
            MAX_VAL = self.params['max_val']
            NOISE_SCALE = self.params['noise_scale']
            EPOCHS = self.params['epochs']
            LEARNING_RATE = self.params['learning_rate']
            TEST_PATTERN_INDEX = self.params['test_pattern_index']
            NUM_TESTS = self.params['num_tests']
            
            # Инициализация нейронной сети
            fcn_net = FCNTerrainMatcher(self.params['num_units'])
            
            if not self._is_running:
                return
                
            self.progress.emit(20, "Обучение нейронной сети...")
            
            # Обучение нейронной сети
            fcn_net.train_network(matrix)
            
            if not self._is_running:
                return
                
            self.progress.emit(50, "Вычисление отношений сигнал/шум...")
            
            # Вычисление отношений сигнал/шум
            q_values = calculate_q_values()
            
            # Проведение тестов для каждого уровня шума
            neuro_results = []
            formula_results = []
            
            for i, noise_level in enumerate(NOISE_LEVELS):
                if not self._is_running:
                    return
                    
                progress = 50 + int(40 * (i / len(NOISE_LEVELS)))
                self.progress.emit(progress, f"Тестирование с шумом {noise_level}...")
                
                correct_neuro = 0
                correct_formula = 0
                
                for _ in range(NUM_TESTS):
                    if not self._is_running:
                        return
                        
                    # Добавление шума к тестовому паттерну
                    noisy_pattern = self.terrain.add_noise(TEST_PATTERN_INDEX, noise_level)
                    
                    # Предсказание с использованием нейронной сети
                    predicted_idx = fcn_net.predict(matrix, noisy_pattern)
                    if predicted_idx == TEST_PATTERN_INDEX:
                        correct_neuro += 1
                        
                    # Предсказание с использованием формулы
                    formula_idx = calculate_formula_prediction(matrix, noisy_pattern)
                    if formula_idx == TEST_PATTERN_INDEX:
                        correct_formula += 1
                
                neuro_results.append(correct_neuro / NUM_TESTS)
                formula_results.append(correct_formula / NUM_TESTS)
            
            if not self._is_running:
                return
                
            self.progress.emit(90, "Тестирование без шума...")
            
            # Тестирование на эталонных паттернах без шума
            correct_neuro_no_noise = 0
            correct_formula_no_noise = 0
            
            for _ in range(NUM_TESTS):
                if not self._is_running:
                    return
                    
                # Используем эталонный паттерн без шума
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
            
            # Сохраняем результаты
            exp_id = f"{self.params['exp_name']}_{self.params['num_patterns']}x{self.params['num_units']}_λ{self.params['lambda_val']}_seed{self.params['seed_val']}"
            
            results = {
                'terrain': self.terrain,
                'matrix': matrix,
                'exp_id': exp_id,
                'q_values': q_values,
                'neuro_results': neuro_results,
                'formula_results': formula_results,
                'neuro_no_noise': accuracy_neuro_no_noise,
                'formula_no_noise': accuracy_formula_no_noise,
                'params': self.params
            }
            
            self.progress.emit(100, "Эксперимент завершен!")
            self.finished.emit(results)
            
        except Exception as e:
            self.error.emit(str(e))

class TerrainParametersDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Параметры рельефа")
        self.setModal(True)
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Создаем вкладки для параметров
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        
        # Вкладка основных параметров
        self.basic_tab = QWidget()
        self.tabs.addTab(self.basic_tab, "Основные параметры")
        self.setup_basic_tab()
        
        # Вкладка параметров рельефа
        self.terrain_tab = QWidget()
        self.tabs.addTab(self.terrain_tab, "Параметры рельефа")
        self.setup_terrain_tab()
        
        # Кнопки диалога
        self.button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)
        
    def setup_basic_tab(self):
        layout = QGridLayout(self.basic_tab)
        
        # Название рельефа
        layout.addWidget(QLabel("Название рельефа:"), 0, 0)
        self.terrain_name_edit = QLineEdit()
        self.terrain_name_edit.setText("Рельеф_1")
        layout.addWidget(self.terrain_name_edit, 0, 1)
        
        # Количество паттернов
        layout.addWidget(QLabel("Количество 'эталонов':"), 1, 0)
        self.pattern_size_combo = QComboBox()
        self.pattern_size_combo.addItems([str(size) for size in PATTERN_SIZES])
        layout.addWidget(self.pattern_size_combo, 1, 1)
        
        # Количество точек
        layout.addWidget(QLabel("Количество отсчетов:"), 2, 0)
        self.unit_size_combo = QComboBox()
        self.unit_size_combo.addItems([str(size) for size in UNIT_SIZES])
        layout.addWidget(self.unit_size_combo, 2, 1)
        
        # Длина корреляции
        layout.addWidget(QLabel("Длина корреляции:"), 3, 0)
        self.lambda_spin = QDoubleSpinBox()
        self.lambda_spin.setRange(0.1, 100.0)
        self.lambda_spin.setValue(LAMBDA)
        self.lambda_spin.setSingleStep(0.5)
        layout.addWidget(self.lambda_spin, 3, 1)
        
        # SEED
        layout.addWidget(QLabel("SEED:"), 4, 0)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 1000000)
        self.seed_spin.setValue(SEED)
        layout.addWidget(self.seed_spin, 4, 1)
        
        # Добавляем растягивающийся элемент для выравнивания
        layout.setRowStretch(5, 1)
        
    def setup_terrain_tab(self):
        layout = QGridLayout(self.terrain_tab)
        
        # Минимальная высота
        layout.addWidget(QLabel("Минимальная высота:"), 0, 0)
        self.min_val_spin = QDoubleSpinBox()
        self.min_val_spin.setRange(-1000, 1000)
        self.min_val_spin.setValue(MIN_VAL)
        layout.addWidget(self.min_val_spin, 0, 1)
        
        # Максимальная высота
        layout.addWidget(QLabel("Максимальная высота:"), 1, 0)
        self.max_val_spin = QDoubleSpinBox()
        self.max_val_spin.setRange(-1000, 1000)
        self.max_val_spin.setValue(MAX_VAL)
        layout.addWidget(self.max_val_spin, 1, 1)
        
        # Масштаб шума
        layout.addWidget(QLabel("Масштаб шума:"), 2, 0)
        self.noise_scale_spin = QDoubleSpinBox()
        self.noise_scale_spin.setRange(0.1, 100.0)
        self.noise_scale_spin.setValue(NOISE_SCALE)
        layout.addWidget(self.noise_scale_spin, 2, 1)
        
        layout.setRowStretch(3, 1)
        
    def get_parameters(self):
        """Возвращает параметры рельефа в виде словаря"""
        return {
            'terrain_name': self.terrain_name_edit.text(),
            'num_patterns': int(self.pattern_size_combo.currentText()),
            'num_units': int(self.unit_size_combo.currentText()),
            'lambda_val': self.lambda_spin.value(),
            'seed_val': self.seed_spin.value(),
            'min_val': self.min_val_spin.value(),
            'max_val': self.max_val_spin.value(),
            'noise_scale': self.noise_scale_spin.value()
        }

class ExperimentParametersDialog(QDialog):
    def __init__(self, available_terrains, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Параметры эксперимента")
        self.setModal(True)
        self.available_terrains = available_terrains
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Создаем вкладки для параметров
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        
        # Вкладка основных параметров
        self.basic_tab = QWidget()
        self.tabs.addTab(self.basic_tab, "Основные параметры")
        self.setup_basic_tab()
        
        # Вкладка параметров эксперимента
        self.experiment_tab = QWidget()
        self.tabs.addTab(self.experiment_tab, "Параметры эксперимента")
        self.setup_experiment_tab()
        
        # Кнопки диалога
        self.button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)
        
    def setup_basic_tab(self):
        layout = QGridLayout(self.basic_tab)
        
        # Название эксперимента
        layout.addWidget(QLabel("Название эксперимента:"), 0, 0)
        self.exp_name_edit = QLineEdit()
        self.exp_name_edit.setText("Эксперимент_1")
        layout.addWidget(self.exp_name_edit, 0, 1)
        
        # Выбор рельефа
        layout.addWidget(QLabel("Выберите рельеф:"), 1, 0)
        self.terrain_combo = QComboBox()
        for terrain_data in self.available_terrains:
            self.terrain_combo.addItem(terrain_data['name'], terrain_data)
        layout.addWidget(self.terrain_combo, 1, 1)
        
        layout.setRowStretch(2, 1)
        
    def setup_experiment_tab(self):
        layout = QGridLayout(self.experiment_tab)
        
        # Количество эпох
        layout.addWidget(QLabel("Количество эпох:"), 0, 0)
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 10000)
        self.epochs_spin.setValue(EPOCHS)
        layout.addWidget(self.epochs_spin, 0, 1)
        
        # Скорость обучения
        layout.addWidget(QLabel("Скорость обучения:"), 1, 0)
        self.learning_rate_spin = QDoubleSpinBox()
        self.learning_rate_spin.setRange(0.00001, 1.0)
        self.learning_rate_spin.setValue(LEARNING_RATE)
        self.learning_rate_spin.setDecimals(5)
        layout.addWidget(self.learning_rate_spin, 1, 1)
        
        # Индекс тестового паттерна
        layout.addWidget(QLabel("Индекс тестового эталона:"), 2, 0)
        self.test_pattern_spin = QSpinBox()
        self.test_pattern_spin.setRange(0, 100)
        self.test_pattern_spin.setValue(TEST_PATTERN_INDEX)
        layout.addWidget(self.test_pattern_spin, 2, 1)
        
        # Количество тестов
        layout.addWidget(QLabel("Количество тестов:"), 3, 0)
        self.num_tests_spin = QSpinBox()
        self.num_tests_spin.setRange(1, 10000)
        self.num_tests_spin.setValue(NUM_TESTS)
        layout.addWidget(self.num_tests_spin, 3, 1)
        
        layout.setRowStretch(4, 1)
        
    def get_parameters(self):
        """Возвращает все параметры в виде словаря"""
        selected_terrain = self.terrain_combo.currentData()
        
        return {
            'exp_name': self.exp_name_edit.text(),
            'terrain_name': selected_terrain['name'],
            'num_patterns': selected_terrain['num_patterns'],
            'num_units': selected_terrain['num_units'],
            'lambda_val': selected_terrain['lambda_val'],
            'seed_val': selected_terrain['seed_val'],
            'min_val': selected_terrain['min_val'],
            'max_val': selected_terrain['max_val'],
            'noise_scale': selected_terrain['noise_scale'],
            'epochs': self.epochs_spin.value(),
            'learning_rate': self.learning_rate_spin.value(),
            'test_pattern_index': self.test_pattern_spin.value(),
            'num_tests': self.num_tests_spin.value()
        }

class PlotWindow(QMainWindow):
    def __init__(self, parent=None, title="График"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setGeometry(100, 100, 1000, 700)
        
        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Панель инструментов
        toolbar_layout = QHBoxLayout()
        self.save_btn = QPushButton("Сохранить график")
        self.save_btn.clicked.connect(self.save_plot)
        toolbar_layout.addWidget(self.save_btn)
        
        self.close_btn = QPushButton("Закрыть")
        self.close_btn.clicked.connect(self.close)
        toolbar_layout.addWidget(self.close_btn)
        
        toolbar_layout.addStretch()
        layout.addLayout(toolbar_layout)
        
        # Canvas для отображения
        self.canvas = FigureCanvas(Figure(figsize=(10, 8)))
        layout.addWidget(self.canvas)
        
    def save_plot(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Сохранить график", "", 
            "PNG Files (*.png);;JPEG Files (*.jpg);;PDF Files (*.pdf);;All Files (*)", options=options
        )
        
        if file_name:
            self.canvas.figure.savefig(file_name, dpi=300, bbox_inches='tight')
            QMessageBox.information(self, "Успех", "График успешно сохранен")

class TerrainPlotWindow(PlotWindow):
    def __init__(self, terrain_matrix, title="Тепловая карта рельефа", parent=None):
        super().__init__(parent, title)
        self.plot_terrain(terrain_matrix, title)
        
    def plot_terrain(self, matrix, title):
        self.canvas.figure.clear()
        ax = self.canvas.figure.add_subplot(111)
        
        # Создаем новое изображение
        im = ax.imshow(matrix, cmap='terrain', aspect='auto')
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Отсчеты рельефа', fontsize=10)
        ax.set_ylabel('Индекс эталона', fontsize=10)
        
        # Создаем colorbar
        self.canvas.figure.colorbar(im, ax=ax, label='Высота')
        
        # Настраиваем размер шрифта подписей
        ax.tick_params(axis='both', which='major', labelsize=9)
        
        self.canvas.figure.tight_layout()
        self.canvas.draw()

class ResultsPlotWindow(PlotWindow):
    def __init__(self, title="Результаты экспериментов", parent=None):
        super().__init__(parent, title)
        self.results_data = {}  # {experiment_id: {data}}
        self.visible_experiments = set()
        self.neuro_visible = True
        self.formula_visible = True
        self.experiment_checkboxes = {}  # Словарь чекбоксов экспериментов
        
        # Панель управления видимостью
        self.setup_control_panel()
        
    def setup_control_panel(self):
        # Получаем layout центрального виджета
        central_layout = self.centralWidget().layout()
        
        # Создаем панель управления
        control_frame = QFrame()
        control_frame.setFrameStyle(QFrame.StyledPanel)
        control_layout = QVBoxLayout(control_frame)
        
        # Верхняя панель: видимость типов данных
        visibility_layout = QHBoxLayout()
        
        self.neuro_visible_cb = QCheckBox("Показывать нейросеть")
        self.neuro_visible_cb.setChecked(True)
        self.neuro_visible_cb.stateChanged.connect(self.update_plot)
        visibility_layout.addWidget(self.neuro_visible_cb)
        
        self.formula_visible_cb = QCheckBox("Показывать формулу")
        self.formula_visible_cb.setChecked(True)
        self.formula_visible_cb.stateChanged.connect(self.update_plot)
        visibility_layout.addWidget(self.formula_visible_cb)
        
        visibility_layout.addStretch()
        
        # Кнопки управления экспериментами
        buttons_layout = QHBoxLayout()
        
        self.show_all_btn = QPushButton("Показать все")
        self.show_all_btn.clicked.connect(self.show_all_experiments)
        buttons_layout.addWidget(self.show_all_btn)
        
        self.hide_all_btn = QPushButton("Скрыть все")
        self.hide_all_btn.clicked.connect(self.hide_all_experiments)
        buttons_layout.addWidget(self.hide_all_btn)
        
        self.clear_btn = QPushButton("Очистить график")
        self.clear_btn.clicked.connect(self.clear_plot)
        buttons_layout.addWidget(self.clear_btn)
        
        buttons_layout.addStretch()
        
        # Прокручиваемая область для чекбоксов экспериментов
        self.experiments_scroll = QScrollArea()
        self.experiments_scroll.setWidgetResizable(True)
        self.experiments_content = QWidget()
        self.experiments_layout = QVBoxLayout(self.experiments_content)
        self.experiments_scroll.setWidget(self.experiments_content)
        
        # Добавляем все элементы в основной layout
        control_layout.addLayout(visibility_layout)
        control_layout.addLayout(buttons_layout)
        control_layout.addWidget(QLabel("Выберите эксперименты для отображения:"))
        control_layout.addWidget(self.experiments_scroll)
        
        # Вставляем панель управления после тулбара
        central_layout.insertWidget(1, control_frame)
        
    def add_experiment(self, experiment_id, data):
        self.results_data[experiment_id] = data
        
        # Создаем чекбокс для эксперимента, если его еще нет
        if experiment_id not in self.experiment_checkboxes:
            checkbox = QCheckBox(experiment_id)
            checkbox.setChecked(True)
            checkbox.stateChanged.connect(self.update_plot)
            self.experiment_checkboxes[experiment_id] = checkbox
            self.experiments_layout.addWidget(checkbox)
            
            self.visible_experiments.add(experiment_id)
            self.update_plot()
        
    def update_plot(self):
        # Обновляем видимость типов данных
        self.neuro_visible = self.neuro_visible_cb.isChecked()
        self.formula_visible = self.formula_visible_cb.isChecked()
        
        # Обновляем видимые эксперименты
        self.visible_experiments.clear()
        for exp_id, checkbox in self.experiment_checkboxes.items():
            if checkbox.isChecked():
                self.visible_experiments.add(exp_id)
        
        self.canvas.figure.clear()
        ax = self.canvas.figure.add_subplot(111)
        
        # Рисуем только видимые эксперименты
        for exp_id in self.visible_experiments:
            if exp_id in self.results_data:
                data = self.results_data[exp_id]
                
                # Основные графики с шумом (нейросеть)
                if self.neuro_visible:
                    ax.plot(data['q_values'], data['neuro_results'], 'o-', 
                            label=f'{exp_id} - FCN (с шумом)', markersize=4)
                
                # Основные графики с шумом (формула)
                if self.formula_visible:
                    ax.plot(data['q_values'], data['formula_results'], '*-', 
                            label=f'{exp_id} - КЭА (с шумом)', markersize=4)
                
                # Точки без шума (размещаем с разным смещением по x)
                if data['q_values']:
                    max_q = max(data['q_values'])
                    if self.neuro_visible:
                        ax.plot(max_q * 1.1, data['neuro_no_noise'], '*', 
                                markersize=8, label=f'{exp_id} - FCN (без шума, q=∞)')
                    if self.formula_visible:
                        ax.plot(max_q * 1.2, data['formula_no_noise'], 's', 
                                markersize=6, label=f'{exp_id} - КЭА (без шума, q=∞)')
        
        ax.set_title("Сравнение результатов экспериментов", fontsize=12)
        ax.set_xlabel('Отношение сигнал/шум (q)', fontsize=10)
        ax.set_ylabel('Вероятность распознавания', fontsize=10)
        ax.tick_params(axis='both', which='major', labelsize=9)
        
        # Размещаем легенду снаружи графика, если есть много экспериментов
        n_experiments = len(self.visible_experiments)
        if n_experiments > 0:
            if n_experiments > 3:
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
            else:
                ax.legend(fontsize=9)
            
        ax.grid(True)
        self.canvas.figure.tight_layout()
        self.canvas.draw()
        
    def show_all_experiments(self):
        for checkbox in self.experiment_checkboxes.values():
            checkbox.setChecked(True)
        self.update_plot()
        
    def hide_all_experiments(self):
        for checkbox in self.experiment_checkboxes.values():
            checkbox.setChecked(False)
        self.update_plot()
        
    def clear_plot(self):
        self.results_data = {}
        self.visible_experiments = set()
        
        # Удаляем все чекбоксы
        for checkbox in self.experiment_checkboxes.values():
            self.experiments_layout.removeWidget(checkbox)
            checkbox.deleteLater()
        self.experiment_checkboxes = {}
        
        self.update_plot()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Анализ рельефа местности")
        self.setGeometry(100, 100, 600, 500)
        
        # Словарь для хранения сгенерированных рельефов
        self.terrains = {}  # {name: terrain_data}
        
        # Словарь для хранения всех экспериментов
        self.all_experiments = {}  # {exp_id: experiment_data}
        
        # Окна для графиков
        self.terrain_plot_windows = []  # Список окон с рельефами
        self.results_plot_window = None
        
        # Поток эксперимента
        self.experiment_thread = None
        
        # Инициализация UI
        self.init_ui()
        
    def init_ui(self):
        # Создаем центральный виджет и основной layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Заголовок
        title_label = QLabel("Сравнение методов наведения")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-size: 18pt; font-weight: bold; margin: 20px;")
        layout.addWidget(title_label)
        
        # Описание
        desc_label = QLabel(
            "Данное приложение позволяет генерировать рельефы местности\n"
            "и проводить эксперименты по их распознаванию с помощью\n"
            "нейронных сетей и КЭА."
        )
        desc_label.setAlignment(Qt.AlignCenter)
        desc_label.setStyleSheet("margin: 10px;")
        layout.addWidget(desc_label)
        
        # Прогресс-бар
        self.progress_bar = QLabel("Готово к работе")
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setStyleSheet("background-color: #f0f0f0; padding: 5px; border: 1px solid #ccc;")
        layout.addWidget(self.progress_bar)
        
        # Кнопки управления
        button_layout = QVBoxLayout()
        
        # Кнопка генерации рельефа
        self.generate_terrain_btn = QPushButton("Генерация рельефа")
        self.generate_terrain_btn.clicked.connect(self.generate_terrain)
        self.generate_terrain_btn.setStyleSheet("font-size: 12pt; padding: 10px;")
        button_layout.addWidget(self.generate_terrain_btn)
        
        # Кнопка запуска эксперимента
        self.run_experiment_btn = QPushButton("Запуск эксперимента")
        self.run_experiment_btn.clicked.connect(self.run_experiment)
        self.run_experiment_btn.setEnabled(False)  # Изначально отключена
        self.run_experiment_btn.setStyleSheet("font-size: 12pt; padding: 10px;")
        button_layout.addWidget(self.run_experiment_btn)
        
        # Кнопка остановки эксперимента
        self.stop_btn = QPushButton("Остановить эксперимент")
        self.stop_btn.clicked.connect(self.stop_experiment)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("font-size: 12pt; padding: 10px; background-color: #ffcccc;")
        button_layout.addWidget(self.stop_btn)
        
        # Кнопка открытия окна с рельефом
        self.show_terrain_btn = QPushButton("Показать рельеф")
        self.show_terrain_btn.clicked.connect(self.show_terrain_plot)
        self.show_terrain_btn.setEnabled(False)
        button_layout.addWidget(self.show_terrain_btn)
        
        # Кнопка открытия окна с результатами
        self.show_results_btn = QPushButton("Показать результаты распознавания")
        self.show_results_btn.clicked.connect(self.show_results_plot)
        self.show_results_btn.setEnabled(False)
        button_layout.addWidget(self.show_results_btn)
        
        # Кнопка показа всех рельефов
        self.all_terrains_btn = QPushButton("Показать все рельефы")
        self.all_terrains_btn.clicked.connect(self.show_all_terrains)
        self.all_terrains_btn.setEnabled(False)
        button_layout.addWidget(self.all_terrains_btn)
        
        layout.addLayout(button_layout)
        
        # Добавляем растягивающийся элемент для выравнивания
        layout.addStretch()
        
        # Статус бар
        self.statusBar().showMessage("Готово к работе")
        
    def generate_terrain(self):
        dialog = TerrainParametersDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            params = dialog.get_parameters()
            
            # Генерируем рельеф
            try:
                terrain = TerrainGenerator(
                    params['num_patterns'], 
                    params['num_units'], 
                    params['lambda_val'], 
                    params['seed_val']
                )
                
                # Сохраняем рельеф
                terrain_name = params['terrain_name']
                self.terrains[terrain_name] = {
                    'name': terrain_name,
                    'terrain': terrain,
                    'matrix': terrain.get_matrix(),
                    'params': params
                }
                
                # Активируем кнопки
                self.run_experiment_btn.setEnabled(True)
                self.show_terrain_btn.setEnabled(True)
                self.all_terrains_btn.setEnabled(True)
                
                self.statusBar().showMessage(f"Рельеф '{terrain_name}' успешно сгенерирован!")
                QMessageBox.information(self, "Успех", f"Рельеф '{terrain_name}' успешно сгенерирован!")
                
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Ошибка при генерации рельефа: {str(e)}")
                self.statusBar().showMessage("Ошибка при генерации рельефа")
            
    def run_experiment(self):
        if not self.terrains:
            QMessageBox.warning(self, "Предупреждение", "Сначала сгенерируйте рельеф.")
            return
            
        # Получаем список доступных рельефов
        available_terrains = []
        for terrain_name, terrain_data in self.terrains.items():
            available_terrains.append({
                'name': terrain_name,
                'num_patterns': terrain_data['params']['num_patterns'],
                'num_units': terrain_data['params']['num_units'],
                'lambda_val': terrain_data['params']['lambda_val'],
                'seed_val': terrain_data['params']['seed_val'],
                'min_val': terrain_data['params']['min_val'],
                'max_val': terrain_data['params']['max_val'],
                'noise_scale': terrain_data['params']['noise_scale']
            })
        
        dialog = ExperimentParametersDialog(available_terrains, self)
        if dialog.exec_() == QDialog.Accepted:
            params = dialog.get_parameters()
            
            # Получаем выбранный рельеф
            terrain_name = params['terrain_name']
            terrain_data = self.terrains[terrain_name]
            terrain = terrain_data['terrain']
            
            # Активируем кнопку остановки, деактивируем кнопку запуска
            self.run_experiment_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.show_terrain_btn.setEnabled(False)
            self.show_results_btn.setEnabled(False)
            self.all_terrains_btn.setEnabled(False)
            
            # Создаем и запускаем поток эксперимента
            self.experiment_thread = ExperimentThread(params, terrain)
            self.experiment_thread.progress.connect(self.update_progress)
            self.experiment_thread.finished.connect(self.on_experiment_finished)
            self.experiment_thread.error.connect(self.on_experiment_error)
            self.experiment_thread.start()
            
    def stop_experiment(self):
        if self.experiment_thread and self.experiment_thread.isRunning():
            self.experiment_thread.stop()
            self.experiment_thread.wait(5000)  # Ждем завершения потока (макс 5 сек)
            if self.experiment_thread.isRunning():
                self.experiment_thread.terminate()
                self.experiment_thread.wait()
            self.experiment_thread = None
            self.update_progress(0, "Эксперимент остановлен")
            
            # Восстанавливаем кнопки
            self.run_experiment_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.show_terrain_btn.setEnabled(True)
            self.all_terrains_btn.setEnabled(True)
            
    def update_progress(self, value, message):
        self.progress_bar.setText(f"{message} ({value}%)")
        self.statusBar().showMessage(message)
        
    def on_experiment_finished(self, results):
        # Сохраняем результаты эксперимента
        exp_id = results['exp_id']
        self.all_experiments[exp_id] = results
        
        # Активируем кнопки
        self.run_experiment_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.show_terrain_btn.setEnabled(True)
        self.show_results_btn.setEnabled(True)
        self.all_terrains_btn.setEnabled(True)
        
        self.statusBar().showMessage(f"Эксперимент '{exp_id}' завершен успешно!")
        QMessageBox.information(self, "Успех", f"Эксперимент '{exp_id}' завершен успешно!")
        
    def on_experiment_error(self, error_msg):
        QMessageBox.critical(self, "Ошибка", f"Произошла ошибка при выполнении эксперимента: {error_msg}")
        self.statusBar().showMessage("Ошибка при выполнении эксперимента")
        
        # Восстанавливаем кнопки
        self.run_experiment_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.show_terrain_btn.setEnabled(True)
        self.all_terrains_btn.setEnabled(True)
            
    def show_terrain_plot(self):
        if not self.terrains:
            QMessageBox.warning(self, "Предупреждение", "Нет данных рельефа для отображения")
            return
            
        # Если есть несколько рельефов, показываем диалог выбора
        if len(self.terrains) > 1:
            terrain_names = list(self.terrains.keys())
            terrain_name, ok = QInputDialog.getItem(self, "Выбор рельефа", "Выберите рельеф:", terrain_names, 0, False)
            if not ok:
                return
        else:
            terrain_name = list(self.terrains.keys())[0]
            
        terrain_data = self.terrains[terrain_name]
        matrix = terrain_data['matrix']
        title = f"Рельеф: {terrain_name}"
        
        # Создаем новое окно для этого рельефа
        terrain_window = TerrainPlotWindow(matrix, title, self)
        self.terrain_plot_windows.append(terrain_window)
        terrain_window.show()
        
    def show_results_plot(self):
        if not self.all_experiments:
            QMessageBox.warning(self, "Предупреждение", "Нет данных экспериментов для отображения")
            return
            
        if self.results_plot_window is None:
            self.results_plot_window = ResultsPlotWindow("Результаты распознавания", self)
        
        # Добавляем все эксперименты в окно результатов
        for exp_id, experiment_data in self.all_experiments.items():
            self.results_plot_window.add_experiment(exp_id, experiment_data)
        
        self.results_plot_window.show()
        self.results_plot_window.raise_()
        
    def show_all_terrains(self):
        if not self.terrains:
            QMessageBox.warning(self, "Предупреждение", "Нет данных рельефов для отображения")
            return
            
        # Создаем отдельное окно для отображения всех рельефов
        all_terrains_window = PlotWindow(self, "Все сгенерированные рельефы")
        
        # Определяем сетку для отображения
        n = len(self.terrains)
        cols = 2
        rows = (n + cols - 1) // cols
        
        # Создаем подграфики
        fig = all_terrains_window.canvas.figure
        fig.clear()
        
        for i, (terrain_name, terrain_data) in enumerate(self.terrains.items()):
            ax = fig.add_subplot(rows, cols, i+1)
            matrix = terrain_data['matrix']
            
            im = ax.imshow(matrix, cmap='terrain', aspect='auto')
            ax.set_title(terrain_name, fontsize=10)
            ax.set_xlabel('Точки рельефа', fontsize=8)
            ax.set_ylabel('Индекс паттерна', fontsize=8)
            ax.tick_params(axis='both', which='major', labelsize=6)
            
            # Добавляем colorbar для каждого графика
            fig.colorbar(im, ax=ax, label='Высота')
        
        fig.tight_layout()
        all_terrains_window.canvas.draw()
        all_terrains_window.show()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())