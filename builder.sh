#!/bin/bash

# Скрипт сборки TerraformMatcher на Linux.
# Сборка исполняемого фойла клиентского приложения.


# Список входных параметров:
# 1) Имя входного фойла (напр. main.py, Soft.py и т.п.)
# 

DEFAULT_ENTRYPOINT='./Soft.py'
build_exit_code=1

# Проверка наличия PyInstaller
if ! command -v pyinstaller >/dev/null 2>&1; then
    printf "PyInstaller не найден в PATH. Установите его (pip install pyinstaller) и повторите попытку.\n"
    exit 1
fi

# Определение точки входа
if [[ $# -lt 1 || -z "${1:-}" ]]; then
    EXECUTABLE_ENTRYPOINT="$DEFAULT_ENTRYPOINT"
    printf \
    "Используется точка входа по умолчанию: ${DEFAULT_ENTRYPOINT}.\n
    Изменить точку входа можно при запуске этого скрипта: \n
    \t./$0 <файл.py>\n"
else
    # Запись точки входа основного приложения
    EXECUTABLE_ENTRYPOINT="$1"
fi

if [[ -f $EXECUTABLE_ENTRYPOINT ]]; then
    echo 'Ожидайте сборку приложения...'
    pyinstaller -F $EXECUTABLE_ENTRYPOINT
    # Сохранение статуса выполнения PyInstaller в переменную
    build_exit_code=$?
    # Для Linux нет опции --windowed/--noconsole, она актуальна только для Windows/macOS
else
    printf \
    "Входной файл ${EXECUTABLE_ENTRYPOINT} не существует. Убедитесь в правильности ввода \n
    и повторите запуск этого скрипта. Завершение работы.\n"
    exit 1
fi

# Анализ кода возврата сборщика
case "$build_exit_code" in
    0) echo -e "Приложение успешно собрано. Исполняемый файл добавлен в папку \"./dist\"\n"
    ;;
    *) printf "Ошибка при сборке приложения (код %s). Проверьте установку PyInstaller и логи сборки.\n" "$build_exit_code"
    exit "$build_exit_code"
    ;;
esac

exit 0
