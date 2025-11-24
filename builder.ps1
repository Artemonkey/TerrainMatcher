# Скрипт сборки TerraformMatcher на Windows.
# Сборка исполняемого фойла  клиентского приложения.

# Список входных параметров:
# 1) Имя входного фойла (напр. main.py, Soft.py и т.п.)
# 
Param(
    [string]$f
)

$script_name = $MyInvocation.MyCommand.Name
$DEFAULT_ENTRYPOINT = './Soft.py'

if (-not (Get-Command pyinstaller -ErrorAction SilentlyContinue)) {
    Write-Host "PyInstaller не найден в PATH. Установите его (pip install pyinstaller) 
    и повторите попытку." -ForegroundColor Red
    exit 1
}

# Определение точки входа
if ([string]::IsNullOrWhiteSpace($f)) {
    $f = $DEFAULT_ENTRYPOINT
    Write-Host "Используется точка входа по умолчанию: $DEFAULT_ENTRYPOINT"
    Write-Host "Изменить точку входа можно: .\$script_name -f <файл.py>"
}

# Проверка на существование пути до файла с точкой входа
if (-not (Test-Path -Path $f -PathType Leaf)) {
    Write-Host "Входной файл '$f' не существует. Убедитесь в правильности пути и повторите запуск." -ForegroundColor Red
    exit 1
}

Write-Host "Ожидайте сборку приложения..."
Write-Host "Выполняется: pyinstaller --windowed -F $f"

pyinstaller --windowed -F "$f"
# Сохранение статуса выполнения PyInstaller в переменную
$build_exit_code = $LASTEXITCODE

# Анализ кода возврата сборщика
switch ($build_exit_code) {
    0 {
        Write-Host "Приложение успешно собрано. Исполняемый файл добавлен в папку '.\dist'." -ForegroundColor Green
    }
    default {
        Write-Host "Ошибка при сборке приложения (код $build_exit_code). Проверьте установку PyInstaller и логи сборки." -ForegroundColor Red
        exit $build_exit_code
    }
}

exit 0
