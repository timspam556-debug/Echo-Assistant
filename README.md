# Echo Assistant

Исследовательский прототип для просмотра ЭхоКГ, сегментации, ручной правки масок и геометрических измерений. Качество моделей на внешних исследованиях пока не подтверждено.

## Запуск GUI

```powershell
cd 'C:\Users\username\Echo-Assistant'
python -m pip install -r requirements/gui.txt
python echo_gui.py
```

GUI в одном окне с режимами «Рабочая панель» / «Видео и архивы»: видео и снимки, последовательности NIfTI и поддерживаемые DICOM, выбор кадров,
маски и метки, калибровка, расстояния и площади, сохранение работы и эталоны EchoNet.
См. [руководство GUI](docs/GUI.md): адаптивная панель инструментов, выбор папки данных Echo Ai и полноэкранная демонстрация по F11.
Режим измерений: обратимая нормализация масок, площадь и периметр камер, экспорт CSV/JSON.

Просмотр видео с ConvLSTM и исходного CardiacUDC прямо из `.z01`–`.z06`: `python echo_sequence_viewer.py`. [Инструкция](docs/SEQUENCE_VIEWER.md).

## Структура

```text
echo_gui.py            запуск панели (можно из IDE)
src/echo_ai/           основной Python-код: модели, данные, функции ошибки, GUI
scripts/data/         подготовка, заполнение и отбор данных
scripts/training/     запуск обучения и диагностических экспериментов
scripts/review/       просмотр датасетов и проверка предсказаний
requirements/         зависимости: gui.txt и training.txt
docs/                 инструкции и проектные документы
models/               только явно выбранные актуальные веса
outputs/training/     будущие запуски: binary, multiclass, overfit
artifacts/legacy/     прежняя C++-сборка и исполняемые файлы (не часть Python GUI)
```

## Модели и данные

Все прежние веса вместе с журналами и конфигурациями перенесены в
`C:\Users\username\Echo Ai\dataset\model_archive\retired_*`.
Архив содержит `moves.json` с исходными и новыми путями и `weights.json` с SHA-256.
Встроенные пути внутри старых checkpoints и логов сохранены как исторические данные.
Архивные модели не появляются автоматически в GUI. Диагностические модели overfit
тоже исключены из автоматического списка. При необходимости любую модель можно
выбрать вручную. Сейчас список актуальных моделей пуст.

Датасеты остаются в `C:\Users\username\Echo Ai\dataset`, исходники не изменены.

## Скрипты (запуск из корня)

| Назначение | Файл |
|---|---|
| Подготовка CardiacUDC | `scripts/data/prepare_cardiacudc.py` |
| Заполнение масок | `scripts/data/fill_cardiacudc.py` |
| Отбор проверенных кадров | `scripts/data/select_reviewed_cardiacudc.py` |
| Бинарное обучение CAMUS | `scripts/training/train.py` |
| Дообучение четырёх классов | `scripts/training/train_cardiacudc.py` |
| Диагностическое запоминание | `scripts/training/test_overfit_cardiacudc.py` |
| Просмотр CardiacUDC | `scripts/review/view_cardiacudc.py` |
| Проверка бинарной модели | `scripts/review/check_model.py` |
| Проверка четырёх классов | `scripts/review/check_cardiacudc_model.py` |

Для многоклассового дообучения и диагностики теперь обязательно указывать
`--checkpoint "полный путь к выбранным бинарным весам"`. Старые веса не используются
молча. Архитектура и функции ошибки при этой уборке не изменялись.

## Документация

- [GUI](docs/GUI.md)
- [Обучение](docs/TRAINING.md)
- [Подготовка CardiacUDC](docs/PREPARE_CARDIACUDC.md)
- [ТЗ](docs/ТЗ.md), [план обработки](docs/PIPELINE.md)
- [Изначальное видение проекта](docs/PROJECT_VISION.md) — исторический план, не список реализованных возможностей.

При реорганизации обучение, GUI и тесты не запускались по просьбе пользователя.
Перенос весов проверен по SHA-256. Старые команды из истории чата без `scripts/...`
и со старыми именами requirements больше не применяются.

## Новый эксперимент LV-400
Подготовка CAMUS + EchoNet (400 кадров) и новое бинарное обучение: [инструкция](docs/MIXED_LV.md). CardiacUDC исключён из текущего эксперимента; исходные данные сохранены. Для просмотра исходных масок без весов: `python scripts/review/check_cardiacudc_model.py --labels-only`.


Исследовательская 3D U-Net по окну видео: [описание и команда запуска](docs/UNET3D.md).
