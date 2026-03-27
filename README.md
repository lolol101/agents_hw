# Smart Assistant CLI

Интеллектуальный ассистент с поддержкой различных стилей общения, стратегий управления памятью и потоковой генерации ответов. Ассистент классифицирует запросы пользователя и генерирует соответствующие ответы с использованием LLM через Ollama.

## Особенности

-   **Классификация запросов**: Автоматическое определение типа запроса (вопрос, задача, small talk, жалоба, неизвестно)
-   **Множество характеров**:
    -   🤝 Friendly - дружелюбный и теплый
    -   💼 Professional - профессиональный и формальный
    -   😏 Sarcastic - саркастичный и ироничный
    -   🏴‍☠️ Pirate - пиратский стиль общения
-   **Стратегии управления памятью**:
    -   **Buffer** - хранение полной истории диалога
    -   **Summary** - суммаризация истории для экономии токенов
-   **Режимы вывода**:
    -   Потоковый (streaming) - посимвольная печать ответа
    -   Обычный - полный вывод ответа
-   **Fallback механизм**: Автоматическое переключение на резервную модель при ошибках
-   **Подсчет токенов**: Примерная оценка использованных токенов
-   **Оценка уверенности**: Модель возвращает уровень уверенности в ответе

## Требования

-   Python 3.12.7 и завсисимости из requirements.txt
-   [Ollama](https://ollama.ai/) установленный и запущенный
-   Модели в Ollama (рекомендуемые):
    -   `llama3.1:8b`
    -   `qwen2.5:7b-instruct`
    -   `qwen2.5:14b-instruct`

## Установка

1.  **Клонируйте репозиторий:**

```bash
git clone <repository-url>cd smart-assistant
```

2.  **Установите зависимости:**

```bash
pip install langchain langchain-openai pydantic tiktoken
```

3.  **Установите и запустите Ollama:**

```bash
# Установка Ollama (Linux/macOS)curl -fsSL https://ollama.ai/install.sh | sh# Запуск Ollamaollama serve# В другом терминале скачайте необходимые моделиollama pull llama3.1:8bollama pull qwen2.5:7b-instructollama pull qwen2.5:14b-instruct
```

## Конфигурация

### Модели по умолчанию

-   **Основная модель** (для генерации ответов): `qwen2.5:7b-instruct`
-   **Fallback модель**: `llama3.1:8b`
-   **Модель для классификации**: `qwen2.5:7b-instruct`

## Использование

### Базовый запуск

```bash
python main.py
```

### Запуск с параметрами

```bash
# С потоковым выводомpython main.py --streaming# С саркастичным характеромpython main.py --character sarcastic# С суммаризацией памятиpython main.py --memory summary# С конкретной модельюpython main.py --model qwen2.5:14b-instruct# Комбинированный запускpython main.py --streaming --character pirate --memory summary --model llama3.1:8b
```

## Аргументы командной строки

Аргумент

Сокращение

Описание

Возможные значения

По умолчанию

`--streaming`

`-s`

Включить потоковый режим вывода

-

`False`

`--no-streaming`

-

Отключить потоковый режим

-

-

`--character`

`-c`

Характер общения

`friendly`, `professional`, `sarcastic`, `pirate`

`friendly`

`--memory`

`-m`

Стратегия управления памятью

`buffer`, `summary`

`buffer`

`--model`

-

Имя модели для использования

Любая модель в Ollama

`qwen2.5:7b-instruct`

## Команды внутри ассистента

Во время работы ассистента доступны следующие команды:

Команда

Описание

Пример

`/help`

Показать справку

`/help`

`/clear`

Очистить историю диалога

`/clear`

`/character <name>`

Сменить характер общения

`/character sarcastic`

`/memory <strategy>`

Сменить стратегию памяти

`/memory summary`

`/status`

Показать текущие настройки

`/status`

`/quit`

Выйти из программы

`/quit`

## Архитектура

### Основные компоненты

1.  **SmartAssistantCLI** - главный класс приложения
2.  **MessagesMemoryManager** - управление историей диалога
3.  **Classifier** - классификация типов запросов
4.  **Assistant Chains** - цепочки генерации ответов для каждого типа запроса

### Процесс обработки запроса

```
User Input    ↓[Классификация] → Определение типа запроса    ↓[Выбор ассистента] → Выбор цепочки для типа запроса    ↓[Генерация] → Создание ответа с учетом:    - Характера    - Истории диалога    - Стратегии памяти    ↓[Вывод] → Потоковый или полный вывод    ↓[Обновление памяти] → Сохранение диалога
```

### Типы запросов

-   **question** - вопросы, требующие развернутого ответа
-   **task** - задачи, требующие выполнения действий
-   **small_talk** - светская беседа, приветствия
-   **complaint** - жалобы или негативные сообщения
-   **unknown** - неопределенные запросы

### Пример

```bash
$ python main.py --character pirate --memory summary> Hello![small_talk] Assistant: Arrr! Welcome aboard, me hearty! What treasure of knowledge be ye seekin' today?confidence: 0.88 | tokens: ~18> Tell me about functions[question] Assistant: Arr, functions be like treasure maps, me bucko! They show ye how to get from one place to another with yer code. Ye define 'em once and use 'em wherever ye need! A fine tool for any pirate coder!confidence: 0.85 | tokens: ~28
```