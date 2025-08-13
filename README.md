# LLM AI Talent Hub Assistant

### Парсинг данных

Сбор HTML + PDF. Обработка HTML с помощью BeatifulSoup, а PDF с помощью pdfplumber. Сырые данные готовы.

### Предобработка текста

Чанкование документов с перекрытием. Fallback на случай, если ассистент не смог дать ответ.

### Поиск ответов

TF-IDF предобраотка с проверкой на релевантность вопроса и ответ от LLM на основе контекста.

### LLM

Развернул LLM с помощью Ollama.

### Запуск

```
# Индексация (обязательно первый запуск)
python bot.py crawl \
  --program-urls "https://abit.itmo.ru/program/master/ai" "https://abit.itmo.ru/program/master/ai_product"

# Простой режим вопросов
python bot.py chat

# LLM-режим (требуется Ollama)
python bot.py llm_chat --model mistral-nemo:12b
```
