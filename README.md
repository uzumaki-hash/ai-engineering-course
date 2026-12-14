# ИИ в ПромТехе · практические занятия 1–10

Учебный проект на Python 3.11. Основа — шаблоны, контрольные вопросы и синтетические данные курса ГК «Цифра». Решения подготовлены с помощью Codex. Программа работает на учебных данных, не управляет оборудованием и не отправляет реальные заявки.

[Все решения вместе](https://github.com/uzumaki-hash/ai-engineering-course/tree/solutions) · [Запросы на проверку](https://github.com/uzumaki-hash/ai-engineering-course/pulls)

| Занятия | Ветка | Что проверяется |
|---|---|---|
| 1 | [module-00](https://github.com/uzumaki-hash/ai-engineering-course/tree/module-00/module_00) | Сравнение двух API по задержке и токенам |
| 2–3 | [module-01](https://github.com/uzumaki-hash/ai-engineering-course/tree/module-01/module_01) | Параметры запроса, учёт токенов, резервный провайдер |
| 4 | [module-02](https://github.com/uzumaki-hash/ai-engineering-course/tree/module-02/module_02) | Классификация и валидация заявок |
| 5–6 | [module-03](https://github.com/uzumaki-hash/ai-engineering-course/tree/module-03/module_03) | PDF, эмбеддинги, Qdrant и качество поиска |
| 7–8 | [module-04](https://github.com/uzumaki-hash/ai-engineering-course/tree/module-04/module_04) | Ответ по источникам, оценка и конфликт версий |
| 9–10 | [module-05](https://github.com/uzumaki-hash/ai-engineering-course/tree/module-05/module_05) | LCEL, история диалога и маршрутизация |

## Запуск

Ветка main содержит общие файлы. Для запуска всех модулей выберите solutions. В каждой отдельной ветке доступен соответствующий модуль. Из корня проекта в PowerShell выполните команды ниже.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe module_05/multi_chain.py --dry
.\.venv\Scripts\python.exe module_05/rag_lcel.py --stats
```

Команды в REFLECTION.md предполагают активную виртуальную среду. Скрипты test_solution.py запускаются по отдельности, без ключей. Для первого запуска эмбеддингов понадобятся две открытые модели Sentence Transformers. Векторная база поддерживает локальный режим --embedded.

Для запросов к моделям скопируйте .env.example в .env в корне и заполните GIGACHAT_CREDENTIALS и HF_API_KEY. Проверьте доступность HF_MODEL для своего аккаунта. Результаты реальных вызовов, расход квоты и задержки пока не измерены. В отчётах отдельно отмечены тесты с подменой вызова. 

Исходные PDF, извлечённые страницы внешних документов и индексы в Git не включены. В модулях 03 и 04 скрипт parse_documents.py дополняет синтетический корпус. Три исходных PDF из материалов занятия 5 можно положить в data/sources соответствующего модуля до запуска. Состав и редакция источников влияют на результаты поиска.

## Troubleshooting

| Симптом | Что проверить |
|---|---|
| Отсутствует переменная окружения | Файл .env лежит в корне, расширение .txt отсутствует, имя переменной совпадает с примером |
| HTTP 401 или 403 | Проверить срок действия ключа и права доступа к конкретной модели |
| HTTP 429 | Проверить квоту, подождать указанное провайдером время и сократить число запросов |
| Ошибка проверки TLS | Проверить системное время и доверенные корневые сертификаты провайдера |
| Ответ оборвался с length | Увеличить max_tokens или сузить вопрос |
| Нет индекса или изменился корпус | Заново выполнить ingestion.py --embedded в том же модуле |
| Локальная база занята | Дождаться завершения другого процесса с тем же каталогом Qdrant |
