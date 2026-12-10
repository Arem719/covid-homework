# COVID-19: аналіз даних

Дз з аналізу даних. Дані від Our World in Data: спочатку дивлюсь графіки,
а потім вчу моделі — регресію на кількість нових випадків і класифікацію
днів, коли випадків більше тисячі.

## Запуск

```
pip install -r requirements.txt
python main.py
```

Графіки зберігаються в `plots/`, метрики — в `results.json`.

Опції: `--sample N` — скільки рядків брати для навчання (0 = всі),
`--show` — відкривати графіки у вікнах.

Крім `main.py` є `covid_analysis.py` (той самий аналіз, інший підхід)
і `covid_model.py` (прогноз на тиждень уперед), а в ноутбуку — ті самі
кроки по черзі.

Дані лежать у `covid_data.csv`, узяти можна з
[ourworldindata.org/covid-cases](https://ourworldindata.org/covid-cases).
