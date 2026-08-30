# Streamlit-интерфейс

Запуск из корня репозитория:

```bash
streamlit run project/app.py
```

Приложение принимает изображения и видео. Для каждого найденного детектором
болтового соединения выполняется классификация пятью бинарными моделями:

- `bolt_corrosion`
- `insufficient_threads`
- `loose_bolt`
- `missing_lock_nut`
- `nut_corrosion`

## Веса

По умолчанию классификаторы ищутся в `colab_weights/`:

```text
colab_weights/bolt_corrosion.pt
colab_weights/insufficient_threads.pt
colab_weights/loose_bolt.pt
colab_weights/missing_lock_nut.pt
colab_weights/nut_corrosion.pt
```

Детектор по умолчанию ожидается в `colab_weights/best.pt`. Если это не веса
детектора, укажите корректный путь в боковой панели. Без детектора приложение
не запускает классификаторы на полном кадре, поскольку они обучены на crop
болтовых соединений.

Видео на первом этапе обрабатывается через каждый N-й кадр. Трекинг,
дедупликация и сохранение аннотированного ролика пока не реализованы; числа
для видео означают количество срабатываний на обработанных кадрах.
