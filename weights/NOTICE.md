# Источники весов

- Для выбора кандидатов использована [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089). Файл `xlm.pt` содержит дообученные слои 8–11 и линейную голову. Базовые веса загружает `fetch_models.py`.
- Для поиска границ использована [cointegrated/rubert-tiny2](https://huggingface.co/cointegrated/rubert-tiny2/tree/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae). В `span/` находятся дообученный энкодер, его токенизатор и линейная голова.

Обе карточки указывают MIT. Авторство исходных моделей принадлежит их авторам. Дообученные тензоры энкодеров сохранены в половинной точности. Исходные переписки и прогнозы для теста в эти файлы не включены.

## MIT License

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Эксперимент №47

В [релизе deepvk-47-v1](https://github.com/Elvsevolod/buyer-max-price-extraction/releases/tag/deepvk-47-v1) опубликованы `full.pt` и `ranker.json`. Исходная модель [deepvk/RuModernBERT-base](https://huggingface.co/deepvk/RuModernBERT-base/tree/797f7ff2a4c6e873525e7c3f0a2afb5746bd226f) распространяется по Apache License 2.0. Веса всех блоков и эмбеддингов изменены при дообучении, добавлен линейный слой для выбора маркера. Текст лицензии прилагается к релизу. Порог и параметры ранжировщика получены на прогнозах обучающей части.
