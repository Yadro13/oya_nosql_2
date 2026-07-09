# arXiv Semantic Search with Pinecone

Проєкт будує повний пайплайн пошуку для анотацій arXiv: підготовка даних, ембеддинги SPECTER2, Pinecone-індекс, фільтрований семантичний пошук, chunking і гібридний пошук BM25 + dense retrieval через Reciprocal Rank Fusion.

## Запуск

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env
```

На цьому ПК для використання RTX 4090 Laptop після встановлення `requirements.txt` була додатково поставлена CUDA-збірка PyTorch:

```powershell
python -m pip install --force-reinstall torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

У `.env` потрібно записати власний ключ:

```dotenv
PINECONE_API_KEY=...
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

Скрипти потрібно запускати послідовно:

```powershell
python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/06_hybrid_search.py
```

`01_prepare_data.py` за замовчуванням робить детермінований reservoir sample з усього `archive.zip`, щоб у підмножині були різні роки та категорії. Якщо треба повністю повторити простий варіант з перших рядків датасету, запустіть:

```powershell
$env:PREPARE_MODE = "first"
python scripts/01_prepare_data.py
```

## Джерела і версійні припущення

- Pinecone Python SDK: поточні приклади Context7 показують новий стиль `pc.indexes.create(...)`, `pc.index(...)`, `pc.indexes.list().names()`. Код має helper з fallback для `pinecone-client==4.1.0`, де часто використовується `pc.create_index(...)` і `pc.Index(...)`.
- SPECTER2 model card: [allenai/specter2_base](https://huggingface.co/allenai/specter2_base/raw/main/README.md).
- Pinecone metadata limits: [Indexing overview](https://docs.pinecone.io/guides/index-data/indexing-overview).
- Pinecone Starter limits станом на 2026-07-09: [Pricing](https://www.pinecone.io/pricing/).
- Qdrant: [GitHub README](https://github.com/qdrant/qdrant) і [documentation](https://qdrant.tech/documentation/).
- Chroma: [ChromaDB product page](https://www.trychroma.com/products/chromadb).

Важливий нюанс: завдання вимагає `sentence-transformers` + `allenai/specter2_base`. Картка SPECTER2 водночас пояснює, що для найкращої якості на конкретних downstream tasks треба використовувати відповідні adapters, а proximity model підходить для nearest-neighbor/retrieval. У цьому рішенні я залишаю модель саме так, як вимагає завдання, і нормалізую ембеддинги перед індексацією.

## Частина 1. Підготовка даних і вибір інструментів

Pinecone, Qdrant і Chroma розв'язують схожу задачу, але мають різну операційну модель. Pinecone - це fully managed/serverless сервіс: не потрібно адмініструвати індекси, HNSW-параметри, репліки чи диски, а metadata filtering виконується всередині запиту. Це хороший вибір для production API, де важлива прогнозована латентність, SLA, масштабування і мінімум DevOps. Мінус - vendor lock-in і залежність від тарифів сервісу.

Qdrant - open-source vector database під Apache 2.0, написана на Rust. Її можна підняти локально через Docker, self-hosted у власній інфраструктурі або взяти Qdrant Cloud. Я б обрав Qdrant, коли потрібен контроль над інфраструктурою, on-prem/VPC, гнучка фільтрація, квантизація, snapshots і можливість тонко керувати продуктивністю. За це доведеться платити операційною складністю.

Chroma - open-source Apache 2.0 інфраструктура, яка робить акцент на developer experience, локальному запуску, embedded/single-node сценаріях і Chroma Cloud. Я б обрав Chroma для прототипів, RAG-експериментів, локальної розробки, невеликих knowledge bases і випадків, де швидкість інтеграції важливіша за тонке адміністрування великого production-кластера.

Для наукових текстів `allenai/specter2_base` логічніший за універсальний `all-MiniLM-L6-v2`, бо SPECTER2 навчався саме на науковому домені. У картці моделі сказано, що модель навчалась на citation triplets наукових статей, а task formats включають classification, regression, proximity/retrieval і adhoc search. Для пошуку arXiv це важливо: запити і документи містять терміни, категорії, назви методів і стиль анотацій, які універсальна MiniLM бачить гірше.

Формат входу `title + " [SEP] " + abstract` також не випадковий: приклад у картці SPECTER2 конкатенує title і abstract через `tokenizer.sep_token`. Це допомагає моделі відокремити короткий заголовок від довшої анотації. У скриптах використано саме `" [SEP] "`, як вимагає завдання.

Щодо метрики: у цьому рішенні використано cosine similarity в Pinecone і `normalize_embeddings=True` під час генерації ембеддингів. Для нормалізованих векторів dot product і cosine дають однакове ранжування, але при створенні індексу метрику все одно треба вказати свідомо. Якщо індекс створити з метрикою, яка не відповідає способу навчання/нормалізації моделі, можна отримати інші score, неочікуване ранжування або складніше порівняння локальних і Pinecone-результатів.

Для одиничних векторів косинусна схожість дорівнює скалярному добутку:

```text
cos(a, b) = (a · b) / (||a|| ||b||)
```

Якщо `||a|| = 1` і `||b|| = 1`, знаменник дорівнює 1, тому `cos(a, b) = a · b`. Саме тому normalized embeddings можна швидко ранжувати через dot product.

## Частина 2. Pinecone і метадані

`03_load_to_pinecone.py` створює індекс `arxiv-papers` з dimension `768` і metric `cosine`, якщо індекс ще не існує. Кожен вектор має ID `paper_<номер>`, де номер збігається з рядком у parquet після `reset_index(drop=True)`. Це дає простий шлях від Pinecone match назад до повного запису в `data/arxiv_subset.parquet`.

У metadata зберігаються `arxiv_id`, `title`, обрізаний `abstract`, `authors`, `year`, `category`. Abstract обрізається до 500 символів, бо Pinecone має обмеження metadata size на record. Повний текст краще тримати в parquet або окремому document store, а в Pinecone зберігати короткий snippet і ключ для lookup.

## Частина 3. Семантичний пошук і метрики

Cosine і dot product для цього пайплайна мають збігатися в top-5, бо і документи, і query нормалізовані до одиничної довжини. Dot product фактично стає cosine similarity без повторної нормалізації.

L2-distance для одиничних векторів теж монотонно пов'язана з cosine:

```text
||a - b||^2 = ||a||^2 + ||b||^2 - 2(a · b) = 2 - 2cos(a, b)
```

Тому, якщо всі вектори справді нормалізовані, найменша L2-distance має давати те саме ранжування, що й найбільший cosine, окрім ties і дрібних floating-point відмінностей. Якщо результати суттєво різні, перше, що треба перевірити, - чи всі ембеддинги і query були однаково нормалізовані.

Якби ембеддинги не були нормалізовані, dot product почав би винагороджувати не лише напрямок, а й довжину вектора. Документ із більшим norm міг би піднятися вище навіть без кращої семантичної близькості. Cosine менш чутливий до довжини, бо нормалізує вектори під час обчислення. L2 без нормалізації також змішував би семантичну близькість із різницею довжин.

Фільтрований пошук показує, що vector search і metadata filtering відповідають на різні питання. Запит "reinforcement learning..." без фільтра ранжує за змістом, а фільтр `category=cs.LG` і `year >= поточний рік - 5` змушує систему шукати лише серед нових ML-статей. Фільтр `year < 2015` навпаки показує історично старіші роботи, навіть якщо нові були б семантично ближчими.

## Частина 4. Chunking

Semantic chunking зазвичай дає більш осмислені чанки, бо не розриває речення без потреби. Він збирає сусідні речення до ліміту слів, тому кожен chunk частіше містить завершену думку: постановку задачі, метод або результат. Fixed-size chunking простіший і швидший, але може завершити chunk посеред речення або формули.

Розрізані речення погіршують ембеддинг, бо модель бачить неповний контекст. Наприклад, якщо перша частина містить "we propose a model..." без опису моделі, а друга починається з "outperforms baselines...", жоден chunk окремо не містить повної семантики. Overlap частково лікує це, бо важливі слова біля межі потрапляють у два сусідні чанки.

Збільшення overlap підвищує покриття контексту і зменшує ризик втрати інформації на межах, але збільшує кількість chunk-векторів, витрати на embedding, upsert і query. Малий overlap дешевший, але гірше працює для довгих речень і переходів між абзацами. Практичний компроміс для коротких анотацій - 20-30 слів або 1 речення overlap.

## Частина 5. Hybrid Search через RRF

BM25 сильний на точних термінах, абревіатурах, назвах методів і авторах: `BERT fine-tuning` або `Yann LeCun convolutional networks`. Dense vector search сильніший для перефразувань: `making computers understand human emotions from text` може знайти sentiment analysis або affective computing навіть без точного слова "emotion".

Hybrid search через Reciprocal Rank Fusion часто кращий за кожен метод окремо, бо він не намагається привести BM25-score і vector-score до однієї шкали. RRF використовує тільки позиції в ранжованих списках:

```text
RRF(doc) = sum(1 / (k + rank_i(doc)))
```

Документ, який непогано ранжується в обох методах, отримує стабільну перевагу. Документ, який є top-1 тільки в одному методі, теж може залишитись високо, але якщо другий метод його не підтримує, RRF буде обережнішим.

У top-5 гібридного пошуку можуть з'являтися документи, яких немає в top-5 окремих методів. Наприклад, документ на 6-му місці BM25 і 6-му місці vector search може сумарно бути сильнішим за документ, який був 2-м лише в BM25 і взагалі відсутній у vector top-10. Саме це робить RRF корисним для balancing recall.

Параметр `k` контролює, наскільки агресивно RRF винагороджує найвищі позиції. При `k=1` різниця між rank 1 і rank 5 велика, тому top-позиції одного методу дуже впливають на фінальний список. При `k=60` внески згладжені, тож виграють документи з консенсусом між методами, а не лише різкі піки одного ранжувальника.

Порівняльна таблиця для заповнення після запуску `06_hybrid_search.py`:

| Query | BM25 top result | Vector top result | Hybrid RRF top result | Коментар |
|---|---|---|---|---|
| `BERT fine-tuning` | Question answering system of bridge design specification based on large language model | A study of first-passage time minimization via Q-learning in heated gridworlds | Question answering system of bridge design specification based on large language model | BM25 виграв на точному терміні `BERT`; dense search без доменного adapter тут дав менш точний semantic match |
| `Yann LeCun convolutional networks` | Convolutional Neural Networks Applied to House Numbers Digit Classification | Convolutional Neural Networks Applied to House Numbers Digit Classification | Convolutional Neural Networks Applied to House Numbers Digit Classification | Обидва методи зійшлися на CNN-статті, тому RRF впевнено підняв її на перше місце |
| `making computers understand human emotions from text` | DepressionEmo: A novel dataset for multilabel classification of depression emotions | Arthur: a new ECA that uses Memory to improve Communication | Deep learning for affective computing: text-based emotion recognition in decision support | RRF вибрав документ, який був другим і в BM25, і у vector search, тобто мав найкращий консенсус |

## Частина 6. Аналіз і висновки

Семантичний пошук варто обирати для природномовних, нечітких або перефразованих запитів, де користувач описує ідею, а не знає точний термін. Наприклад, "making computers understand human emotions from text" може відповідати sentiment analysis, affect recognition, emotion classification або opinion mining. BM25 варто обирати для точних назв, абревіатур, формул, ID, авторів і рідкісних термінів: `BERT fine-tuning`, `Yann LeCun`, `hep-th`, `variational inference`.

Занадто маленький chunk на 10-15 слів часто втрачає контекст: модель бачить уривок без постановки задачі або висновку, тому вектор стає шумним. Занадто великий chunk на 500+ слів змішує кілька тем в один embedding, і релевантний фрагмент може "розчинитися" в загальному середньому представленні. Оптимальний розмір залежить від домену, але для наукових анотацій практичний діапазон - приблизно 100-200 слів із помірним overlap.

Якщо створити Pinecone-індекс з `euclidean`, але використовувати нормалізовані вектори, ранжування буде математично еквівалентне cosine з протилежним напрямком score: `||a-b||^2 = 2 - 2cos(a,b)`. Тобто найбільший cosine відповідає найменшій L2-distance. Це не катастрофа для одиничних векторів, але score буде в іншій шкалі, а локальні порівняння з cosine треба інтерпретувати уважно. Якщо ж нормалізація відсутня або непослідовна, euclidean може суттєво змінити ranking через довжини векторів.

Pinecone Starter зручний для цього завдання, але його межі швидко відчуваються на великих корпусах: обмежені storage, read/write units, egress, кількість індексів і регіонів. Для 10 млн статей я б не завантажував усе дрібними upsert-запитами з ноутбука. Потрібні offline embedding jobs, parquet/object storage import або batch ingestion, платний production tier, monitoring, дедуплікація, namespace/sharding strategy, можливо quantization або reranking лише для top-N кандидатів.

## Вивід скриптів

Нижче наведено фактичний terminal output, скорочений до ключових рядків і top-results.

### `01_prepare_data.py`

```text
Valid source records scanned: 3094252

Prepare mode: reservoir
Loaded papers: 10000

Top categories:
category
cs.CV                488
hep-ph               486
cs.LG                468
quant-ph             420
hep-th               409
astro-ph             311
cs.CL                294
cond-mat.mtrl-sci    259
gr-qc                237
cond-mat.mes-hall    202
Name: count, dtype: int64

Years:
year
2017    440
2018    466
2019    453
2020    573
2021    607
2022    585
2023    644
2024    806
2025    946
2026    536
Name: count, dtype: int64

Example record:
{'id': 'hep-th/9112035', 'title': 'The Path Integral for a Particle in Curved Spaces and Weyl Anomalies', ...}

Saved to C:\dev\Hometasks\ht02\data\arxiv_subset.parquet

Progress output from tqdm omitted for readability.
```

### `02_embed.py`

```text
Using device: cuda
Batches: 100%|##########| 157/157 [00:58<00:00,  2.69it/s]
Processed texts: 10000
Embedding shape: (10000, 768)
First embedding norm: 1.000000
Saved to C:\dev\Hometasks\ht02\embeddings\embeddings.npy
```

### `03_load_to_pinecone.py`

```text
Creating Pinecone index 'arxiv-papers' (768 dim, metric=cosine)...
Upserting vectors: 100%|##########| 50/50 [00:54<00:00,  1.09s/it]
Total vectors in index: 10000
```

### `04_search.py`

```text
Using device: cuda

=== Pure semantic search ===
1. Neural perceptual model to global-local vision for recognition of the logical structure of administrative documents
   score=0.8599 category=cs.CV year=2013.0
2. CITlab ARGUS for historical handwritten documents
   score=0.8515 category=cs.CV year=2014.0
3. Utilization of Deep Reinforcement Learning for saccadic-based object visual search
   score=0.8469 category=cs.CV year=2016.0

=== Filtered search: cs.LG and year >= 2021 ===
1. Human-Inspired Framework to Accelerate Reinforcement Learning
   score=0.8855 category=cs.LG year=2023.0
2. Multi-Agent Learning of Numerical Methods for Hyperbolic PDEs with Factored Dec-MDP
   score=0.8807 category=cs.LG year=2022.0

=== Filtered search: year < 2015 ===
1. Market-Based Reinforcement Learning in Partially Observable Worlds
   score=0.8886 category=cs.AI year=2001.0
2. Safe Exploration of State and Action Spaces in Reinforcement Learning
   score=0.8624 category=cs.LG year=2014.0

Local cosine, dot product and L2 all returned the same top-5 ordering because embeddings were normalized.
```

### `05_chunking.py`

```text
Using device: cuda
Pinecone index 'arxiv-chunks-fixed' already exists.
fixed: produced 120 chunks from 30 papers
fixed: total vectors in index: 120
Pinecone index 'arxiv-chunks-semantic' already exists.
semantic: produced 92 chunks from 30 papers
semantic: total vectors in index: 92

=== Fixed-size chunks: neural networks for image classification ===
1. AffWild Net and Aff-Wild Database
   score=0.8467 chunk=3.0
2. AffWild Net and Aff-Wild Database
   score=0.8381 chunk=2.0

=== Semantic chunks: neural networks for image classification ===
1. AffWild Net and Aff-Wild Database
   score=0.8387 chunk=2.0
2. AffWild Net and Aff-Wild Database
   score=0.8386 chunk=1.0
```

### `06_hybrid_search.py`

```text
Using device: cuda

######## Query: BERT fine-tuning ########
BM25 top-1: Question answering system of bridge design specification based on large language model
Vector top-1: A study of first-passage time minimization via Q-learning in heated gridworlds
Hybrid top-1: Question answering system of bridge design specification based on large language model

######## Query: Yann LeCun convolutional networks ########
BM25 top-1: Convolutional Neural Networks Applied to House Numbers Digit Classification
Vector top-1: Convolutional Neural Networks Applied to House Numbers Digit Classification
Hybrid top-1: Convolutional Neural Networks Applied to House Numbers Digit Classification

######## Query: making computers understand human emotions from text ########
BM25 top-1: DepressionEmo: A novel dataset for multilabel classification of depression emotions
Vector top-1: Arthur: a new ECA that uses Memory to improve Communication
Hybrid top-1: Deep learning for affective computing: text-based emotion recognition in decision support
```
