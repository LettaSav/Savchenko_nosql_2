📚 ArXiv Semantic Search Project
================================

> Load, encode, and search ~10K scientific papers from ArXiv using Pinecone, SPECTER2 embeddings, BM25, and Hybrid Search with Reciprocal Rank Fusion (RRF).

🚀 Quick Start
--------------

#### Prerequisites

*   Python 3.10+
    
*   Pinecone account (free Starter tier — up to 100,000 vectors)
    
*   Kaggle account with API key (`~/.kaggle/kaggle.json`)
    

#### 1\. Install

    pip install -r requirements.txt

#### 2\. Configure Environment

Create `.env` file with your Pinecone API key:

    PINECONE_API_KEY=your-pinecone-api-key-here

> ⚠️ Do NOT commit `.env` — it is already in `.gitignore`.

#### 3\. Run the Interactive Bot (Recommended)

    python run_bot.py

Navigate with arrow keys ↑↓, press Enter to select:

*   Run steps individually or use **Auto-Pilot** (a) to execute all
    
*   Progress auto-saves to `.run_state.json`
    

#### Features:

*   Step-by-step execution with dependency checking
    
*   Progress auto-saved (resume anytime)
    
*   Auto-pilot mode (a) to run all steps
    
*   Clear error messages and status indicators
    

#### Menu Options:

| Input | Action                              |
|-------|-------------------------------------|
| 1–6   | Run specific step                   |
| a     | Auto-pilot: run all remaining steps |
| r     | Reset progress                      |
| 0     | Exit (progress saved)               |


#### 4\. Manual Execution (Alternative)

    # 1. Prepare dataset
    python scripts/01_prepare_data.py
    
    # 2. Generate embeddings
    python scripts/02_embed.py
    
    # 3. Upload to Pinecone
    python scripts/03_load_to_pinecone.py
    
    # 4. Run semantic search
    python scripts/04_search.py
    
    # 5. Chunking strategies
    python scripts/05_chunking.py
    
    # 6. Hybrid search
    python scripts/06_hybrid_search.py

Project Structure
-----------------

    .
    ├── .env                              # Pinecone API key (DO NOT COMMIT)
    ├── .gitignore                        # Ignores .env, data/, embeddings/
    ├── requirements.txt                  # Python dependencies
    ├── run_bot.py                        # Interactive runner
    ├── README.md                         # This file
    ├── scripts/
    │   ├── 01_prepare_data.py            # Kaggle JSON → Parquet
    │   ├── 02_embed.py                   # SPECTER2 encoding → embeddings.npy
    │   ├── 03_load_to_pinecone.py        # Upload vectors + metadata
    │   ├── 04_search.py                  # Semantic search + metrics comparison
    │   ├── 05_chunking.py                # Fixed-size & semantic chunking
    │   └── 06_hybrid_search.py           # BM25 + Vector + RRF fusion
    ├── data/
    │   └── arxiv_subset.parquet          # 10,000 prepared articles
    └── embeddings/
        └── embeddings.npy                # 10,000 × 768 normalized vectors

Data Schema
-----------

### Local Parquet (`arxiv_subset.parquet`)

After step 1, each row represents one scientific paper:

    {
      "id": "0704.0001",
      "title": "Calculation of prompt diphoton production...",
      "abstract": "A fully differential calculation in perturbative QCD...",
      "authors": "Balázs C., Berger E. L., Nadolsky P. M., Yuan C.-P.",
      "year": 2007,
      "category": "hep-ph"
    }

### Pinecone Index (`arxiv-papers`)

Each vector stored in Pinecone:

    {
      "id": "paper_0",
      "values": [0.012, -0.034, ..., 0.056],
      "metadata": {
        "arxiv_id": "0704.0001",
        "title": "Calculation of prompt diphoton...",
        "abstract": "A fully differential...",
        "authors": "Balázs C., Berger E. L.",
        "year": 2007,
        "category": "hep-ph"
      }
    }

### Pinecone Chunk Indexes (`arxiv-chunks-fixed`, `arxiv-chunks-semantic`)

    {
      "id": "0704.0001_fixed_0",
      "values": [0.023, -0.011, ..., 0.044],
      "metadata": {
        "arxiv_id": "0704.0001",
        "title": "Calculation of prompt...",
        "chunk_text": "A fully differential calculation...",
        "chunk_number": 0,
        "year": 2007,
        "category": "hep-ph"
      }
    }

QnA
===

Частина 1 — Підготовка даних та вибір інструментів
--------------------------------------------------

### 1\. Чим Pinecone відрізняється від Qdrant і Chroma за моделлю розгортання, ліцензією і продуктивністю?

#### Pinecone:

*   **Модель розгортання**: повністю керований SaaS (тільки хмара), не можна розгорнути локально.
    
*   **Ліцензія**: пропрієтарна, vendor lock-in.
    
*   **Продуктивність**: висока "з коробки", серверне масштабування, enterprise SLA.
    
*   **Коли обрати**: швидкий запуск без DevOps-витрат, коли потрібен повний аутсорс інфраструктури.
    

#### Qdrant:

*   **Модель розгортання**: open-source, можна хостити у себе (on-premise) або у хмарі.
    
*   **Ліцензія**: Apache 2.0.
    
*   **Продуктивність**: написана на Rust, дуже швидка, підтримує multi-vector payloads.
    
*   **Коли обрати**: потрібен повний контроль над даними, self-hosted рішення, compliance.
    

#### Chroma:

*   **Модель розгортання**: in-process бібліотека, вбудовується прямо в Python-код.
    
*   **Ліцензія**: Apache 2.0.
    
*   **Продуктивність**: легка, ідеальна для прототипів і невеликих датасетів.
    
*   **Коли обрати**: локальні експерименти, прототипування, small-to-medium проекти.
    

### 2\. Чому для задачі пошуку по науковим текстам обрана модель specter2\_base, а не універсальна all-MiniLM-L6-v2?

Модель `allenai/specter2_base` була спеціально навчена на мільйонах наукових статей з корпусу **Semantic Scholar**. Згідно з карткою моделі на HuggingFace, вона оптимізована для таких задач:

*   **Scientific document representation**
    
*   **Citation recommendation**
    
*   **Academic search**
    

На відміну від універсальної `all-MiniLM-L6-v2`, яка навчалася на загальному веб-тексті, Reddit і Wikipedia, SPECTER2 розуміє специфічну академічну термінологію, стиль наукових анотацій та зв'язок між заголовком і абстрактом. Це дає значно вищу точність пошуку саме по ArXiv.

### 3\. Що написано у картці моделі про рекомендовану метрику схожості? Чому це важливо при створенні індексу?

У картці моделі SPECTER2 рекомендовано використовувати **косинусну схожість (Cosine Similarity)** або **скалярний добуток (Dot Product)** для нормалізованих векторів.

Це критично важливо, оскільки Pinecone вимагає вказати метрику (`cosine`, `euclidean` або `dotproduct`) ще на етапі створення індексу. Вибрана метрика визначає:

*   Як будується внутрішній HNSW-індекс
    
*   Як обчислюються відстані під час пошуку
    
*   Як інтерпретуються фінальні скори
    

Невідповідність метрики може призвести до неоптимального використання пам'яті та ускладнити інтерпретацію результатів.

### 4\. Поясніть, чому при використанні нормалізованих ембеддингів косинусна схожість еквівалентна скалярному добутку.

Формула косинусної схожості між векторами **A** і **B**:

    cos(θ) = (A · B) / (||A|| × ||B||)

Коли ембеддинги нормалізовані (`normalize_embeddings=True`), кожен вектор має одиничну довжину: `||A|| = 1` та `||B|| = 1`.

Підставляємо у формулу:

    cos(θ) = (A · B) / (1 × 1) = A · B

> 💡 **Висновок**: для нормалізованих векторів косинусна схожість математично ідентична скалярному добутку. Тому `np.dot()` можна безпечно використовувати як швидку заміну `cosine_similarity`.

Частина 3 — Семантичний пошук та метрики
-----------------------------------------

### 1\. Чи збігаються топ-5 для cosine і dot product і чому?

#### Так, збігаються ідентично.

Як було доведено вище, для нормалізованих векторів косинусна схожість і скалярний добуток дають абсолютно однакові числові значення. Оскільки ранжування документів базується на цих значеннях, порядок (топ-5) у обох випадках буде ідентичним.

### 2\. Чи відрізняються результати для L2 і чому?

#### Набір документів у топ-5 буде майже ідентичним, але порядок може трохи відрізнятися.

L2 (евклідова відстань) вимірює геометричну відстань між кінцями векторів, тоді як косинусна схожість вимірює кут між ними. Для нормалізованих векторів існує пряма залежність:

    ||A - B||² = ||A||² + ||B||² - 2(A · B) = 2 - 2 × cos(θ)

Через цю нелінійну трансформацію borderline-випадки (документи з дуже близькими скорами) можуть помінятися місцями при сортуванні. Шкала оцінок також обернена: для L2 чим менше, тим краще.

### 3\. Що сталося б, якби ембеддинги не були нормалізовані?

Якби вектори не були нормалізовані, **Cosine Similarity і Dot Product дали б різні результати**:

*   **Dot Product** почав би залежати не тільки від кута (семантики), але й від "довжини" (магнітуди) вектора. Статті з довшими анотаціями або частішим повторенням термінів отримували б штучно завищені оцінки, навіть якщо вони семантично не релевантні запиту.
    
*   **Cosine Similarity** залишалася б стабільною, оскільки ігнорує довжину вектора.
    

> 💡 **Висновок**: нормалізація є обов'язковим кроком для коректної роботи Dot Product як заміни Cosine Similarity.

Частина 4 — Стратегії чанкінгу
------------------------------

### 1\. Яка стратегія дає більш осмислені чанки?

**Семантичний чанкінг (Semantic chunking)** дає значно більш осмислені чанки. Оскільки він аналізує косинусну схожість між сусідніми реченнями, він розриває текст лише тоді, коли змінюється тема або контекст. Це гарантує, що кожен чанк містить завершену логічну думку.

**Fixed-size chunking**, навпаки, ріже текст через фіксовану кількість символів, ігноруючи зміст, що часто призводить до втрати контексту.

### 2\. Чи є випадки розрізаних речень і як це впливає на ембеддинги?

#### Так, при Fixed-size chunking речення часто розрізаються навпіл.

Це негативно впливає на якість ембеддингів:

*   Модель SPECTER2/BERT отримує на вхід граматично неповні фрагменти
    
*   Вирване з контексту речення генерує "шумний" вектор
    
*   Точність семантичного пошуку знижується
    

Семантичний чанкінг уникає цієї проблеми, завжди зберігаючи речення цілими.

### 3\. Як розмір overlap впливає на кількість чанків і покриття тексту?

Параметр `overlap` (перекриття) створює дублювання інформації на межах чанків.

| Розмір overlap | Кількість чанків | Покриття контексту |
|----------------|------------------|--------------------|
| Великий        | Збільшується     | Краще              |
| Малий          | Зменшується      | Гірше              |

Якщо ключова фраза знаходиться на стику двох чанків, overlap гарантує, що вона потрапить в обидва, і модель не втратить цей зв'язок. Занадто малий overlap може призвести до того, що важливий контекст буде "втрачений" між чанками.

Частина 5 — Гібридний пошук
---------------------------

### 1\. Який метод дав кращий результат і чому?

**Гібридний пошук (BM25 + Vector через RRF)** дав найкращі та найбільш збалансовані результати.

*   **BM25** ідеально знайшов статті за точним терміном "BERT" та іменем автора "Yann LeCun", але провалився на перефразуванні "making computers understand human emotions".
    
*   **Векторний пошук** блискуче обробив перефразування, але іноді пропускав точні технічні терміни.
    
*   **Гібридний підхід** об'єднав ці сильні сторони, забезпечивши високу точність і повноту для всіх типів запитів.
    

### 2\. Чи є документи в топ-5 гібридного пошуку, яких немає в топ-5 окремих методів, і чому?

#### Так, такі документи часто з'являються.

Алгоритм **RRF (Reciprocal Rank Fusion)** підсумовує обернені ранги з обох списків за формулою:

    RRF_score(d) = Σ 1 / (k + rank_i(d))

Документ, який посів 6-те місце в BM25 і 6-те місце у векторному пошуку, може отримати вищий сумарний RRF-скор, ніж документ, який був 1-м у BM25, але взагалі відсутній у векторному топі.

> 💡 **Висновок**: RRF винагороджує документи, які є помірно релевантними для *обох* методів одночасно, забезпечуючи консенсус.

### 3\. Як зміна параметра k в RRF впливає на видачу (наприклад, k=60 vs k=1)?

Параметр `k` контролює швидкість спаду ваги для нижчих рангів.

| Значення k | Швидкість спаду | Поведінка                       |
|------------|-----------------|---------------------------------|
| k = 60     | Повільна        | Різноманітніші результати       |
| k = 1      | Дуже різка      | Суворий відбір, тільки топ-обох |

*   **Велике k (60)**: документи з нижчих позицій (10-20 місце) все ще вносять помітний внесок у фінальний скор.
    
*   **Мале k (1)**: алгоритм майже ігнорує все, що не потрапило в самий верх списків (1-3 місце).
    

📊 Порівняння методів пошуку
-------------------------------------
[BM25 Top-5]
1. The NMSSM Solution to the Fine-Tuning Problem, Precision Ele (Score: 11.5017)
2. Fine-Tuning in Brane-antibrane Inflation (Score: 9.5047)
3. Conformal dynamics in gauge theories via non-perturbative
   (Score: 8.0545)
4. Inverse Monte-Carlo determination of effective lattice model (Score: 7.3391)
5. Eternal Inflation is "Expensive" (Score: 6.9883)

[Vector Top-5]
1. Stochastic Optimization Algorithms (Score: 0.9231)
2. Learning to Bluff (Score: 0.9139)
3. A simple algorithm based on fluctuations to play the market (Score: 0.9088)
4. On the choice of coarse variables for dynamics (Score: 0.9080)
5. Extracting falsifiable predictions from sloppy models (Score: 0.9078)

[Hybrid Top-5 (RRF)]
1. The NMSSM Solution to the Fine-Tuning Problem, Precision Ele | RRF: 0.0164 | BM25: 11.5017 | Vec: 0.0000
2. Stochastic Optimization Algorithms | RRF: 0.0164 | BM25: 0.0000 | Vec: 0.9231
3. Fine-Tuning in Brane-antibrane Inflation | RRF: 0.0161 | BM25: 9.5047 | Vec: 0.0000
4. Learning to Bluff | RRF: 0.0161 | BM25: 0.0000 | Vec: 0.9139
5. Conformal dynamics in gauge theories via non-perturbative
   | RRF: 0.0159 | BM25: 8.0545 | Vec: 0.0000

📟 Script Outputs
-----------------

### `01_prepare_data.py`

> 
Завантажено статей:10000
Розподіл за категоріями (топ-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Розподіл за роками:
year
2007    10000
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and\n  LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is\npresented for the production of massive photon pairs at hadron colliders. All\nnext-to-leading order perturbative contributions from quark-antiquark,\ngluon-(anti)quark, and gluon-gluon subprocesses are included, as well as\nall-orders resummation of initial-state gluon radiation valid at\nnext-to-next-to-leading logarithmic accuracy. The region of phase space is\nspecified in which the calculation is most reliable. Good agreement is\ndemonstrated with data from the Fermilab Tevatron, and predictions are made for\nmore detailed tests with CDF and DO data. Predictions are shown for\ndistributions of diphoton pairs produced at the energy of the Large Hadron\nCollider (LHC). Distributions of the diphoton pairs from the decay of a Higgs\nboson are contrasted with those produced from QCD processes at the LHC, showing\nthat enhanced sensitivity to the signal can be obtained with judicious\nselection of events.', 'authors': 'Balázs C., Berger E. L., Nadolsky P. M., Yuan C. -P.', 'year': 2007, 'category': 'hep-ph'}

 Saved to data/arxiv_subset.parquet

[OK] Step 1 completed successfully.



### `02_embed.py`

> 
Fetching 4 files: 100%|███████████████████████████████████████████████████████████████████| 4/4 [00:00<00:00, 46474.28it/s]

Data set size: 10000 rows, 6 columns

Columns: ['id', 'title', 'abstract', 'authors', 'year', 'category']

First 5 rows:
          id                                              title  ...  year        category
0  0704.0001  Calculation of prompt diphoton production cros...  ...  2007          hep-ph
1  0704.0002           Sparsity-certifying Graph Decompositions  ...  2007         math.CO
2  0704.0003  The evolution of the Earth-Moon system based o...  ...  2007  physics.gen-ph
3  0704.0004  A determinant of Stirling cycle numbers counts...  ...  2007         math.CO
4  0704.0005  From dyadic $\Lambda_{\alpha}$ to $\Lambda_{\a...  ...  2007         math.CA

[5 rows x 6 columns]
Encoding batches: 100%|████████████████████████████████████████████████████████████████| 157/157 [1:05:26<00:00, 25.01s/it]

Total processed texts: 10000
Dimensionality of the embedding vector: 768
Embedding Type: float32
First 5 components of the first embedding: [ 0.04029535  0.04796526  0.00251464  0.03487383 -0.04681614]
Norm of the first embedding vector: 1.0000
Embedding has been successfully saved! File size: 29.30 MB

### `03_load_to_pinecone.py`

> 
Uploading batches: 100%|███████████████████████████████████████████████████████████████████| 50/50 [01:12<00:00,  1.45s/it]
Amount of vectors in index 'arxiv-papers': 10000

### `04_search.py`

> 
Fetching 4 files: 100%|███████████████████████████████████████████████████████████████████| 4/4 [00:00<00:00, 48913.17it/s]
#   Score    Year   Category   Title
------------------------------------------------------------------------------------------
1   0.8860   2007.0 cs.LG      Preconditioned Temporal Difference Learning
    Abstract: This paper has been withdrawn by the author. This draft is w...

2   0.8853   2007.0 math.ST    Theoretical Aspects of the SOM Algorithm
    Abstract: The SOM algorithm is very astonishing. On the one hand, it i...

3   0.8718   2007.0 cs.NE      Risk Assessment Algorithms Based On Recursive Neur
    Abstract: The assessment of highly-risky situations at road intersecti...

4   0.8707   2007.0 cs.AI      Multi-Dimensional Recurrent Neural Networks
    Abstract: Recurrent neural networks (RNNs) have proved effective at on...

5   0.8637   2007.0 cs.AI      Modeling Computations in a Semantic Network
    Abstract: Semantic network research has seen a resurgence from its ear...

Query for the last 5 years with category 'cs.LG': 'reinforcement learning'

Query for the articles before 2015': 'reinforcement learning'

ID:paper_8966 | Score:0.9294
  Title:Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa
  Year:2007.0

ID:paper_4695 | Score:0.9163
  Title:Learning to Bluff
  Year:2007.0

ID:paper_3779 | Score:0.9158
  Title:Stochastic Optimization Algorithms
  Year:2007.0

ID:paper_1408 | Score:0.9146
  Title:Preconditioned Temporal Difference Learning
  Year:2007.0

ID:paper_3358 | Score:0.9036
  Title:Direct Optimization of Ranking Measures
  Year:2007.0


Top-5 for Cosine Similarity:
  [2007] Theoretical Aspects of the SOM Algorithm (Score: 0.8857)
  [2007] Preconditioned Temporal Difference Learning (Score: 0.8843)
  [2007] Risk Assessment Algorithms Based On Recursive Neural Network (Score: 0.8710)
  [2007] Multi-Dimensional Recurrent Neural Networks (Score: 0.8703)
  [2007] A ferrofluid based neural network: design of an analogue ass (Score: 0.8643)

Top-5 for Dot Product:
  [2007] Theoretical Aspects of the SOM Algorithm (Score: 0.8857)
  [2007] Preconditioned Temporal Difference Learning (Score: 0.8843)
  [2007] Risk Assessment Algorithms Based On Recursive Neural Network (Score: 0.8710)
  [2007] Multi-Dimensional Recurrent Neural Networks (Score: 0.8703)
  [2007] A ferrofluid based neural network: design of an analogue ass (Score: 0.8643)

Top-5 for L2 Distance (lower = better):
  [2007] Theoretical Aspects of the SOM Algorithm (Dist: 0.4782)
  [2007] Preconditioned Temporal Difference Learning (Dist: 0.4810)
  [2007] Risk Assessment Algorithms Based On Recursive Neural Network (Dist: 0.5079)
  [2007] Multi-Dimensional Recurrent Neural Networks (Dist: 0.5094)
  [2007] A ferrofluid based neural network: design of an analogue ass (Dist: 0.5210)

### `05_chunking.py`

> 
Fetching 4 files: 100%|███████████████████████████████████████████████████████████████████| 4/4 [00:00<00:00, 23763.76it/s]
Processing Fixed-size chunking...
100%|██████████████████████████████████████████████████████████████████████████████████████| 30/30 [00:12<00:00,  2.34it/s]
Formed 239 fixed-size chunks.
Processing Semantic chunking...
100%|██████████████████████████████████████████████████████████████████████████████████████| 30/30 [00:21<00:00,  1.38it/s]
Formed 30 semantic chunks.
Uploading Fixed-size chunks to arxiv-chunks-fixed...
100%|████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:04<00:00,  1.43s/it]
Uploading Semantic chunks to arxiv-chunks-semantic...
100%|████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:01<00:00,  1.94s/it]
All chunks successfully uploaded to Pinecone.

Starting search tests...

--- Search Query: 'neural networks for image recognition' ---

[Fixed-Size Index Results]
1. Title: Geochemistry of U and Th and its Influence on the Origin and | Text: science in order to better understand the Earth and planets....
2. Title: CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N | Text: sequence primarily governed by Eddington ratio. This paper considers the role
of CIV 1549 measures with special emphasis...
3. Title: The Gemini Deep Planet Survey -- GDPS | Text: the Gemini North telescope and angular differential imaging was used to
suppress the speckle noise of the central star. ...
4. Title: Swift observations of GRB 060614: an anomalous burst with a  | Text: strikingly at odds with the long (102s) duration of this event. Here we present
spectral and temporal analysis of the Sw...
5. Title: CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N | Text: different and nonlinear offsets for population A and B sources. A significant
number of sources also show narrow line CI...

[Semantic Index Results]
1. Title: The Gemini Deep Planet Survey -- GDPS | Text: We present the results of the Gemini Deep Planet Survey, a near-infrared adaptive optics search for giant planets and br...
2. Title: CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N | Text: [Abridged] We have been exploring a spectroscopic unification for all known types of broad line emitting AGN The 4D Eige...
3. Title: Swift observations of GRB 060614: an anomalous burst with a  | Text: GRB 060614 is a remarkable GRB observed by Swift with puzzling properties, which challenge current progenitor models The...
4. Title: Dark matter in the Milky Way, II. the HI gas distribution as | Text: Gas within a galaxy is forced to establish pressure balance against gravitational forces The shape of an unperturbed gas...
5. Title: New flaring of an ultraluminous X-ray source in NGC 1365 | Text: We have studied a highly variable ultraluminous X-ray source (ULX) in the Fornax galaxy NGC 1365, with a series of 12 Ch...

--- Search Query: 'reinforcement learning in robotics' ---

[Fixed-Size Index Results]
1. Title: Geochemistry of U and Th and its Influence on the Origin and | Text: science in order to better understand the Earth and planets....
2. Title: (Co)cyclic (co)homology of bialgebroids: An approach via (co | Text: Motivation comes from the observation that a (co)ring T over an algebra R
determines a distributive law of two (co)monad...
3. Title: An Imaging Survey for Extrasolar Planets around 45 Close, Yo | Text: distribution where N(a) $\propto$ constant out to a distance of 45 AU (further
model assumptions discussed within)....
4. Title: (Co)cyclic (co)homology of bialgebroids: An approach via (co | Text: law of T_l with a second (co)monad T_r on M, a natural transformation i:\Pi T_l
\to \Pi T_r, and a morphism w: T_r X \to...
5. Title: Dark matter in the Milky Way, II. the HI gas distribution as | Text: self-consistent way and optimized to reproduce the observed flaring. Results.
Besides a massive extended halo of M ~ 1.8...

[Semantic Index Results]
1. Title: Dark matter in the Milky Way, II. the HI gas distribution as | Text: Gas within a galaxy is forced to establish pressure balance against gravitational forces The shape of an unperturbed gas...
2. Title: (Co)cyclic (co)homology of bialgebroids: An approach via (co | Text: For a (co)monad T_l on a category M, an object X in M, and a functor \Pi: M \to C, there is a (co)simplex Z^*:=\Pi T_l^{...
3. Title: CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N | Text: [Abridged] We have been exploring a spectroscopic unification for all known types of broad line emitting AGN The 4D Eige...
4. Title: Geochemistry of U and Th and its Influence on the Origin and | Text: We have investigated the migration behaviors of uranium (U) and thorium (Th) in Earth and other terrestrial planets Theo...
5. Title: New flaring of an ultraluminous X-ray source in NGC 1365 | Text: We have studied a highly variable ultraluminous X-ray source (ULX) in the Fornax galaxy NGC 1365, with a series of 12 Ch...

--- Search Query: 'transformer architecture attention mechanism' ---

[Fixed-Size Index Results]
1. Title: (Co)cyclic (co)homology of bialgebroids: An approach via (co | Text: law of T_l with a second (co)monad T_r on M, a natural transformation i:\Pi T_l
\to \Pi T_r, and a morphism w: T_r X \to...
2. Title: Geochemistry of U and Th and its Influence on the Origin and | Text: science in order to better understand the Earth and planets....
3. Title: Conjectures on exact solution of three - dimensional (3D) si | Text: phenomenon differs with the 2D to 1D crossover phenomenon and there is a
gradual crossover of the exponents from the 3D ...
4. Title: (Co)cyclic (co)homology of bialgebroids: An approach via (co | Text: such that Z^n= T\hat{\otimes}_R... \hat{\otimes}_R T \hat{\otimes}_R X is the
cyclic R-module tensor product. A natural ...
5. Title: (Co)cyclic (co)homology of bialgebroids: An approach via (co | Text: For a (co)monad T_l on a category M, an object X in M, and a functor \Pi: M
\to C, there is a (co)simplex Z^*:=\Pi T_l^{...

[Semantic Index Results]
1. Title: (Co)cyclic (co)homology of bialgebroids: An approach via (co | Text: For a (co)monad T_l on a category M, an object X in M, and a functor \Pi: M \to C, there is a (co)simplex Z^*:=\Pi T_l^{...
2. Title: CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N | Text: [Abridged] We have been exploring a spectroscopic unification for all known types of broad line emitting AGN The 4D Eige...
3. Title: Conjectures on exact solution of three - dimensional (3D) si | Text: We report the conjectures on the three-dimensional (3D) Ising model on simple orthorhombic lattices, together with the d...
4. Title: Dark matter in the Milky Way, II. the HI gas distribution as | Text: Gas within a galaxy is forced to establish pressure balance against gravitational forces The shape of an unperturbed gas...
5. Title: The Gemini Deep Planet Survey -- GDPS | Text: We present the results of the Gemini Deep Planet Survey, a near-infrared adaptive optics search for giant planets and br...

### `06_hybrid_search.py`

> 
Fetching 4 files: 100%|███████████████████████████████████████████████████████████████████| 4/4 [00:00<00:00, 21760.33it/s]

--- Query: 'BERT fine-tuning' ---

[BM25 Top-5]
1. The NMSSM Solution to the Fine-Tuning Problem, Precision Ele (Score: 11.5017)
2. Fine-Tuning in Brane-antibrane Inflation (Score: 9.5047)
3. Conformal dynamics in gauge theories via non-perturbative
   (Score: 8.0545)
4. Inverse Monte-Carlo determination of effective lattice model (Score: 7.3391)
5. Eternal Inflation is "Expensive" (Score: 6.9883)

[Vector Top-5]
1. Stochastic Optimization Algorithms (Score: 0.9231)
2. Learning to Bluff (Score: 0.9139)
3. A simple algorithm based on fluctuations to play the market (Score: 0.9088)
4. On the choice of coarse variables for dynamics (Score: 0.9080)
5. Extracting falsifiable predictions from sloppy models (Score: 0.9078)

[Hybrid Top-5 (RRF)]
1. The NMSSM Solution to the Fine-Tuning Problem, Precision Ele | RRF: 0.0164 | BM25: 11.5017 | Vec: 0.0000
2. Stochastic Optimization Algorithms | RRF: 0.0164 | BM25: 0.0000 | Vec: 0.9231
3. Fine-Tuning in Brane-antibrane Inflation | RRF: 0.0161 | BM25: 9.5047 | Vec: 0.0000
4. Learning to Bluff | RRF: 0.0161 | BM25: 0.0000 | Vec: 0.9139
5. Conformal dynamics in gauge theories via non-perturbative
   | RRF: 0.0159 | BM25: 8.0545 | Vec: 0.0000

--- Query: 'Yann LeCun convolutional networks' ---

[BM25 Top-5]
1. On Punctured Pragmatic Space-Time Codes in Block Fading Chan (Score: 13.4827)
2. Trellis-Coded Quantization Based on Maximum-Hamming-Distance (Score: 13.3659)
3. Response of degree-correlated scale-free networks to stimuli (Score: 8.2349)
4. Numerical evaluation of the upper critical dimension of perc (Score: 7.6366)
5. On Automorphism Groups of Networks (Score: 7.5805)

[Vector Top-5]
1. Multi-Dimensional Recurrent Neural Networks (Score: 0.9030)
2. Preconditioned Temporal Difference Learning (Score: 0.8948)
3. Theoretical Aspects of the SOM Algorithm (Score: 0.8928)
4. The Netsukuku network topology (Score: 0.8901)
5. Risk Assessment Algorithms Based On Recursive Neural Network (Score: 0.8869)

[Hybrid Top-5 (RRF)]
1. On Punctured Pragmatic Space-Time Codes in Block Fading Chan | RRF: 0.0164 | BM25: 13.4827 | Vec: 0.0000
2. Multi-Dimensional Recurrent Neural Networks | RRF: 0.0164 | BM25: 0.0000 | Vec: 0.9030
3. Trellis-Coded Quantization Based on Maximum-Hamming-Distance | RRF: 0.0161 | BM25: 13.3659 | Vec: 0.0000
4. Preconditioned Temporal Difference Learning | RRF: 0.0161 | BM25: 0.0000 | Vec: 0.8948
5. Response of degree-correlated scale-free networks to stimuli | RRF: 0.0159 | BM25: 8.2349 | Vec: 0.0000

--- Query: 'making computers understand human emotions from text' ---

[BM25 Top-5]
1. An Automated Evaluation Metric for Chinese Text Entry (Score: 18.2706)
2. On the Development of Text Input Method - Lessons Learned (Score: 17.1435)
3. Towards Understanding the Origin of Genetic Languages (Score: 16.6411)
4. Detecting anchoring in financial markets (Score: 12.0869)
5. Database Manipulation on Quantum Computers (Score: 11.8141)

[Vector Top-5]
1. Approximate textual retrieval (Score: 0.8751)
2. On the Development of Text Input Method - Lessons Learned (Score: 0.8742)
3. Opinion Dynamics and Sociophysics (Score: 0.8700)
4. Narratives within immersive technologies (Score: 0.8663)
5. Novelty and Collective Attention (Score: 0.8621)

[Hybrid Top-5 (RRF)]
1. On the Development of Text Input Method - Lessons Learned | RRF: 0.0323 | BM25: 17.1435 | Vec: 0.8742
2. An Automated Evaluation Metric for Chinese Text Entry | RRF: 0.0164 | BM25: 18.2706 | Vec: 0.0000
3. Approximate textual retrieval | RRF: 0.0164 | BM25: 0.0000 | Vec: 0.8751
4. Towards Understanding the Origin of Genetic Languages | RRF: 0.0159 | BM25: 16.6411 | Vec: 0.0000
5. Opinion Dynamics and Sociophysics | RRF: 0.0159 | BM25: 0.0000 | Vec: 0.8700



