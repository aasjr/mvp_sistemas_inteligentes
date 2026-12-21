# Sistema de classificação de risco materno

O sistema tem o objetivo de estimar o risco de saúde de destantes em função da idade , pressão arterial, glicemia e temperatura corporal.
Os modelos foram treinados  a partir do dataset Maternal Health Risk (https://archive.ics.uci.edu/dataset/863/maternal+health+risk)
 

## 1. Notebook
### 🛠️ 1. Estrutura do Notebook e Fluxo de Execução

#### 📦 Etapa 1: Instalação e Importação de Pacotes
- **Instalação**: Instalação do pacote `ucimlrepo` para importação direta de bases de dados públicas do repositório UCI.
- **Importação de Bibliotecas**: 
  - Manipulação de dados e visualização: `pandas`, `numpy`, `matplotlib`, `seaborn`.
  - Pré-processamento e Modelagem: `scikit-learn` (Scalers, Splitters, Métricas, Pipelines, Modelos).
  - Persistência: `pickle` para salvar os modelos treinados.

#### 🎯 Etapa 2: Definição do Problema
O objetivo consiste em **classificar o nível de risco de saúde gestacional** (Baixo, Médio ou Alto Risco) com base em dados fisiológicos das pacientes.

#### 📊 Etapa 3: Coleta de Dados
Os dados foram obtidos via API da UCI (ID 863: *Maternal Health Risk Dataset*), contendo as seguintes características:
- `Age` (Idade)
- `SystolicBP` (Pressão Arterial Sistólica)
- `DiastolicBP` (Pressão Arterial Diastólica)
- `BS` (Glicemia de jejum)
- `BodyTemp` (Temperatura Corporal)
- `HeartRate` (Frequência Cardíaca)
- **Alvo**: `RiskLevel` (Nível de Risco)

#### 🧼 Etapa 4: Pré-processamento (Adaptação ao cenário brasileiro)
Para adequar as variáveis aos padrões comumente utilizados em clínicas e hospitais no Brasil, foram realizadas as seguintes transformações:
1. **Conversão de Glicemia (`BS`)**: De `mmol/L` para `mg/dL` (multiplicando por `18.016`).
2. **Conversão de Temperatura (`BodyTemp`)**: De Fahrenheit (`°F`) para Celsius (`°C`) utilizando a fórmula: `(°F - 32) * 5/9`.
3. **Mapeamento de Classes**: Conversão do rótulo textual `RiskLevel` em valores numéricos organizados em escala de gravidade:
   - `0`: Risco Baixo (*low risk*)
   - `1`: Risco Médio (*mid risk*)
   - `2`: Risco Alto (*high risk*)
4. **Análise de Dados Faltantes**: Verificação sistemática que confirmou a ausência de dados nulos/faltantes no dataset.

#### 🤖 Etapa 5: Modelagem, Otimização e Inferência

#### 1. Divisão Holdout & Validação Cruzada
- Divisão em **80% treino** e **20% teste**, utilizando estratificação (`stratify=y`) para manter a proporção das classes original.
- Validação cruzada estratificada em **10 dobras** (`StratifiedKFold`) para avaliação robusta.

#### 2. Modelos Avaliados (Baseline)
Foram testados quatro algoritmos sob três perspectivas diferentes (dados originais, padronizados com `StandardScaler` e normalizados com `MinMaxScaler`):
- **KNN** (K-Nearest Neighbors)
- **CART** (Decision Tree)
- **NB** (Gaussian Naive Bayes)
- **SVM** (Support Vector Machine)

*Resultado Baseline:* O modelo de árvore de decisão (**CART-norm**) apresentou a melhor performance inicial com acurácia média em torno de **81.1%** na validação cruzada.

#### 3. Otimização de Hiperparâmetros (Grid Search)
Foi executado uma busca em grade (`GridSearchCV`) com múltiplos parâmetros para encontrar o melhor ajuste de cada algoritmo. O melhor resultado consolidado na validação de treino foi o **KNN-orig** otimizado com **82.99%** de acurácia.

#### 4. Avaliação Final no Conjunto de Teste (Dados Inéditos)
Ao testar os modelos otimizados com a parcela de dados de teste (20% separados inicialmente), o modelo **CART (Árvore de Decisão)** obteve a melhor generalização prática:
- **CART (Otimizado)**: **81.28%** de Acurácia
- **KNN (Otimizado)**: **78.32%** de Acurácia

---

### 🚀 2. Aplicação Prática e Deploy

### 🏥 Simulação Clínica
O notebook demonstra a aplicação prática do modelo final (`CART`) realizando a predição para três novas pacientes clínicas fictícias com medições em escala brasileira:
- Paciente 1 (Saudável): Classificada como **Risco Baixo**.
- Paciente 2 (Hipertensa/Glicemia Elevada): Classificada como **Risco Alto**.
- Paciente 3 (Febre e Glicemia limítrofe): Classificada como **Risco Alto**.

### 💾 Arquivos Gerados pelo Pipeline
Ao final do script, os modelos otimizados e a tabela de comparação são persistidos localmente:
- `modelo_cart.pkl`: Binário da Árvore de Decisão treinada (melhor modelo para produção).
- `modelo_knn.pkl`: Binário do KNN otimizado.
- `modelo_nb.pkl` e `modelo_svm.pkl`: Demais modelos exportados.
- `resultados_comparativos.csv`: Relatório contendo o histórico de acurácia e parâmetros de todas as combinações do Grid Search.
"""

## 2. API


## Execução

Recomenda-se Python 3.11 ou 3.12. Extraia o ZIP mantendo as pastas irmãs.

Windows (PowerShell), a partir da pasta raiz:

```powershell
cd back-end
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Linux/macOS:

```bash
cd back-end
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

- Aplicação: http://127.0.0.1:5000/
- Swagger UI: http://127.0.0.1:5000/apidocs
- OpenAPI JSON: http://127.0.0.1:5000/openapi.json

O Swagger UI utiliza recursos instalados localmente e não precisa de CDN.
A especificação é gerada automaticamente a partir dos schemas e decoradores.

## Fluxo de execução para apresentação

1. Usuário preenche a SPA e escolhe o modelo.
2. JavaScript envia POST com JSON.
3. Marshmallow valida os dados.
4. Serviço ML carrega o pickle confiável e usa predict().
5. A classe é traduzida conforme o mapeamento confirmado.
6. SQLAlchemy salva a análise no SQLite e Marshmallow serializa o retorno.
7. SPA exibe o resultado e permite consultar/excluir pelo histórico.

## Testes

No back-end, com o ambiente virtual ativo:

```bash
python -m pytest -v
```

O arquivo pytest.ini configura a descoberta dos testes e o caminho de importação.
As fixtures em tests/conftest.py criam uma aplicação e um banco em memória
independentes para cada teste, sem modificar o banco real.
O Pytest já está incluído em requirements.txt.

### Executar apenas testes de acurácia

```bash
python -m pytest -m acuracia -v -s
```

