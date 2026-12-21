# Sistema de classificação de risco materno



Este notebook apresenta o desenvolvimento de um pipeline de Machine Learning de ponta a ponta para estimar o **risco de saúde de gestantes** utilizando dados clínicos.

---

## 🛠️ 1. Estrutura do Notebook e Fluxo de Execução

### 📦 Etapa 1: Instalação e Importação de Pacotes
- **Instalação**: Instalação do pacote `ucimlrepo` para importação direta de bases de dados públicas do repositório UCI.
- **Importação de Bibliotecas**: 
  - Manipulação de dados e visualização: `pandas`, `numpy`, `matplotlib`, `seaborn`.
  - Pré-processamento e Modelagem: `scikit-learn` (Scalers, Splitters, Métricas, Pipelines, Modelos).
  - Persistência: `pickle` para salvar os modelos treinados.

### 🎯 Etapa 2: Definição do Problema
O objetivo consiste em **classificar o nível de risco de saúde gestacional** (Baixo, Médio ou Alto Risco) com base em dados fisiológicos das pacientes.

### 📊 Etapa 3: Coleta de Dados
Os dados foram obtidos via API da UCI (ID 863: *Maternal Health Risk Dataset*), contendo as seguintes características:
- `Age` (Idade)
- `SystolicBP` (Pressão Arterial Sistólica)
- `DiastolicBP` (Pressão Arterial Diastólica)
- `BS` (Glicemia de jejum)
- `BodyTemp` (Temperatura Corporal)
- `HeartRate` (Frequência Cardíaca)
- **Alvo**: `RiskLevel` (Nível de Risco)

### 🧼 Etapa 4: Pré-processamento (Adaptação ao cenário brasileiro)
Para adequar as variáveis aos padrões comumente utilizados em clínicas e hospitais no Brasil, foram realizadas as seguintes transformações:
1. **Conversão de Glicemia (`BS`)**: De `mmol/L` para `mg/dL` (multiplicando por `18.016`).
2. **Conversão de Temperatura (`BodyTemp`)**: De Fahrenheit (`°F`) para Celsius (`°C`) utilizando a fórmula: `(°F - 32) * 5/9`.
3. **Mapeamento de Classes**: Conversão do rótulo textual `RiskLevel` em valores numéricos organizados em escala de gravidade:
   - `0`: Risco Baixo (*low risk*)
   - `1`: Risco Médio (*mid risk*)
   - `2`: Risco Alto (*high risk*)
4. **Análise de Dados Faltantes**: Verificação sistemática que confirmou a ausência de dados nulos/faltantes no dataset.

### 🤖 Etapa 5: Modelagem, Otimização e Inferência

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

## 🚀 2. Aplicação Prática e Deploy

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

# Escrevendo o conteúdo no arquivo README.md
with open('README.md', 'w', encoding='utf-8') as f:
    f.write(conteudo_md)

print("Arquivo 'README.md' gerado com sucesso no ambiente!")


Versão 2.3 — protótipo acadêmico com Flask, SQLite e modelos scikit-learn.
Não validado para uso clínico. Utilize exclusivamente dados fictícios.

## 1. Organização do código

```text
risco_materno/
├── README.md
├── .gitignore
├── front-end/
│   ├── index.html
│   ├── style.css
│   └── app.js
└── back-end/
    ├── app.py
    ├── requirements.txt
    ├── pytest.ini
    ├── models/
    │   ├── __init__.py
    │   └── analise.py
    ├── schemas/
    │   ├── __init__.py
    │   └── analise.py
    ├── services/
    │   ├── __init__.py
    │   ├── predicao.py
    │   └── unidades.py
    ├── ML/
    │   ├── modelo_cart.pkl
    │   ├── modelo_knn.pkl
    │   ├── modelo_nb.pkl
    │   ├── modelo_svm.pkl
    │   ├── originais/
    │   └── README.md
    ├── scripts/
    │   └── treinar_modelos.py
    └── tests/
        ├── conftest.py
        ├── test_api.py
        ├── test_acuracia.py
        ├── test_unidades.py
        └── data/
            ├── maternal_health_risk.csv
            ├── divisao.json
            ├── referencias_acuracia.json
            └── README.md
```

- **app.py:** cria a aplicação, configura o SQLite e o OpenAPI, e concentra
  as rotas e os decoradores de documentação.
- **models:** tabelas e mapeamento ORM via Flask-SQLAlchemy.
- **schemas:** validação da entrada e serialização da resposta com Marshmallow.
- **services:** descoberta, carregamento e predição dos modelos treinados.
- **ML:** arquivos de modelos já treinados. Não é necessário treinar na aplicação.
- **front-end:** SPA HTML, CSS e JavaScript. O Flask serve os três arquivos
  da pasta irmã, mantendo um único endereço, sem necessidade de CORS ou Node.js.
- **tests:** testes automatizados com Pytest, usando fixtures, parametrização, os quatro modelos, a base original da UCI e SQLite em memória.

## 2. Execução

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

## 3. API REST

| Método | Rota | Retorno principal |
|--------|------|-------------------|
| POST | /api/analises | 201 — análise criada |
| GET | /api/analises | 200 — lista de análises |
| DELETE | /api/analises/{id} | 204 — análise excluída |
| GET | /api/modelos | 200 — modelos disponíveis |

O POST recebe números JSON positivos e finitos. Desde a versão 2.3, BS é em mg/dL e BodyTemp em °C, tanto na entrada quanto na resposta; clientes antigos que enviavam mmol/L e °F precisam converter antes de chamar a API. Dados de entrada inválidos
retornam 422; JSON malformado pode retornar 400 ou 422 conforme o parser.
Modelo inexistente e tentativa de exclusão de ID inexistente retornam 404.
Falha de inferência ou banco retorna 500.

Exemplo fictício de requisição POST:

```json
{
  "Age": 28,
  "SystolicBP": 120,
  "DiastolicBP": 80,
  "BS": 135,
  "BodyTemp": 37.0,
  "HeartRate": 78,
  "modelo": "modelo_cart"
}
```

O modelo é opcional (padrão CART). A resposta contém os atributos,
ID, horário UTC, modelo utilizado, classe numérica e descrição de risco.
Não se apresenta um resultado clínico presumido; a classificação é executada
pelo modelo carregado.

## 4. Classes e modelos

Mapeamento confirmado pelo usuário: 0 — Baixo risco; 1 — Médio risco;
2 — Alto risco. A tradução é centralizada em services/predicao.py.
O CART original foi preservado. KNN, GaussianNB e SVM chegaram sem fit;
os originais estão em ML/originais/ e as cópias operacionais foram ajustadas
com os hiperparâmetros recebidos, StandardScaler e 801 registros de treino.
O front-end disponibiliza os quatro modelos automaticamente.

A entrada e a saída públicas da API passaram a usar BS em mg/dL e BodyTemp
em °C. O serviço converte esses valores para as unidades da UCI (mmol/L e °F)
antes da persistência e inferência. O CART recebe a conversão já presente
na versão 2.2 para mg/dL e °C, hipótese inferida dos limiares da árvore e ainda
pendente de confirmação. Os demais modelos continuam com o scaler no pipeline.
Não foi necessário treinar ou alterar nenhum .pkl. Veja ML/README.md.

Conversões aproximadas adotadas para manter a versão anterior:
- mg/dL = mmol/L × 18; mmol/L = mg/dL ÷ 18;
- °C = (°F − 32) × 5/9; °F = °C × 9/5 + 32.

Os formulários, a documentação Swagger e o histórico exibem mg/dL e °C.
O arquivo services/unidades.py centraliza as conversões.

## 5. Banco de dados

O SQLite é criado automaticamente em back-end/risco_materno.db.
A tabela analises guarda os seis atributos, classe, descrição, modelo,
identificador e horário. SQLAlchemy realiza inserção, consulta e remoção.

A estrutura e as unidades internas (BS em mmol/L e BodyTemp em °F)
da versão 2.2 foram mantidas: registros antigos e novos são convertidos na
resposta da API, sem migrar ou regravar o SQLite. Não converta os valores
diretamente no banco. Faça backup antes de atualizar. Se extrair em uma
nova pasta, copie risco_materno.db da versão 2.2 ou configure DB_PATH para
apontar para o banco existente. Bancos de versões anteriores à 2.1 exigem
migração de esquema; create_all não altera tabelas existentes.

## 6. Fluxo de execução para apresentação

1. Usuário preenche a SPA e escolhe o modelo.
2. JavaScript envia POST com JSON.
3. Marshmallow valida os dados.
4. Serviço ML carrega o pickle confiável e usa predict().
5. A classe é traduzida conforme o mapeamento confirmado.
6. SQLAlchemy salva a análise no SQLite e Marshmallow serializa o retorno.
7. SPA exibe o resultado e permite consultar/excluir pelo histórico.

## 7. Testes

No back-end, com o ambiente virtual ativo:

```bash
python -m pytest -v
```

O arquivo pytest.ini configura a descoberta dos testes e o caminho de importação.
As fixtures em tests/conftest.py criam uma aplicação e um banco em memória
independentes para cada teste, sem modificar o banco real.
O Pytest já está incluído em requirements.txt.

Os 33 testes verificam predição com os quatro modelos, persistência temporária,
listagem, remoção, validações, inexistência de modelo, frontend e a
especificação OpenAPI 3.0.3. Também verificam regressão de acurácia, unidades de entrada e saída, histórico legado e equivalência das predições dos quatro modelos nos 1.014 registros após conversão de ida e volta.

### Executar apenas testes de acurácia

```bash
python -m pytest -m acuracia -v -s
```

O CSV original da UCI (1.014 registros) está em tests/data; a suíte funciona
offline. Os testes calculam accuracy_score e comparam com referências
medidas nesta versão, admitindo queda de até 1 ponto percentual.
Este limite é de regressão de software, não de desempenho clínico.

| Modelo | UCI completa (n=1014) | Holdout agrupado (n=213) |
|---|---:|---:|
| CART (original + conversão de unidades inferida) | 90,93% | Não aferido |
| KNN | 85,90% | 60,09% |
| GaussianNB | 61,74% | 54,93% |
| SVM | 75,74% | 53,52% |

A base completa contém registros usados no treinamento, portanto os
resultados não são estimativas fora da amostra. O holdout dos novos modelos
é separado por perfil de atributos para evitar duplicatas entre as
partições, mas os hiperparâmetros recebidos podem ter sido escolhidos
usando a mesma base. O CART tem histórico de treino desconhecido;
não há uma avaliação independente dele neste pacote. Não use essas
métricas para escolher modelo de uso clínico.

Para reproduzir o ajuste dos três estimadores: python -m scripts.treinar_modelos.
As referências de regressão não são regravadas pelos testes nem pelo treino;
qualquer revisão deve ser explícita após nova medição.

Fonte: Ahmed, M. (2020). Maternal Health Risk [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5DP5D (CC BY 4.0). Detalhes em tests/data/README.md.

## 8. Limitações

Projeto local de demonstração. Não possui autenticação, autorização ou
controles completos de privacidade de dados de saúde. Não exponha à internet.
As métricas são de reprodução dos rótulos da UCI e não validam triagem,
diagnóstico ou tratamento; o pré-processamento do CART requer confirmação.
Arquivos pickle podem executar código: utilize somente arquivos confiáveis.
