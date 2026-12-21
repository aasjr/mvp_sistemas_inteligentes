# Modelos de classificação

Os quatro arquivos .pkl na raiz de ML são utilizados pela API.

- modelo_cart.pkl: original do usuário, preservado byte a byte e já ajustado.
- modelo_knn.pkl: StandardScaler + KNeighborsClassifier (13 vizinhos,
  métrica Manhattan, pesos por distância).
- modelo_nb.pkl: StandardScaler + GaussianNB (var_smoothing = 0.1873817422860384).
- modelo_svm.pkl: StandardScaler + SVC (C=100, kernel RBF, gamma=scale,
  random_state=7).

Os três arquivos enviados nesta atualização não estavam ajustados: guardavam
somente a configuração do estimador. Permanecem intactos em ML/originais/.
As cópias operacionais foram ajustadas com os hiperparâmetros enviados,
sem nova otimização, em 801 registros da UCI, e incluem o scaler. A API recebe mg/dL e °C desde a versão 2.3. Antes da persistência e
inferência, converte os valores para as unidades originais da UCI (mmol/L e °F).

CART: os limiares internos de BS (aprox. 116–306) e BodyTemp (aprox. 36–39)
indicam que o treinamento provavelmente usou mg/dL e °C. Aplicamos BS*18
e (BodyTemp-32)*5/9 apenas na entrada do CART, tanto na API quanto na avaliação.
Os demais modelos recebem mmol/L e °F. Os pickles não foram alterados na versão 2.3.
Essa hipótese precisa ser confirmada no notebook usado pelo usuário para
gerar o CART; não constitui garantia de que o pré-processamento original
inteiro foi reproduzido. O resultado com dados brutos é 500/1014 (49,31%);
com essas conversões é 922/1014 (90,93%). Não selecionar conversões com base
apenas na acurácia; as unidades devem ser confirmadas na origem.

### Reproduzir o ajuste dos três modelos

A partir de back-end, com as dependências instaladas:

```bash
python -m scripts.treinar_modelos
```

O script modifica as três cópias operacionais e a divisão, nunca os originais
nem o CART. Não é executado automaticamente ao iniciar a API ou o Pytest.
A divisão foi gerada com scikit-learn 1.6.1, usando StratifiedGroupKFold,
primeiro fold de cinco, seed 7, grupos pelos seis atributos.

Novos modelos devem implementar predict(), receber os seis atributos
(originais ou com pipeline que realize as transformações necessárias) e
prever 0 (Baixo), 1 (Médio), 2 (Alto). Para substituir o CART por um pipeline
com conversões embutidas, revise a regra especial em services/predicao.py.
Reinicie o servidor após substituir qualquer modelo para limpar o cache.
Somente execute arquivos pickle de origem confiável.
