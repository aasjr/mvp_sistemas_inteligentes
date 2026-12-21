# Fonte dos dados

Ahmed, M. (2020). Maternal Health Risk [Dataset]. UCI Machine Learning Repository.
DOI: https://doi.org/10.24432/C5DP5D
Página: https://archive.ics.uci.edu/dataset/863/maternal+health+risk
ZIP original: https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip
Licença: Creative Commons Attribution 4.0 International
(https://creativecommons.org/licenses/by/4.0/).

maternal_health_risk.csv: cópia byte a byte do CSV do ZIP oficial, com nome
simplificado, 1.014 linhas de dados e sete colunas. Não removemos duplicatas,
não alteramos os valores nem imputamos entradas. A tradução do alvo para
0/1/2 ocorre em memória nos testes e no treinamento. O arquivo tem 562
linhas repetidas além da primeira ocorrência e 416 perfis distintos dos
seis atributos. Não contém identificador de paciente.

divisao.json: índices originais de treino e holdout agrupados por perfil;
801 registros de treino, 213 de teste. Apenas KNN, NB e SVM foram ajustados
com essa divisão. Não sabemos quais registros treinaram o CART original.

referencias_acuracia.json: resultados medidos para regressão de desempenho;
a tolerância de 0,01 é de 1 ponto percentual e não é um critério clínico.
O CSV pode ser usado localmente, sem conexão com a UCI durante os testes.
