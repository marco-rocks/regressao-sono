
# Previsão da Qualidade do Sono com Machine Learning

Projeto de Machine Learning desenvolvido em Python para estimar a qualidade do sono a partir de características comportamentais e fisiológicas.

A proposta é utilizar dados como duração do sono, idade, nível de estresse, atividade física e frequência cardíaca para treinar um modelo capaz de realizar previsões sobre a qualidade do sono.

## Objetivo

Desenvolver um modelo de regressão capaz de estimar a variável `quality_of_sleep` com base em diferentes características de um indivíduo.

O projeto também contempla uma etapa de simulação, permitindo inserir informações de um novo perfil e obter uma previsão utilizando o modelo treinado.

## Tecnologias utilizadas

- **Python:** linguagem utilizada no desenvolvimento.
- **Pandas:** manipulação e preparação dos dados.
- **Scikit-learn:** pré-processamento, treinamento e avaliação do modelo.
- **Joblib:** exportação e carregamento dos artefatos do modelo.

## Variáveis utilizadas

O modelo utiliza variáveis numéricas e categóricas:

| Tipo | Variáveis |
|---|---|
| Numéricas | Idade, duração do sono, nível de atividade física, nível de estresse, frequência cardíaca, passos diários e pressão arterial sistólica e diastólica. |
| Categóricas | Gênero, ocupação, categoria de IMC e distúrbio do sono. |

A variável alvo utilizada é `quality_of_sleep`.

## Etapas do desenvolvimento

### 1. Preparação dos dados

- Tratamento de valores ausentes.
- Separação da pressão arterial em valores sistólicos e diastólicos.
- Organização das variáveis numéricas e categóricas.

### 2. Pré-processamento

Foram utilizadas técnicas para transformar os dados antes do treinamento:

- **One-Hot Encoding:** conversão de variáveis categóricas em representações numéricas.
- **MinMaxScaler:** normalização das variáveis numéricas.

### 3. Treinamento do modelo

Foi utilizada a **Regressão Linear (Linear Regression)**, um algoritmo de aprendizado supervisionado voltado à previsão de valores numéricos.

O modelo aprende relações entre as variáveis de entrada e a qualidade do sono registrada na base de dados.

### 4. Avaliação do modelo

O desempenho foi analisado por meio de quatro métricas:

| Métrica | Resultado | Interpretação |
|---|---:|---|
| MAE | 0,50 | O erro absoluto médio das previsões foi de aproximadamente 0,50 ponto. |
| MSE | 0,41 | Média dos erros ao quadrado, penalizando mais os erros elevados. |
| RMSE | 0,64 | Erro quadrático médio em uma escala comparável à variável prevista. |
| R² | 0,78 | O modelo explicou aproximadamente 78% da variabilidade da variável alvo no conjunto avaliado. |

## Simulação de previsões

Além do treinamento, foi desenvolvido um script Python para realizar previsões com novos dados.

O processo consiste em:

1. Carregar o modelo treinado e os objetos de pré-processamento.
2. Informar as características de um novo perfil.
3. Aplicar as mesmas transformações utilizadas no treinamento.
4. Gerar uma estimativa da qualidade do sono.

Os artefatos utilizados incluem:

- `modelo.pkl`
- `normalizador.pkl`
- `onehot_encoder.pkl`
- `colunas_modelo.pkl`

## Como executar

Instale as bibliotecas necessárias:

```bash
pip install -r requirements.txt
```

Com os arquivos do modelo exportados e disponíveis no diretório esperado pelo script, execute:

```bash
python simulacao.py
```

## Aprendizados

O desenvolvimento deste projeto permitiu aprofundar conhecimentos em:

- Preparação e transformação de dados.
- Codificação de variáveis categóricas.
- Normalização de dados.
- Aprendizado supervisionado.
- Regressão e avaliação de modelos.
- Exportação e utilização de modelos treinados em aplicações Python.

**Projeto desenvolvido para fins de estudo e prática em Machine Learning.**

As previsões são estimativas produzidas por um modelo computacional e não representam avaliações ou diagnósticos clínicos.
