
import joblib
import pandas as pd

# Carregar os arquivos
modelo = joblib.load('modelo.pkl')
scaler = joblib.load('normalizador.pkl')
encoder = joblib.load('onehot_encoder.pkl')
colunas_modelo = joblib.load('colunas_modelo.pkl')

# Dados do novo usuário
novo_usuario = pd.DataFrame([{
    'age': 25,
    'gender': 'Male',
    'occupation': 'Software Engineer',
    'sleep_duration': 7.5,
    'physical_activity_level': 60,
    'stress_level': 4,
    'bmi_category': 'Normal Weight',
    'blood_pressure': '120/80',
    'heart_rate': 65,
    'daily_steps': 8000,
    'sleep_disorder': 'None'
}])

# Separar pressão arterial
novo_usuario[
    ['systolic_blood_pressure', 'diastolic_blood_pressure']
] = (
    novo_usuario['blood_pressure']
    .str.split('/', expand=True)
    .astype(float)
)

novo_usuario = novo_usuario.drop(columns=['blood_pressure'])

# Aplicar normalização numérica
colunas_numericas = list(scaler.feature_names_in_)

dados_numericos = pd.DataFrame(
    scaler.transform(novo_usuario[colunas_numericas]),
    columns=colunas_numericas
)

# Aplicar One-Hot Encoding
colunas_categoricas = list(encoder.feature_names_in_)

dados_categoricos = pd.DataFrame(
    encoder.transform(novo_usuario[colunas_categoricas]),
    columns=encoder.get_feature_names_out(colunas_categoricas)
)

# Unir os dados
dados_processados = pd.concat(
    [dados_numericos, dados_categoricos],
    axis=1
)

# Garantir a ordem original das colunas
dados_processados = dados_processados.reindex(
    columns=colunas_modelo,
    fill_value=0
)

# Previsão
previsao = float(modelo.predict(dados_processados)[0])

# Classificação da previsão
if previsao >= 9:
    classificacao = 'Excelente'
elif previsao >= 7:
    classificacao = 'Boa'
elif previsao >= 5:
    classificacao = 'Regular'
else:
    classificacao = 'Baixa'

# Exibir relatório
usuario = novo_usuario.iloc[0]

print('\n' + '=' * 55)
print('           ANÁLISE DA QUALIDADE DO SONO')
print('=' * 55)

print('\nDADOS DO USUÁRIO')
print('-' * 55)

print(f"Idade:                  {usuario['age']} anos")
print(f"Gênero:                 {usuario['gender']}")
print(f"Ocupação:               {usuario['occupation']}")
print(f"Duração do sono:        {usuario['sleep_duration']} horas")
print(f"Atividade física:       {usuario['physical_activity_level']} min/dia")
print(f"Nível de estresse:      {usuario['stress_level']}/10")
print(f"Categoria de IMC:       {usuario['bmi_category']}")
print(f"Pressão arterial:       {usuario['systolic_blood_pressure']:.0f}/{usuario['diastolic_blood_pressure']:.0f} mmHg")
print(f"Frequência cardíaca:    {usuario['heart_rate']} bpm")
print(f"Passos diários:         {usuario['daily_steps']:,}".replace(',', '.'))
print(f"Distúrbio do sono:      {usuario['sleep_disorder']}")

print('\n' + '=' * 55)
print('                 RESULTADO')
print('=' * 55)

print(f'\nQualidade do sono prevista: {previsao:.2f}/10')
print(f'Classificação estimada:     {classificacao}')

print('\n' + '=' * 55)
