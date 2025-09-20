#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# Configuração de visualização
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

# ==================== CARREGAR E PREPARAR DADOS ====================
# Supondo que seu DataFrame seja 'df'
df = pd.read_parquet('all_locations_ML.parquet')
df.head()

#%%
# Features otimizadas baseadas na análise de correlação
optimized_features = [
    'Temp', 'RelH', 'L1', 'Door', 'Win', 'Hour', 'TimeOfDay', 'Dataset', 'NID'
]

# Adicionar features de interação
df['Temp_Door'] = df['Temp'] * df['Door']
df['Temp_Win'] = df['Temp'] * df['Win']
optimized_features.extend(['Temp_Door', 'Temp_Win'])

X = df[optimized_features]
y = df['Occ']

# One-hot encoding para variáveis categóricas
X = pd.get_dummies(X, columns=['Dataset', 'NID'], drop_first=True)

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==================== PIPELINE COM SMOTE ====================
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1  # Usar todos os processadores
    ))
])

# ==================== TREINAR O MODELO ====================
print("🔄 Treinando o modelo...")
pipeline.fit(X_train, y_train)

# ==================== FAZER PREVISÕES ====================
print("🔮 Fazendo previsões...")
y_pred = pipeline.predict(X_test)
y_pred_proba = pipeline.predict_proba(X_test)  # Probabilidades para cada classe

# ==================== AVALIAR RESULTADOS ====================
print("\n" + "="*60)
print("📊 RESULTADOS DO MODELO - PREVISÃO DE OCUPAÇÃO")
print("="*60)

# 1. ACURÁCIA GERAL
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Acurácia Geral: {accuracy:.4f} ({accuracy*100:.2f}%)")

# 2. RELATÓRIO DE CLASSIFICAÇÃO DETALHADO
print("\n📋 Relatório de Classificação por Classe:")
print(classification_report(y_test, y_pred, 
                          target_names=['0 Ocupantes', '1 Ocupante', '2 Ocupantes']))

# 3. MATRIZ DE CONFUSÃO
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['0', '1', '2'], 
            yticklabels=['0', '1', '2'])
plt.xlabel('Previsto')
plt.ylabel('Real')
plt.title('Matriz de Confusão - Previsão de Ocupação')
plt.tight_layout()
plt.show()

# 4. VALIDAÇÃO CRUZADA
print("🔄 Executando validação cruzada...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X_train, y_train, 
                           cv=cv, scoring='f1_weighted', n_jobs=-1)

print(f"📊 F1-Score com Validação Cruzada (5 folds):")
print(f"   Média: {cv_scores.mean():.4f}")
print(f"   Desvio Padrão: {cv_scores.std():.4f}")
print(f"   Intervalo: [{cv_scores.mean() - 2*cv_scores.std():.4f}, "
      f"{cv_scores.mean() + 2*cv_scores.std():.4f}]")

# 5. IMPORTÂNCIA DAS FEATURES
feature_importances = pipeline.named_steps['classifier'].feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importances
}).sort_values('Importance', ascending=False)

print("\n🏆 Top 10 Features Mais Importantes:")
print(importance_df.head(10))

plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=importance_df.head(15))
plt.title('Top 15 Features Mais Importantes para Prever Ocupação')
plt.tight_layout()
plt.show()

# 6. ANÁLISE DAS PROBABILIDADES
print("\n🎲 Análise das Probabilidades de Previsão:")
prob_df = pd.DataFrame(y_pred_proba, columns=['Prob_0', 'Prob_1', 'Prob_2'])
prob_df['Predito'] = y_pred
prob_df['Real'] = y_test.reset_index(drop=True)

print("Distribuição das probabilidades máximas:")
print(f"   Média: {prob_df[['Prob_0', 'Prob_1', 'Prob_2']].max(axis=1).mean():.4f}")
print(f"   Mínima: {prob_df[['Prob_0', 'Prob_1', 'Prob_2']].max(axis=1).min():.4f}")

# 7. EXEMPLOS DE PREVISÕES
print("\n🔍 Exemplos de Previsões (primeiras 10 amostras do teste):")
results_sample = pd.DataFrame({
    'Real': y_test.iloc[:10].values,
    'Predito': y_pred[:10],
    'Prob_0': prob_df['Prob_0'].iloc[:10].round(3),
    'Prob_1': prob_df['Prob_1'].iloc[:10].round(3),
    'Prob_2': prob_df['Prob_2'].iloc[:10].round(3)
})
print(results_sample)

# ==================== INTERPRETAÇÃO DOS RESULTADOS ====================
print("\n" + "="*60)
print("🤔 COMO INTERPRETAR OS RESULTADOS:")
print("="*60)
print("• Acurácia > 70%: Bom desempenho")
print("• F1-Score > 0.7: Balanceamento entre Precision e Recall")
print("• Recall alto para classe 2: Modelo detecta bem quando há 2 pessoas")
print("• Features importantes: Mostram quais dados são mais relevantes")
print("• Matriz de confusão: Revela padrões de erro específicos")

#%%
# Remover L2 (redundante com L1) e adicionar mais features temporais
features_otimizadas = [
    'Temp', 'RelH', 'L1', 'Door', 'Win', 'Hour', 
    'TimeOfDay', 'Dataset', 'NID'
]

# Adicionar features de interação temporal
df['Hora_Avancada'] = ((df['Hour'] >= 8) & (df['Hour'] <= 18)).astype(int)
df['Fim_de_Semana'] = (df['Day'].dt.dayofweek >= 5).astype(int)  # Se tiver data

from xgboost import XGBClassifier

# Substituir no pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('classifier', XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False
    ))
])

# Identificar padrões de erro
erros = X_test.copy()
erros['Real'] = y_test.values
erros['Predito'] = y_pred
erros['Erro'] = (y_test != y_pred)

# Analisar onde o modelo mais erra
erros_por_hora = erros.groupby('Hour')['Erro'].mean()
erros_por_dataset = erros.groupby('Dataset')['Erro'].mean()

#%%
# Criar DataFrame completo com resultados
resultados_df = X_test.copy()
resultados_df['Occ_Real'] = y_test.values
resultados_df['Occ_Predito'] = y_pred
resultados_df['Prob_0'] = y_pred_proba[:, 0]
resultados_df['Prob_1'] = y_pred_proba[:, 1]
resultados_df['Prob_2'] = y_pred_proba[:, 2]
resultados_df['Acerto'] = (y_test.values == y_pred)

# Salvar em CSV
resultados_df.to_csv('resultados_ocupacao_completo.csv', index=False)
print("💾 Dataset completo com resultados salvo: 'resultados_ocupacao_completo.csv'")

# %%
# DataFrame mais enxuto
previsoes_df = pd.DataFrame({
    'Indice_Original': y_test.index,
    'Occ_Real': y_test.values,
    'Occ_Predito': y_pred,
    'Probabilidade_0': y_pred_proba[:, 0].round(4),
    'Probabilidade_1': y_pred_proba[:, 1].round(4),
    'Probabilidade_2': y_pred_proba[:, 2].round(4),
    'Acertou': (y_test.values == y_pred)
})

previsoes_df.to_csv('previsoes_ocupacao.csv', index=False)
print("💾 Previsões salvas: 'previsoes/previsoes_ocupacao.csv'")

# %%
from sklearn.metrics import precision_score, recall_score

# Calcular métricas detalhadas
metricas = {
    'acuracia': accuracy_score(y_test, y_pred),
    'f1_score_weighted': f1_score(y_test, y_pred, average='weighted'),
    'precision_0': precision_score(y_test, y_pred, labels=[0], average=None)[0],
    'recall_0': recall_score(y_test, y_pred, labels=[0], average=None)[0],
    'precision_1': precision_score(y_test, y_pred, labels=[1], average=None)[0],
    'recall_1': recall_score(y_test, y_pred, labels=[1], average=None)[0],
    'precision_2': precision_score(y_test, y_pred, labels=[2], average=None)[0],
    'recall_2': recall_score(y_test, y_pred, labels=[2], average=None)[0],
    'data_execucao': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
}

metricas_df = pd.DataFrame([metricas])
metricas_df.to_csv('trainning/metricas_desempenho.csv', index=False)
print("💾 Métricas de desempenho salvas: 'metricas_desempenho.csv'")

# %%
importancia_features = pd.DataFrame({
    'Feature': X.columns,
    'Importancia': pipeline.named_steps['classifier'].feature_importances_
}).sort_values('Importancia', ascending=False)

importancia_features.to_csv('trainning/importancia_features.csv', index=False)

# %%
import joblib

joblib.dump(pipeline, 'model/modelo_ocupacao.pkl')
joblib.dump(X.columns.tolist(), 'model/colunas_modelo.pkl')

# %%
report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()
report_df.to_csv('trainning/relatorio_classificacao.csv')

#%%
def salvar_resultados_completos(X_test, y_test, y_pred, y_pred_proba, pipeline, nome_base='resultados_ocupacao'):
    """
    Salva todos os resultados em arquivos CSV
    """
    import pandas as pd
    import joblib
    from sklearn.metrics import classification_report, accuracy_score, f1_score
    
    # 1. DataFrame com previsões
    resultados_df = X_test.copy()
    resultados_df['Occ_Real'] = y_test.values
    resultados_df['Occ_Predito'] = y_pred
    for i in range(y_pred_proba.shape[1]):
        resultados_df[f'Prob_Classe_{i}'] = y_pred_proba[:, i]
    resultados_df['Acerto'] = (y_test.values == y_pred)
    
    resultados_df.to_csv(f'{nome_base}_completo.csv', index=False)
    
    # 2. Métricas de desempenho
    metricas = {
        'acuracia': accuracy_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred, average='weighted'),
        'data_execucao': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    pd.DataFrame([metricas]).to_csv(f'{nome_base}_metricas.csv', index=False)
    
    # 3. Feature importances
    importancia_df = pd.DataFrame({
        'feature': X_test.columns,
        'importance': pipeline.named_steps['classifier'].feature_importances_
    }).sort_values('importance', ascending=False)
    importancia_df.to_csv(f'{nome_base}_feature_importance.csv', index=False)
    
    # 4. Modelo treinado
    joblib.dump(pipeline, f'{nome_base}_modelo.pkl')
    
    print(f"✅ Todos os resultados salvos com prefixo: '{nome_base}_'")

# Usar a função
salvar_resultados_completos(X_test, y_test, y_pred, y_pred_proba, pipeline)
 