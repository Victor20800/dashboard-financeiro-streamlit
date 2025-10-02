
import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

@st.cache_data
def preparar_dados_recentes(ticker, num_dias_passado, janela_curta, janela_longa, janela_vol):
    dados = yf.download(ticker, period='2y', auto_adjust=True)

    if isinstance(dados.columns, pd.MultiIndex):
        dados.columns = ['_'.join(col).strip() for col in dados.columns.values]

    dados.ta.rsi(append=True)
    close_column = 'Close' if 'Close' in dados.columns else f'Close_{ticker.replace(".SA", "")}'
    if close_column not in dados.columns:
        close_column = next((col for col in dados.columns if 'Close' in col), None)
        if close_column is None:
            raise ValueError("Could not find the 'Close' column in the DataFrame.")


    dados.loc[:, 'Retorno'] = dados[close_column].pct_change()
    dados.loc[:, 'MA_Curta'] = dados[close_column].rolling(window=janela_curta).mean()
    dados.loc[:, 'MA_Longa'] = dados[close_column].rolling(window=janela_longa).mean()
    dados.loc[:, 'Dist_MA_Curta'] = (dados[close_column] / dados['MA_Curta']) - 1
    dados.loc[:, 'Dist_MA_Longa'] = (dados[close_column] / dados['MA_Longa']) - 1
    dados.loc[:, 'Volatilidade'] = dados['Retorno'].rolling(window=janela_vol).std()

    dados[np.isinf(dados)] = np.nan

    #feature passado
    features_base = ['Retorno',  'Dist_MA_Curta', 'Dist_MA_Longa', 'Volatilidade', 'RSI_14'] # Included RSI_14 in features_base

    for feature in features_base:
        for i in range(1, num_dias_passado + 1):
            dados.loc[:, f'{feature}_D-{i}'] = dados[feature].shift(i).fillna(0)

    return dados.dropna()

#interface
st.title('Previsão de direção do ativo (VALE3.SA)')

try:
    modelo = joblib.load('modelo_vale3.pkl')
    features = joblib.load('features_vale3.pkl')
#obter dados recentes
    dados_recentes = preparar_dados_recentes('VALE3.SA', 5, 42, 252, 21)
    #pegar ultima linha que contem features
    ultima_linha = dados_recentes[features].tail(1) # Corrected typo

#fazer previsão de oobter probabilidades
    previsao = modelo.predict(ultima_linha)[0]
    probabilidades = modelo.predict_proba(ultima_linha)[0]

    #traduzir resultado
    resultado = "ALTA" if previsao ==1 else "BAIXA"
    confianca = probabilidades[1] if previsao ==1 else probabilidades[0]

    #exibir resultados
    st.write('---')
    st.header(f'A previsão para o proximo pregão é de: **{resultado}**')
    st.subheader(f'Grau de confiança do modelo: **{confianca:.2%}**')
    st.write("""
    *Disclaimer: Esta é  uma previsão gerada por um modelo de machine learning com fins educacionais.
    Não representa um recomendação de investimento.*
    """)

    with st.expander("Ver features utilizadasna ultima previsão"):
        st.dataframe(ultima_linha)

except  FileNotFoundError:
    st.error("Erro: arquivo do modelo('modelo_vale3.pkl) não encontrado, por favor, execute script 'treinar_modelo.py' primeiro.")
except Exception as e:
    st.error(f"Ocorreu um erro inesperado: {e}")