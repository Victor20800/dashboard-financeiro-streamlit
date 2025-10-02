import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.express as px
from datetime import datetime

st.set_page_config(layout="wide")

st.title('Dashboard de Análise de Ativos')
st.write('Este dashboard realiza a análise comparativa de múltiplos ativos.')
st.write('---')

st.sidebar.header('Parâmetros da Análise')

tickers_input = st.sidebar.text_input(
    'Digite os Tickers (separados por vírgula e espaço)', 
    'PETR4.SA, VALE3.SA, ^BVSP'
)

data_inicio = st.sidebar.date_input('Selecione a Data de Início', datetime(2020, 1, 1))
data_fim = st.sidebar.date_input('Selecione a Data de Fim', datetime.now())

if st.sidebar.button('Analisar'):
    
    
    # Adicionamos um spinner para dar feedback ao usuário enquanto os dados são processados
    with st.spinner('Buscando e processando dados... Por favor, aguarde.'):
        
        tickers = [ticker.strip() for ticker in tickers_input.split(',')]
        
        # 2. Download dos dados
        try:
            dados = yf.download(tickers, start=data_inicio, end=data_fim, auto_adjust=True)['Close']
            
            # Verifica se o DataFrame não está vazio
            if dados.empty:
                st.error('Nenhum dado encontrado para os tickers no período selecionado. Verifique os nomes.')
            else:
                # 3. Cálculo dos retornos e retorno acumulado
                retornos = dados.pct_change()
                retorno_acumulado = (1 + retornos).cumprod()
                retorno_acumulado = retorno_acumulado.reset_index()

                # 4. Preparação dos dados para o gráfico (formato longo)
                retorno_acumulado_long = retorno_acumulado.melt(
                    id_vars='Date',
                    value_vars=tickers,
                    var_name='Ativo',
                    value_name='Retorno Acumulado'
                )

                # 5. Geração do gráfico com Plotly
                fig = px.line(
                    retorno_acumulado_long,
                    x='Date',
                    y='Retorno Acumulado',
                    color='Ativo',
                    title='Comparação de Desempenho'
                )
                
                fig.update_layout(
                    xaxis_title='Data',
                    yaxis_title='Crescimento de R$1,00',
                    legend_title='Ativos'
                )
                
                # 6. Exibição do gráfico no Streamlit
                st.success('Análise concluída!')
                st.plotly_chart(fig, use_container_width=True) # Comando para mostrar gráficos do Plotly

        except Exception as e:
            st.error(f"Ocorreu um erro: {e}. Verifique se os nomes dos tickers estão corretos e tente novamente.")