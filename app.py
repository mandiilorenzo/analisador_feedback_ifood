import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import numpy as np
import pandas as pd
import torch

st.set_page_config(page_title="Análise de Sentimentos iFood", page_icon="🍕", layout="centered")

st.markdown("""
<style>
    .stButton>button {
        background-color: #EA1D2C;
        color: white;
        border-radius: 5px;
        border: none;
        cursor: pointer;
        transition: background-color 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #b3121e;
        color: white;
    }
    .positive { color: #00A868; font-weight: bold; }
    .negative { color: #EA1D2C; font-weight: bold; }
    .neutral { color: #F7C800; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("Análise de Feedback iFood")

st.write("### Analisador de Sentimentos com IA")
st.markdown("---")

@st.cache_resource
def load_model():
    with st.spinner('🔄 Carregando modelo de análise de sentimentos...'):
        model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, 
                use_fast=False,
                truncation_side='left'
            )
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            return tokenizer, model, "Modelo carregado com sucesso!"
        except Exception as e:
            return None, None, f"Erro: {str(e)}"

tokenizer, model, load_status = load_model()

if model is None:
    st.error(load_status)
    st.stop()

def process_sentiment(text):
    try:
        encoded_input = tokenizer(
            text, 
            return_tensors='pt',
            truncation=True,
            max_length=512,
            padding=True
        )
        
        with torch.no_grad():
            output = model(**encoded_input)
        
        scores = output[0][0].detach().numpy()
        scores = softmax(scores)

        labels = ["Negativo", "Neutro", "Positivo"]
        emojis = ["😠", "😐", "🥰"]
        colors = ["#EA1D2C", "#F7C800", "#00A868"]
        
        top_category = np.argmax(scores)
        
        return labels[top_category], emojis[top_category], colors[top_category], scores
        
    except Exception as e:
        return f"Erro na análise: {str(e)}", "#FF0000", None

user_text = st.text_area(
    "**Cole aqui o comentário do cliente:**", 
    height=150, 
    placeholder="Ex: A comida chegou fria e o entregador foi rude.\nEx: Adorei! Chegou rápido e bem embalado."
)

col1, col2, col3 = st.columns([2,1,2])
with col2:
    analyze_btn = st.button("Analisar Sentimento", use_container_width=True)

if analyze_btn:
    if not user_text.strip():
        st.warning("Por favor, digite algum texto para analisar.")
    else:
        with st.spinner("Analisando o sentimento..."):
            sentiment, emoji, color, scores = process_sentiment(user_text)
        
        if "Erro" in sentiment:
            st.error(sentiment)
        else:
            st.subheader(f"Resultado: {sentiment} {emoji}")
            
            st.markdown(
                f"""<div style='background-color:{color}; padding:15px; border-radius:8px; color:white; 
                font-weight:bold; text-align:center; font-size:18px'>O tom deste comentário é {sentiment.upper()}</div>""", 
                unsafe_allow_html=True
            )
            
            st.divider()
            
            st.write("**Detalhamento das Probabilidades:**")
            
            chart_data = pd.DataFrame({
                "Sentimento": ["Negativo", "Neutro", "Positivo"],
                "Confiança": [scores[0], scores[1], scores[2]]
            })
            
            st.bar_chart(chart_data.set_index("Sentimento"), use_container_width=True)
            
            st.write("**Sugestões de Ação:**")
            if sentiment == "Negativo":
                st.error("""
                - 🚨 Abrir ticket prioritário para CX
                - 📞 Contatar o cliente para entender o problema  
                - 🏪 Notificar o restaurante/entregador
                - 📊 Coletar feedback para melhoria contínua
                """)
            elif sentiment == "Positivo":
                st.success("""
                - ✨ Agradecer o cliente pelo feedback
                - ⭐ Incentivar avaliação pública no app
                - 🏆 Destacar restaurante/entregador
                - 📈 Compartilhar caso de sucesso
                """)
            else:
                st.info("""
                - 📝 Registrar feedback para análise futura
                - 🔄 Monitorar próximas interações
                - 📈 Identificar oportunidades de melhoria
                """)

st.markdown("---")
st.caption("🚀 Desenvolvido para fins de estudo | Modelo: XLM-RoBERTa Multilingual")
st.caption("💡 **Dica:** Funciona melhor com textos em português, inglês, espanhol e francês")