# iFood Feedback Analyzer (NLP & Sentiment Analysis)

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Pytorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

## Descrição do Projeto
Este projeto é uma aplicação Full Stack de **Data Science** focada na análise de sentimentos de comentários de clientes (reviews). Utilizando Processamento de Linguagem Natural (NLP) com modelos **Transformers (BERT/RoBERTa)**, o sistema classifica feedbacks como Positivos, Neutros ou Negativos em tempo real.

O objetivo é demonstrar como a IA pode ser aplicada para gerar valor de negócio, permitindo que empresas como o iFood identifiquem rapidamente a insatisfação de clientes e sejam proativos (Customer Experience).

## Tecnologias Utilizadas
* **Python 3.10+**
* **Streamlit:** Para interface Web interativa e ágil.
* **Transformers (Hugging Face):** Utilização do modelo `cardiffnlp/twitter-xlm-roberta-base-sentiment` (State-of-the-art para redes sociais/reviews).
* **PyTorch & SciPy:** Para cálculos matemáticos e inferência do modelo.
* **Pandas & NumPy:** Manipulação e visualização de dados.

## Por que usar XLM-RoBERTa?
Diferente de bibliotecas baseadas em léxicos (como TextBlob) que analisam palavras isoladas, este projeto utiliza um modelo de **Deep Learning** treinado em milhões de tweets. Isso permite que o sistema entenda:
* Contexto complexo.
* Ironia e gírias.
* Multilinguismo (funciona bem em PT-BR e outros idiomas).

## Como Rodar o Projeto

### Pré-requisitos
Certifique-se de ter o Python instalado em sua máquina.

### Passo a Passo
1. Clone o repositório e entre na pasta do projeto:
```bash
git clone [https://github.com/seu-usuario/analisador-sentimentos.git](https://github.com/mandiilorenzo/analisador-sentimentos.git)
cd analisador-sentimentos
```

2. Crie um ambiente virtual:
```bash
#Linux/Mac
python3 -m venv venv
source venv/bin/activate

#Windows
python -m venv venv
.\venv\Scripts\activate
```

3. Instale as dependências:
```bash
#Linux
pip3 install -r requirements.txt

#Windows
pip install -r requirements.txt
```

4. Rode o app:
```bash
streamlit run app.py
```

5. Acesse no navegador:
```bash
http://localhost:8501