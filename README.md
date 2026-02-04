# 🤖 Bot Telegram - Análise de Sentimentos

Bot inteligente para Telegram que realiza análise de sentimentos em textos usando Machine Learning. O bot classifica mensagens como **Positivas**, **Negativas** ou **Neutras** com alto grau de confiança.

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![Telegram](https://img.shields.io/badge/Telegram-Bot-blue.svg)
![ML](https://img.shields.io/badge/ML-Scikit--learn-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📦 Pré-requisitos

- Python 3.7 ou superior
- Conta no Telegram
- Token de bot do Telegram (obtido via [@BotFather](https://t.me/botfather))

### O que acontece automaticamente:

1. ✅ Verifica se existe modelo treinado
2. ✅ Se não existir:
   - Baixa o dataset B2W-Reviews01 da internet
   - Treina o modelo de Machine Learning
   - Salva o modelo para uso futuro
3. ✅ Inicia o bot no Telegram
4. ✅ Fica aguardando mensagens para analisar

### Primeira execução

Na primeira execução, o bot irá:
- Tentar baixar o dataset B2W-Reviews01 de várias fontes
- Se não conseguir, criará um dataset sintético para demonstração
- Treinar o modelo (leva ~30 segundos)
- Salvar o modelo como `modelo_b2w_treinado.pkl`

### Execuções seguintes

Nas próximas execuções:
- Carrega o modelo já treinado instantaneamente
- Inicia o bot imediatamente
- Sem necessidade de treinar novamente

## 📊 Dataset

### Dataset B2W-Reviews01

O bot utiliza o **B2W-Reviews01**, um dataset público de reviews de produtos de e-commerce brasileiro contendo:

- 🛍️ **130.000+ avaliações** de clientes
- ⭐ **Ratings** de 1 a 5 estrelas
- 📝 **Textos** de reviews reais
- 🇧🇷 **Língua Portuguesa** - Ideal para análise em PT-BR

**Fonte:** [Americanas Tech - B2W Reviews](https://github.com/americanas-tech/b2w-reviews01)

### Dataset Sintético (Fallback)

Se o download falhar, o bot cria automaticamente um dataset sintético com:
- 15.000 amostras balanceadas
- 5.000 reviews positivos
- 5.000 reviews negativos
- 5.000 reviews neutros

### Arquitetura

O bot utiliza um pipeline clássico de NLP:

```
Texto Bruto → Limpeza → TF-IDF → Naive Bayes → Classificação
```

### Componentes

1. **Preprocessamento**
   - Conversão para minúsculas
   - Remoção de URLs, menções e hashtags
   - Remoção de pontuação e números
   - Normalização de espaços

2. **Vetorização (TF-IDF)**
   - 3.000 features máximas
   - Unigramas e bigramas (1-2 palavras)
   - Min DF: 2 (palavra deve aparecer em pelo menos 2 documentos)
   - Max DF: 0.8 (remove palavras muito frequentes)

3. **Classificador**
   - **Algoritmo:** Multinomial Naive Bayes
   - **Classes:** Positivo, Negativo, Neutro
   - **Acurácia:** ~85-90% (dependendo do dataset)

### Classificação de Sentimentos

```
Rating 1-2  → Negativo 😞
Rating 3    → Neutro  😐
Rating 4-5  → Positivo 😊
```

## 🎮 Comandos do Bot

| Comando | Descrição |
|---------|-----------|
| `/start` | Inicia o bot e mostra informações |
| `/help` | Exibe lista de comandos |
| `/info` | Mostra detalhes do modelo ML |
| `/stats` | Estatísticas de uso |
| `<texto>` | Envia qualquer texto para análise |

## 💬 Exemplo

### Exemplo 1: Análise Positiva

**Entrada:**
```
Produto excelente! Superou minhas expectativas. Recomendo muito!
```

**Saída:**
```
✨ Análise 😊

📝 Produto excelente! Superou minhas expectativas...

🎯 POSITIVO
📊 Confiança: 94.2%

📈 Probabilidades:
😊 positivo: 94.2% █████████
😞 negativo: 3.1% ▌
😐 neutro: 2.7% ▌
```

## 📁 Estrutura do Projeto

```
bot-telegram-sentimentos/
│
├── BotTelegram.py              # Script principal do bot
├── README.md                    # Documentação (este arquivo)
├── requirements.txt             # Dependências Python
├── modelo_b2w_treinado.pkl     # Modelo treinado (gerado automaticamente)
│
└── .gitignore                   # Arquivos ignorados pelo Git
```
