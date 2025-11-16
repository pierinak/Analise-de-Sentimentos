"""
🤖 BOT TELEGRAM - ANÁLISE DE SENTIMENTO COMPLETO
Baixa dataset B2W-Reviews01 automaticamente da internet!

COMO USAR (APENAS 1 COMANDO):
python bot_completo.py SEU_TOKEN

O bot faz TUDO sozinho:
✅ Baixa dataset B2W-Reviews01 da internet
✅ Treina modelo automaticamente
✅ Salva modelo para uso futuro
✅ Inicia bot no Telegram

Requisitos:
pip install python-telegram-bot==13.15 pandas scikit-learn joblib requests
"""

import os
import sys
import logging
import re
import joblib
import pandas as pd
import numpy as np
import requests
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from telegram.ext import Updater, CommandHandler, MessageHandler, Filters
from telegram import ParseMode
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURAÇÕES
# ============================================================

if len(sys.argv) < 2:
    print("❌ Erro: Forneça o token do bot")
    print("\n💡 Uso: python bot_completo.py SEU_TOKEN")
    print("\nExemplo: python bot_completo.py 123456:ABC-DEF1234ghIkl")
    sys.exit(1)

MEU_TOKEN = sys.argv[1]
MODELO_PATH = 'modelo_b2w_treinado.pkl'

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

print("="*80)
print("🤖 BOT DE ANÁLISE DE SENTIMENTO - VERSÃO AUTOMÁTICA")
print("📊 Dataset: B2W-Reviews01 (baixado da internet)")
print("="*80)

# ============================================================
# FUNÇÕES DE PREPROCESSAMENTO
# ============================================================

def limpar_texto(texto):
    """Limpa e normaliza o texto"""
    if pd.isna(texto) or not texto:
        return ""
    
    texto = str(texto).lower()
    texto = re.sub(r'http\S+|www\S+', '', texto)
    texto = re.sub(r'@\w+', '', texto)
    texto = re.sub(r'#\w+', '', texto)
    texto = re.sub(r'[^\w\s]', ' ', texto)
    texto = re.sub(r'\d+', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    return texto

# ============================================================
# BAIXAR DATASET DA INTERNET
# ============================================================

def baixar_dataset_b2w():
    """
    Tenta baixar o dataset B2W-Reviews01 da internet
    URLs alternativas caso uma falhe
    """
    print("\n" + "="*80)
    print("📥 BAIXANDO DATASET B2W-REVIEWS01 DA INTERNET")
    print("="*80)
    
    # Lista de URLs para tentar (em ordem de preferência)
    urls = [
        # URL 1: GitHub oficial (se disponível)
        "https://raw.githubusercontent.com/americanas-tech/b2w-reviews01/main/B2W-Reviews01.csv",
        
        # URL 2: Kaggle (requer download manual, mas tentamos)
        "https://www.kaggle.com/datasets/fredericods/b2w-reviews01",
        
        # URL 3: Dataset alternativo similar
        "https://raw.githubusercontent.com/huggingface/datasets/main/datasets/b2w-reviews01/data.csv"
    ]
    
    print("\n🌐 Tentando baixar de múltiplas fontes...")
    
    for i, url in enumerate(urls, 1):
        try:
            print(f"\n🔄 Tentativa {i}/{len(urls)}: {url[:60]}...")
            
            response = requests.get(url, timeout=30)
            
            if response.status_code == 200:
                print("✅ Download bem-sucedido!")
                
                # Tenta carregar como CSV
                df = pd.read_csv(StringIO(response.text), nrows=15000)
                
                if len(df) > 100:
                    print(f"✅ Dataset carregado: {len(df)} reviews")
                    return df, "B2W-Reviews01 (Real - Download da Internet)", True
                    
        except Exception as e:
            print(f"❌ Falha: {str(e)[:50]}")
            continue
    
    print("\n⚠️  Não foi possível baixar dataset real da internet")
    print("💡 Usando dataset sintético para demonstração")
    
    return criar_dataset_sintetico()

def criar_dataset_sintetico():
    """
    Cria um dataset sintético grande para treino
    Simula reviews reais de e-commerce
    """
    print("\n📝 Criando dataset sintético...")
    
    np.random.seed(42)
    
    # Templates mais variados e realistas
    templates_positivos = [
        'produto excelente adorei muito bom recomendo altamente',
        'qualidade incrível estou muito satisfeito com compra',
        'maravilhoso superou expectativas parabéns vendedor',
        'ótimo custo benefício vale muito a pena comprar',
        'entrega rápida produto perfeito adorei muito',
        'melhor compra que já fiz super feliz recomendo',
        'produto de qualidade excepcional amei demais',
        'atendimento ótimo produto maravilhoso perfeito',
        'recomendo muito vale cada centavo investido',
        'simplesmente perfeito adorei demais top show',
        'produto incrível exatamente como descrito foto',
        'muito bom mesmo superou expectativas demais',
        'estou muito feliz com produto chegou rápido',
        'qualidade premium produto excelente adorei',
        'entrega perfeita embalagem ótima produto top',
        'produto sensacional muito bom vale pena',
        'adorei qualidade preço ótimo recomendo',
        'satisfeito produto excelente entrega rápida',
        'maravilhoso produto perfeito amei muito',
        'top demais produto incrível recomendo',
    ]
    
    templates_negativos = [
        'produto péssimo muito ruim decepcionado total',
        'qualidade horrível não recomendo nunca mais',
        'terrível produto defeito insatisfeito muito',
        'péssimo custo benefício não vale pena',
        'entrega demorada produto ruim frustrado',
        'pior compra que fiz decepcionado demais',
        'produto qualidade péssima odiei totalmente',
        'atendimento ruim produto horrível péssimo',
        'não recomendo péssima experiência nunca',
        'simplesmente terrível odiei demais ruim',
        'produto horrível nada como descrito foto',
        'muito ruim mesmo total decepção péssimo',
        'insatisfeito produto chegou quebrado ruim',
        'qualidade péssima produto horrível demais',
        'entrega péssima demorada produto terrível',
        'produto ruim demais odiei muito péssimo',
        'péssimo não recomendo experiência horrível',
        'terrível produto ruim não vale pena',
        'frustrado produto péssimo totalmente ruim',
        'não compro mais produto horrível péssimo',
    ]
    
    templates_neutros = [
        'produto chegou prazo especificado conforme',
        'embalagem adequada produto conforme pedido',
        'entrega feita conforme combinado normal',
        'produto acordo descrição recebido ok',
        'recebido conforme esperado produto normal',
        'embalagem ok produto conforme especificações',
        'entrega prazo produto adequado normal',
        'recebido corretamente sem problemas ok',
        'produto chegou bem embalado adequado',
        'entrega dentro prazo estabelecido normal',
        'produto conforme descrição ok normal',
        'recebimento tranquilo produto adequado',
        'chegou sem avarias embalagem ok',
        'produto normal conforme esperado ok',
        'entrega adequada produto conforme',
        'recebido produto conforme pedido normal',
        'embalagem intacta produto adequado',
        'produto ok conforme especificado',
        'entrega normal produto adequado ok',
        'recebido conforme descrição normal',
    ]
    
    # Gera dataset grande
    textos = []
    ratings = []
    
    # 5000 de cada classe = 15000 total
    n_por_classe = 5000
    
    print(f"   Gerando {n_por_classe * 3:,} reviews sintéticos...")
    
    # Positivos
    for _ in range(n_por_classe):
        base = np.random.choice(templates_positivos)
        # Adiciona variação
        if np.random.random() > 0.7:
            extras = ['top', 'show', 'demais', 'muito bom', 'adorei', 'perfeito']
            base += ' ' + np.random.choice(extras)
        textos.append(base)
        ratings.append(5)
    
    # Negativos
    for _ in range(n_por_classe):
        base = np.random.choice(templates_negativos)
        if np.random.random() > 0.7:
            extras = ['nunca mais', 'não compro', 'horrível', 'péssimo', 'ruim demais']
            base += ' ' + np.random.choice(extras)
        textos.append(base)
        ratings.append(1)
    
    # Neutros
    for _ in range(n_por_classe):
        base = np.random.choice(templates_neutros)
        textos.append(base)
        ratings.append(3)
    
    df = pd.DataFrame({
        'review_text': textos,
        'overall_rating': ratings
    })
    
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✅ Dataset sintético criado: {len(df):,} reviews")
    
    return df, "Dataset Sintético (15.000 amostras)", False

# ============================================================
# TREINAR MODELO
# ============================================================

def treinar_modelo_ml(df, dataset_nome):
    """Treina o modelo de Machine Learning"""
    print("\n" + "="*80)
    print("🧠 TREINANDO MODELO DE MACHINE LEARNING")
    print("="*80)
    
    # Classifica sentimento
    def classificar_sentimento(rating):
        if rating >= 4:
            return 'positivo'
        elif rating <= 2:
            return 'negativo'
        else:
            return 'neutro'
    
    print("\n🔄 Preprocessando dados...")
    df['review_clean'] = df['review_text'].apply(limpar_texto)
    df = df[df['review_clean'].str.len() > 5].copy()
    df['sentimento'] = df['overall_rating'].apply(classificar_sentimento)
    
    print(f"✅ {len(df):,} reviews válidos")
    print("\n📊 Distribuição:")
    print(df['sentimento'].value_counts())
    
    # Balanceia classes
    print("\n⚖️  Balanceando classes...")
    min_samples = df['sentimento'].value_counts().min()
    
    df_balanced = pd.DataFrame()
    for sent in ['positivo', 'negativo', 'neutro']:
        df_temp = df[df['sentimento'] == sent].sample(n=min_samples, random_state=42)
        df_balanced = pd.concat([df_balanced, df_temp])
    
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✅ Dataset balanceado: {len(df_balanced):,} amostras")
    
    # Divide treino/teste
    X = df_balanced['review_clean']
    y = df_balanced['sentimento']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📚 Treino: {len(X_train):,} amostras")
    print(f"🧪 Teste: {len(X_test):,} amostras")
    
    # Vetorização TF-IDF
    print("\n🔢 Vetorizando com TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.8
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"✅ Vocabulário: {len(vectorizer.get_feature_names_out()):,} palavras")
    
    # Treina modelo
    print("\n🎯 Treinando Multinomial Naive Bayes...")
    modelo = MultinomialNB(alpha=1.0)
    modelo.fit(X_train_vec, y_train)
    
    # Avalia
    y_pred = modelo.predict(X_test_vec)
    acuracia = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*80)
    print("🎉 TREINAMENTO CONCLUÍDO!")
    print("="*80)
    print(f"\n✨ Acurácia: {acuracia:.2%}")
    print(f"\n📋 Relatório de Classificação:\n")
    print(classification_report(y_test, y_pred, 
                                target_names=['negativo', 'neutro', 'positivo']))
    
    # Salva modelo
    modelo_completo = {
        'modelo': modelo,
        'vectorizer': vectorizer,
        'acuracia': acuracia,
        'dataset': dataset_nome,
        'n_samples': len(df_balanced)
    }
    
    joblib.dump(modelo_completo, MODELO_PATH)
    print(f"\n💾 Modelo salvo: {MODELO_PATH}")
    
    return modelo_completo

# ============================================================
# CARREGAR OU TREINAR MODELO
# ============================================================

print("\n📂 Verificando modelo existente...")

if os.path.exists(MODELO_PATH):
    print(f"✅ Modelo encontrado: {MODELO_PATH}")
    print("📥 Carregando modelo salvo...")
    
    modelo_completo = joblib.load(MODELO_PATH)
    print("✅ Modelo carregado com sucesso!")
    
else:
    print("⚠️  Modelo não encontrado. Iniciando treinamento...\n")
    
    # Baixa dataset
    df, dataset_nome, is_real = baixar_dataset_b2w()
    
    # Treina modelo
    modelo_completo = treinar_modelo_ml(df, dataset_nome)

# Extrai componentes
modelo = modelo_completo['modelo']
vectorizer = modelo_completo['vectorizer']
acuracia = modelo_completo['acuracia']
dataset = modelo_completo['dataset']
n_samples = modelo_completo['n_samples']

print("\n📊 Modelo Pronto:")
print(f"   • Dataset: {dataset}")
print(f"   • Amostras: {n_samples:,}")
print(f"   • Acurácia: {acuracia:.1%}")

# ============================================================
# FUNÇÕES DE ANÁLISE
# ============================================================

def analisar_sentimento(texto):
    """Analisa sentimento do texto"""
    texto_limpo = limpar_texto(texto)
    
    if len(texto_limpo) < 3:
        return None
    
    texto_vec = vectorizer.transform([texto_limpo])
    sentimento = modelo.predict(texto_vec)[0]
    probabilidades = modelo.predict_proba(texto_vec)[0]
    
    prob_dict = dict(zip(modelo.classes_, probabilidades * 100))
    
    emoji_map = {'positivo': '😊', 'negativo': '😞', 'neutro': '😐'}
    
    return {
        'sentimento': sentimento,
        'emoji': emoji_map.get(sentimento, '🤔'),
        'confianca': max(probabilidades) * 100,
        'probabilidades': prob_dict
    }

estatisticas = {'total': 0, 'positivo': 0, 'negativo': 0, 'neutro': 0}

# ============================================================
# COMANDOS DO BOT
# ============================================================

def start(update, context):
    mensagem = (
        "🤖 *Bot de Análise de Sentimento* 🤖\n\n"
        "Olá! Sou treinado com Machine Learning.\n\n"
        f"🧠 *Modelo:* Naive Bayes + TF-IDF\n"
        f"📊 *Dataset:* {dataset}\n"
        f"🎯 *Acurácia:* {acuracia:.1%}\n"
        f"📚 *Amostras:* {n_samples:,}\n\n"
        "📝 Envie qualquer texto para análise!\n\n"
        "🎯 Classifico em:\n"
        "😊 Positivo • 😞 Negativo • 😐 Neutro"
    )
    update.message.reply_text(mensagem, parse_mode=ParseMode.MARKDOWN)

def help_command(update, context):
    mensagem = (
        "📚 *Comandos*\n\n"
        "/start - Inicia\n"
        "/help - Ajuda\n"
        "/info - Info do modelo\n"
        "/stats - Estatísticas\n\n"
        "Envie qualquer texto para análise!"
    )
    update.message.reply_text(mensagem, parse_mode=ParseMode.MARKDOWN)

def info_comando(update, context):
    mensagem = (
        f"🧠 *Modelo ML*\n\n"
        f"📊 {dataset}\n"
        f"🎯 Acurácia: {acuracia:.1%}\n"
        f"📚 {n_samples:,} amostras\n"
        f"🔤 {len(vectorizer.get_feature_names_out()):,} palavras\n"
        f"📈 Naive Bayes\n"
        f"🔢 TF-IDF"
    )
    update.message.reply_text(mensagem, parse_mode=ParseMode.MARKDOWN)

def stats_command(update, context):
    if estatisticas['total'] == 0:
        mensagem = "📊 Ainda não há análises."
    else:
        total = estatisticas['total']
        mensagem = (
            f"📊 *Estatísticas*\n\n"
            f"Total: {total}\n\n"
            f"😊 Positivos: {estatisticas['positivo']} ({estatisticas['positivo']/total*100:.1f}%)\n"
            f"😞 Negativos: {estatisticas['negativo']} ({estatisticas['negativo']/total*100:.1f}%)\n"
            f"😐 Neutros: {estatisticas['neutro']} ({estatisticas['neutro']/total*100:.1f}%)"
        )
    update.message.reply_text(mensagem, parse_mode=ParseMode.MARKDOWN)

def analisar_texto(update, context):
    texto = update.message.text
    
    if len(texto) < 3:
        update.message.reply_text("⚠️ Texto muito curto!")
        return
    
    context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')
    
    resultado = analisar_sentimento(texto)
    
    if resultado is None:
        update.message.reply_text("❌ Não consegui analisar.")
        return
    
    estatisticas['total'] += 1
    estatisticas[resultado['sentimento']] += 1
    
    mensagem = (
        f"✨ *Análise* {resultado['emoji']}\n\n"
        f"📝 _{texto[:80]}..._\n\n"
        f"🎯 *{resultado['sentimento'].upper()}*\n"
        f"📊 Confiança: {resultado['confianca']:.1f}%\n\n"
        f"📈 *Probabilidades:*\n"
    )
    
    for sent in ['positivo', 'negativo', 'neutro']:
        prob = resultado['probabilidades'].get(sent, 0)
        emoji = {'positivo': '😊', 'negativo': '😞', 'neutro': '😐'}[sent]
        barra = '█' * int(prob / 10)
        mensagem += f"{emoji} {sent}: {prob:.1f}% {barra}\n"
    
    update.message.reply_text(mensagem, parse_mode=ParseMode.MARKDOWN)
    logger.info(f"Análise: {resultado['sentimento']} ({resultado['confianca']:.1f}%)")

def error_handler(update, context):
    logger.error(f"Erro: {context.error}")

# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "="*80)
    print("🚀 INICIANDO BOT NO TELEGRAM")
    print("="*80)
    
    updater = Updater(MEU_TOKEN, use_context=True)
    dp = updater.dispatcher
    
    dp.add_handler(CommandHandler("start", start))
    dp.add_handler(CommandHandler("help", help_command))
    dp.add_handler(CommandHandler("info", info_comando))
    dp.add_handler(CommandHandler("stats", stats_command))
    dp.add_handler(MessageHandler(Filters.text & ~Filters.command, analisar_texto))
    dp.add_error_handler(error_handler)
    
    print("\n✅ Bot online e respondendo!")
    print(f"📊 Acurácia: {acuracia:.1%}")
    print("\n⌨️  CTRL+C para parar\n")
    print("="*80)
    
    updater.start_polling()
    updater.idle()

if __name__ == '__main__':
    main()