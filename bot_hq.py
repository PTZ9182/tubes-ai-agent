import telebot
import requests
import pandas as pd
import glob
import os

# Library Baru untuk RAG (ChromaDB & LangChain)
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. Konfigurasi Token Telegram & Alamat Ollama
TOKEN = '8300958265:AAHZM-9EY8tsgk_EQU6m4OLlJTGZQCnTRYs' 
bot = telebot.TeleBot(TOKEN)
OLLAMA_URL = "http://localhost:11434/api/generate"

# Path Absolut Proyek
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_EXCEL = os.path.join(BASE_DIR, "data_penjualan")
FOLDER_PDF = os.path.join(BASE_DIR, "dokumen_katalog")
FOLDER_DB = os.path.join(BASE_DIR, "chroma_db")

print("=== INISIALISASI OPENCLAW AI AGENT (MILESTONE 2) ===")

# =====================================================================
# INI OTAK 1: PROSES DATA EXCEL PENJUALAN (PANDAS)
# =====================================================================
def hitung_rekap_penjualan():
    all_files = glob.glob(os.path.join(FOLDER_EXCEL, "*.xlsx"))
    if not all_files:
        return "Peringatan: Tidak ditemukan file data Excel penjualan di folder 'data_penjualan'."
    
    df_list = []
    for file in all_files:
        try:
            df = pd.read_excel(file, engine='openpyxl')
            df.columns = df.columns.str.strip()
            if 'Nama Produk' in df.columns and 'Jumlah' in df.columns:
                df = df[['Nama Produk', 'Jumlah']]
                df_list.append(df)
        except Exception as e:
            print(f"[-] Gagal memproses file Excel {os.path.basename(file)}: {e}")
            
    if not df_list:
        return "Peringatan: Gagal mengekstrak data dari file penjualan."
        
    df_total = pd.concat(df_list, ignore_index=True)
    df_total['Jumlah'] = pd.to_numeric(df_total['Jumlah'], errors='coerce')
    df_total = df_total.dropna(subset=['Nama Produk', 'Jumlah'])
    
    df_rekap = df_total.groupby('Nama Produk')['Jumlah'].sum().reset_index()
    df_rekap = df_rekap.sort_values(by='Jumlah', ascending=False)
    
    top_products = df_rekap.head(15)
    teks_rekap = ""
    for index, row in top_products.iterrows():
        teks_rekap += f"- {row['Nama Produk']}: Total Terjual {int(row['Jumlah'])} pcs\n"
    return teks_rekap


# =====================================================================
# INI OTAK 2: PROSES DATABASE VEKTOR PDF (VERSI OPTIMASI RAM - INSTAN LAUNCH)
# =====================================================================
def inisialisasi_rag_chromadb():
    # Definisikan model embeddings yang sama
    embeddings = OllamaEmbeddings(model="openhermes")
    
    # CEK CACHE: Jika database sudah pernah dibuat sebelumnya, langsung load saja!
    if os.path.exists(FOLDER_DB) and os.listdir(FOLDER_DB):
        print("[+] Memori Konteks Ditemukan! Mengambil database ChromaDB langsung dari cache lokal (Instan)...")
        try:
            vector_store = Chroma(persist_directory=FOLDER_DB, embedding_function=embeddings)
            print("[+] Berhasil meload database vektor tanpa hitung ulang.")
            return vector_store
        except Exception as e:
            print(f"[-] Gagal membaca cache database lama, mencoba membangun ulang: {e}")

    # Logika di bawah ini HANYA JALAN SEKALI saat database benar-benar kosong
    if not os.path.exists(FOLDER_PDF) or not os.listdir(FOLDER_PDF):
        print("[-] Peringatan: Folder 'dokumen_katalog' kosong. Fitur Q&A PDF dinonaktifkan sementara.")
        return None

    print("[+] Database kosong atau belum dibuat. Memulai Ingestion Data PDF ke ChromaDB (Proses ini agak lama di awal)...")
    try:
        # 1. Load semua PDF
        loader = PyPDFDirectoryLoader(FOLDER_PDF)
        docs = loader.load()
        
        # 2. Chunking
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(docs)
        
        # 3. Bangun & Simpan ke Database Vektor lokal ChromaDB
        vector_store = Chroma.from_documents(chunks, embeddings, persist_directory=FOLDER_DB)
        print(f"[+] Berhasil membuat dan mengindeks {len(chunks)} potongan teks PDF ke ChromaDB Lokal.")
        return vector_store
    except Exception as e:
        print(f"[-] Gagal inisialisasi ChromaDB: {e}")
        return None

# Jalankan Inisialisasi Database Vektor PDF saat bot pertama menyala
db_vektor = inisialisasi_rag_chromadb()


# =====================================================================
# INTERFACE BOT TELEGRAM
# =====================================================================
@bot.message_handler(func=lambda message: True)
def handle_message(message):
    user_query = message.text
    chat_id = message.chat.id
    query_lower = user_query.lower()
    
    print(f"\nPesan masuk dari User: {user_query}")
    bot.send_chat_action(chat_id, 'typing')
    
    system_instructions = (
        "Kamu adalah Asisten AI HQ Stationary. "
        "Tugasmu membantu admin (Prastia) mengelola stok Omni-channel dan menjawab spek botol/plastik. "
        "Jawab dengan sopan, informatif, dan ringkas menggunakan bahasa Indonesia yang baik."
    )
    
    # KONDISI A: JIKA USER BERTANYA TENTANG STOK / REKAP (LEWAT EXCEL PANDAS)
    if any(keyword in query_lower for keyword in ["restock", "stok", "laris", "rekap"]):
        print("--> Mode: Analisis Tren Penjualan Excel")
        data_faktual = hitung_rekap_penjualan()
        prompt_final = (
            f"{system_instructions}\n\n"
            f"Berikut adalah DATA RIIL total penjualan dari Excel Januari-Mei 2026:\n{data_faktual}\n"
            f"Berdasarkan data penjualan riil di atas, jawablah pertanyaan user mengenai rekomendasi restock. "
            f"Sebutkan nama produk spesifiknya dan estimasikan jumlah unit kenaikan restocknya.\n\n"
            f"User: {user_query}\nAssistant:"
        )
        
    # KONDISI B: JIKA USER BERTANYA TENTANG DETAIL SPEK / KATALOG (MODE LUWES TAPI LOGIS)
    elif db_vektor is not None and any(keyword in query_lower for keyword in ["spek", "spesifikasi", "ukuran", "bahan", "katalog", "botol", "plastik", "segel", "shrink"]):
        print("--> Mode: Retrieval Augmented Generation (RAG PDF)")
        
        docs_terkait = db_vektor.similarity_search(user_query, k=3)
        konteks_pdf = "\n".join([doc.page_content for doc in docs_terkait])
        
        prompt_final = (
            f"{system_instructions}\n\n"
            f"Gunakan data katalog toko kita berikut sebagai referensi utama:\n{konteks_pdf}\n\n"
            f"Tugasmu: Jawab pertanyaan user dengan gaya bahasa yang natural, informatif, dan logis. "
            f"Kamu boleh mengimprovisasi penjelasan langkah-langkah penggunaan produknya asalkan masuk akal secara teknis (misal: menggunakan heat gun/hair dryer untuk plastik segel, bukan dibakar api). "
            f"INGAT: Tetap batasi hanya untuk produk yang ada di katalog kita saja, jangan sebutkan barang elektronik atau perahu.\n\n"
            f"User: {user_query}\n"
            f"Assistant:"
        )
        
    # KONDISI C: CHAT CASUAL BIASA
    else:
        print("--> Mode: Chat Kasual Biasa")
        prompt_final = f"{system_instructions}\n\nUser: {user_query}\nAssistant:"
        
    # Kirim ke Ollama Lokal
    payload = {
        "model": "openhermes",
        "prompt": prompt_final,
        "stream": False
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        ai_response = response.json()['response']
        bot.reply_to(message, ai_response)
    except Exception as e:
        bot.reply_to(message, f"Aduh Pras, ada error koneksi ke Ollama: {str(e)}")

print("\n[+] Bot HQ Stationary AKTIF untuk Milestone 2! Silakan uji coba di Telegram.")
bot.polling(none_stop=True)