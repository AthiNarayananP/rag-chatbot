import os
import hashlib
import shutil

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
FILE_PATH = r"C:\athi_program\text_red\park.txt"
INDEX_DIR = "faiss_index"
HASH_FILE = os.path.join(INDEX_DIR, "file_hash.txt")
PATH_FILE = os.path.join(INDEX_DIR, "file_path.txt")


# ──────────────────────────────────────────────
# HASH FUNCTION
# ──────────────────────────────────────────────
def get_file_hash(file_path):
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


# ──────────────────────────────────────────────
# CHECK IF REINDEX NEEDED
# ──────────────────────────────────────────────
def is_reindex_needed(file_path):

    print("Current file:", os.path.abspath(file_path))

    if not os.path.exists(PATH_FILE) or not os.path.exists(HASH_FILE):
        print("[!] Metadata missing → reindex needed")
        return True

    with open(PATH_FILE, "r") as f:
        old_path = f.read().strip()

    print("Old file:", old_path)
    print("New file:", os.path.abspath(file_path))

    # Check path change
    if os.path.abspath(old_path) != os.path.abspath(file_path):
        print("[!] File path changed")
        return True

    # Check content change
    current_hash = get_file_hash(file_path)

    with open(HASH_FILE, "r") as f:
        old_hash = f.read().strip()

    if current_hash != old_hash:
        print("[!] File content changed")
        return True

    return False


# ──────────────────────────────────────────────
# BUILD INDEX
# ──────────────────────────────────────────────
def build_index(file_path: str):
    print("[+] Building new index...")

    # LOAD
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(
            file_path,
            encoding="utf-8",
            autodetect_encoding=True
        )

    documents = loader.load()
    print(f"[+] Loaded {len(documents)} pages/sections")

    # CHUNK
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(documents)
    print(f"[+] Created {len(chunks)} chunks")

    # EMBEDDING
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    # DELETE OLD INDEX
    if os.path.exists(INDEX_DIR):
        shutil.rmtree(INDEX_DIR)

    vectorstore.save_local(INDEX_DIR)

    # SAVE METADATA
    with open(HASH_FILE, "w") as f:
        f.write(get_file_hash(file_path))

    with open(PATH_FILE, "w") as f:
        f.write(os.path.abspath(file_path))

    print("[+] Index rebuilt successfully")

    return vectorstore


# ──────────────────────────────────────────────
# LOAD INDEX
# ──────────────────────────────────────────────
def load_index():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


# ──────────────────────────────────────────────
# QA CHAIN
# ──────────────────────────────────────────────
def build_qa_chain(vectorstore):

    prompt = PromptTemplate.from_template("""
You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}

Answer:
""")

    # 🔥 Use lightweight model (fix memory issue)
    llm = ChatOllama(
    model="llama3.2",
    temperature=0,
    num_ctx=2048   # 🔥 important (reduce memory usage)
)

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


# ──────────────────────────────────────────────
# ASK FUNCTION
# ──────────────────────────────────────────────
def ask(chain, retriever, question: str):
    answer = chain.invoke(question)

    print(f"\n Question: {question}")
    print(f" Answer  : {answer}")

    print("\n Sources used:")
    docs = retriever.invoke(question)
    for doc in docs:
        print(f"  - {doc.page_content[:100]}...")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":

    print("🔥 USING FILE:", FILE_PATH)

    if not os.path.exists(INDEX_DIR) or is_reindex_needed(FILE_PATH):
        print("[+] File changed or index missing → rebuilding...")
        vs = build_index(FILE_PATH)
    else:
        print("[+] Same file. Using existing index.")
        vs = load_index()

    chain, retriever = build_qa_chain(vs)

    print("\n Ready! Ask questions about your document.")
    print(" (Type 'exit' to quit, 'reindex' to force rebuild)\n")

    while True:
        q = input("Your question: ").strip()

        if q.lower() == "exit":
            break

        elif q.lower() == "reindex":
            vs = build_index(FILE_PATH)
            chain, retriever = build_qa_chain(vs)
            print("[+] Reindexed successfully!")

        elif q:
            ask(chain, retriever, q)