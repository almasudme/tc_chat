from llama_cpp import Llama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

import os,sys
from pypdf import PdfReader
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

print(f'Interpreter: [{sys.executable}]')
print(f'Conda Environment: [{os.environ.get("CONDA_DEFAULT_ENV")}]')

pdf_file = r"C:\grepo\tc_chat\pdfs\easyplan1.pdf"





def extract_text_from_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def ask_question(query):
    query_embedding = model.encode([query])
    D, I = index.search(np.array(query_embedding), k=3)
    context = "\n".join([chunks[i] for i in I[0]])

    prompt = f"Answer the question based on the context below:\n\n{context}\n\nQuestion: {query}\nAnswer:"
    response = llm(prompt=prompt, max_tokens=256)
    return response["choices"][0]["text"].strip()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_text(extract_text_from_pdf(pdf_file))
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks)
# Store in FAISS
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings))

llm = Llama(model_path=r"C:\grepo\tc_chat\model\llama-2-13b-chat.Q4_K_M.gguf", n_ctx=2048)




while True:
    user_input = input("Ask me anything: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    print(ask_question(user_input))
