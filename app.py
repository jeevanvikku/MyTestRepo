from langchain_community.llms import huggingface_hub
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
import chromadb
import textwrap
from typing import List, Dict
from huggingface_hub import InferenceClient
from transformers import T5Tokenizer , T5ForConditionalGeneration
import gradio as gr

load_dotenv()

HuggingFaceKey=os.getenv("HUGGING_FACE_KEY")

#loading embedding function
embedding_model = HuggingFaceEndpointEmbeddings(
    repo_id="sentence-transformers/all-MiniLM-L6-v2", 
    task="feature-extraction",                         
    huggingfacehub_api_token=HuggingFaceKey
)

#function to load pdfs and read pdfs to text
def load_pdfs(pdf_folder):
    all_texts = []
    for file_name in os.listdir(pdf_folder):
        if file_name.endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, file_name)
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            all_texts.append(text)
    return all_texts

pdf_folder="Data"
pdf_text=load_pdfs(pdf_folder)

# chunking all the text using RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,       # number of characters per chunk
    chunk_overlap=50      # overlap to retain context
)
all_chunks = []
for text in pdf_text:
    chunks = text_splitter.split_text(text)
    all_chunks.extend(chunks)


# Persistent storage on disk
client = chromadb.PersistentClient(path="./chroma_storage")

# Either get existing collection or create a new one
collection_name = "drug_interactions"
try:
    collection = client.get_collection(collection_name)
    print("Loaded existing collection")
except:
    collection = client.create_collection(collection_name)
    print("Created new collection")

# Avoid duplicate insertion by checking if collection is empty
if collection.count() == 0:
    batch_size = 50
    for i in range(0, len(all_chunks), batch_size):
        batch_chunks = all_chunks[i:i+batch_size]
        batch_embeddings = embedding_model.embed_documents(batch_chunks)
        batch_ids = [str(i+j) for j in range(len(batch_chunks))]

        collection.add(
            ids=batch_ids,
            documents=batch_chunks,
            embeddings=batch_embeddings
        )
    print(f"Added {len(all_chunks)} chunks to persistent collection '{collection_name}'")
else:
    print("Collection already has data, skipping insert")

def search_interactions(query, top_k=3):
    query_embedding = embedding_model.embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return results['documents'][0]


# Initialize Hugging Face inference client
tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-large", legacy=False)
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-large")

def generate_response(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)
    prompt = f"""You are a medical assistant.
Use the following context to answer the user's question, answer the question like you answer for 5 year old kid. if There is no much details just answer you don't know.

Context:
{context}

Question:
{question}
Answer:"""

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    outputs = model.generate(input_ids, max_new_tokens=256)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)




def answer_question(question):
    # Search relevant chunks from Chroma
    relevant_chunks = search_interactions(question, top_k=3)
    
    # Generate response using Hugging Face LLM
    answer = generate_response(question, relevant_chunks)
    return answer

iface = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(lines=2, placeholder="Ask your question here..."),
    outputs="text",
    title="Drug-Drug & Drug-Food Interaction Assistant",
    description="Ask questions about drug interactions. Powered by Chroma embeddings + Hugging Face LLM"
)

iface.launch(share=True)
