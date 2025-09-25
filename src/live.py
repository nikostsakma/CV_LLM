import torch
import faiss
import os
import pickle
import numpy as np
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, BertTokenizer, BertModel, BitsAndBytesConfig
from read_files import prepare_pdf_for_faiss_titles

# Suppress FutureWarnings
warnings.simplefilter(action='ignore', category=FutureWarning)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_embeddings(texts, batch_size=2):
    """
    Compute embeddings using MiniLM model on CPU
    :param texts: text list
    :param batch_size: batch size for processing
    :return: numpy embeddings array
    """
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = embed_tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to("cpu")
        with torch.no_grad():
            outputs = embed_model(**inputs)
            last_hidden_state = outputs.hidden_states[-1]
            batch_embeddings = last_hidden_state.mean(dim=1).cpu().numpy()  # Convert to CPU before storing
        embeddings.append(batch_embeddings)
    return np.concatenate(embeddings, axis=0)


def load_or_create_faiss(data, rewrite=True):
    """
    Load or create FAISS index
    :param data: list of text data
    :param rewrite: boolean to force rewrite
    :return: faiss index and stored data
    """
    if os.path.exists(faiss_index_path) and rewrite == False:
        print(" Loading existing FAISS index...")
        index = faiss.read_index(faiss_index_path)
        with open(faiss_index_path + ".pkl", "rb") as f:
            stored_data = pickle.load(f)
        return index, stored_data
    else:
        print(" Creating new FAISS index...")
        embeddings = get_embeddings(data)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        faiss.normalize_L2(embeddings)
        index.add(embeddings)
        save_faiss(index, data)
        return index, data


#  Save FAISS index
def save_faiss(index, stored_data):
    """"
    Save FAISS index and associated data
    :param index: faiss index
    :param stored_data: original data list
    """
    faiss.write_index(index, faiss_index_path)
    with open(faiss_index_path + ".pkl", "wb") as f:
        pickle.dump(stored_data, f)

def retrieve_and_generate(query, top_k=2):
    """
    Retrieve relevant documents and generate response using LLM
    :param query: user query
    :param top_k: number of top documents to retrieve
    :return: generated response
    """
    #  Compute embedding on CPU
    query_embedding = get_embeddings([query])
    faiss.normalize_L2(query_embedding)
    distances, indices = index.search(query_embedding, top_k)

    retrieved_docs = [stored_data[i] for i in indices[0]]
    # print("Retrieved Documents:", retrieved_docs)

    #  Construct prompt
    context = "\n".join(retrieved_docs)
    input_text = f"""You are an AI assistant answering based on retrieved context.  
    Only use the context below for your response.  

    **Context:**  
    {context}  

    **Question:**  
    {query}  

    **Give a detailed and accurate answer using only the provided context. Do not include the context, question, or any extra information in your answer. Just give the answer directly, and make sure it's clear and concise.**  

    **Answer:**  
    """

    # Tokenize input (on CPU)
    inputs = tokenizer(
        input_text, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)

    with torch.no_grad():
        output = model.generate(
            inputs['input_ids'].to(device),
            attention_mask=inputs['attention_mask'].to(device),
            max_length=2000,
            temperature=0.2,
            top_p=0.8,
            do_sample=True, # Enable sampling for more diverse outputs
            use_cache=True, # Enable caching for faster generation
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,

        )

    # Decode and return response
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    # Extract only the answer after the delimiter
    answer = response.split("**Answer:**")[-1].strip()
    # Free memory immediately
    del inputs, output
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    return answer


#  Path to FAISS index file
faiss_index_path = "resume_vector_db"
model_name = "mistralai/Mistral-7B-Instruct-v0.3"
embed_model_name = "sentence-transformers/all-MiniLM-L6-v2"
pdf_path = r"resume.pdf"  # Replace with your PDF path
token = os.getenv('HUGGINGFACE_TOKEN')  # Replace with your Hugging Face token

tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=token)
# Set a padding token for Mistral models
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token  # Use EOS token as padding
eos_token_id = tokenizer.eos_token_id
pad_token_id = tokenizer.pad_token_id

# Quantization config for minimal VRAM usage
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Load the model with memory-efficient mapping
model = AutoModelForCausalLM.from_pretrained(
    model_name, use_auth_token=token, quantization_config=quantization_config, device_map="sequential").eval()

# Load MiniLM for embeddings (on CPU for minimal GPU usage)
embed_tokenizer = BertTokenizer.from_pretrained(embed_model_name)
embed_model = BertModel.from_pretrained(embed_model_name, output_hidden_states=True).eval().to("cpu")

cleaned_chunks = prepare_pdf_for_faiss_titles(pdf_path=pdf_path, section_titles=None)
index, stored_data = load_or_create_faiss(cleaned_chunks, rewrite=True)
# query = "What programming languages does Nikos know?"
# response = retrieve_and_generate(query, top_k=5)
# print("\nAnswer:\n", response)

