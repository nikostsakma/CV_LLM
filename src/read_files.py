import fitz
import re
import nltk
from nltk.tokenize import sent_tokenize
# nltk.download('punkt_tab')
# nltk.download('punkt', quiet=True)

def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF file."""
    doc = fitz.open(pdf_path)
    text = "\n".join([page.get_text("text") for page in doc])
    return text


def split_text_into_chunks(text, chunk_size=500):
    """
    Splits the extracted text into smaller chunks.
    Args:
        text (str): The extracted text from the PDF.
        chunk_size (int): The maximum size of each chunk.
    """
    # Split the text
    paragraphs = text.split("\n")
    # Remove any empty lines and strip unnecessary spaces
    paragraphs = [para.strip() for para in paragraphs if para.strip()]

    # Split the paragraphs into chunks that fit within the desired length
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        # If adding this paragraph would exceed the chunk size, start a new chunk
        if len(current_chunk) + len(para) > chunk_size:
            chunks.append(current_chunk)
            current_chunk = para  # start a new chunk with the current paragraph
        else:
            current_chunk += " " + para  # append paragraph to the current chunk

    if current_chunk:
        chunks.append(current_chunk)  # add the last chunk

    return chunks


def split_text_into_chunks_with_overlap(text, chunk_size=500, overlap=100):
    """
    Splits the extracted text into chunks with overlap to preserve context.
    Args:
        text (str): The extracted text from the PDF.
        chunk_size (int): The maximum size of each chunk.
        overlap (int): Number of characters to overlap between chunks.
    Returns:
        List[str]: List of text chunks with overlap.
    """
    paragraphs = [para.strip() for para in text.split("\n") if para.strip()]
    chunks = []
    current_chunk = ""
    i = 0
    while i < len(paragraphs):
        while i < len(paragraphs) and len(current_chunk) + len(paragraphs[i]) <= chunk_size:
            current_chunk += (" " if current_chunk else "") + paragraphs[i]
            i += 1
        if current_chunk:
            chunks.append(current_chunk.strip())
            # Prepare the next chunk with overlap
            if overlap > 0 and chunks:
                overlap_text = current_chunk[-overlap:]
                current_chunk = overlap_text
            else:
                current_chunk = ""
        else:
            i += 1
    return chunks


def clean_text_for_faiss(text_chunks):
    """Cleans the text chunks (removes unnecessary formatting)."""
    # Remove extra spaces, newlines, and ensure clean sentences for FAISS embedding
    cleaned_chunks = []
    for chunk in text_chunks:
        chunk = re.sub(r'\s+', ' ', chunk)  # Replace multiple spaces with a single space
        chunk = chunk.strip()  # Remove leading/trailing spaces
        if chunk:
            cleaned_chunks.append(chunk)
    return cleaned_chunks


def semantic_chunk_text(text, max_chunk_size=500):
    """
    Splits text into semantically coherent chunks using sentence boundaries.
    Args:
        text (str): The input text to split.
        max_chunk_size (int): Maximum size of each chunk (in characters).
    Returns:
        List[str]: List of semantic chunks.
    """
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) > max_chunk_size:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += " " + sentence
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks


def semantic_chunk_by_titles(text, section_titles=None):
    """
    Splits text into semantic chunks based on section titles (e.g., Work History, Education, Skills).
    Args:
        text (str): The extracted text from the PDF.
        section_titles (List[str], optional): List of section titles to split on.
    Returns:
        List[str]: List of section-based chunks.
    """
    if section_titles is None:
        section_titles = [
            r"Work History", r"Work Experience", r"Professional Experience", r"Employment History",
            r"Education", r"Academic Background", r"Academic Qualifications",
            r"Skills", r"Technical Skills", r"Core Competencies",
            r"Projects", r"Certifications", r"Awards", r"Languages", r"Interests", r"Summary", r"Profile"
        ]
    # Build a regex pattern to match any title (case-insensitive, allow extra whitespace)
    pattern = r"^(?:" + "|".join([f"{title}" for title in section_titles]) + r")\s*$"
    lines = text.split('\n')
    section_indices = []
    for i, line in enumerate(lines):
        if re.match(pattern, line.strip(), re.IGNORECASE):
            section_indices.append(i)
    # If no section titles found, return the whole text as one chunk
    if not section_indices:
        return [text.strip()]
    # Add start and end indices
    section_indices = [0] + section_indices + [len(lines)]
    chunks = []
    for idx in range(1, len(section_indices)):
        start = section_indices[idx-1]
        end = section_indices[idx]
        chunk = '\n'.join(lines[start:end]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def prepare_pdf_for_faiss(pdf_path, chunk_size=500):
    """
    Reads a PDF, splits and cleans the text, and returns chunks ready for FAISS.
    Args:
        pdf_path (str): Path to the PDF file.
        chunk_size (int): Maximum size of each chunk.
    Returns:
        List[str]: Cleaned text chunks.
    """
    text = extract_text_from_pdf(pdf_path)
    chunks = split_text_into_chunks(text, chunk_size)
    cleaned_chunks = clean_text_for_faiss(chunks)
    return cleaned_chunks


def prepare_pdf_for_faiss_semantic(pdf_path, max_chunk_size=500):
    """
    Reads a PDF, splits and cleans the text using semantic chunking, and returns chunks ready for FAISS.
    Args:
        pdf_path (str): Path to the PDF file.
        max_chunk_size (int): Maximum size of each chunk.
    Returns:
        List[str]: Cleaned semantic text chunks.
    """
    text = extract_text_from_pdf(pdf_path)
    semantic_chunks = semantic_chunk_text(text, max_chunk_size)
    cleaned_chunks = clean_text_for_faiss(semantic_chunks)
    return cleaned_chunks


def prepare_pdf_for_faiss_overlap(pdf_path, chunk_size=500, overlap=100):
    """
    Reads a PDF, splits and cleans the text into overlapping chunks, and returns chunks ready for FAISS.
    Args:
        pdf_path (str): Path to the PDF file.
        chunk_size (int): Maximum size of each chunk.
        overlap (int): Number of characters to overlap between chunks.
    Returns:
        List[str]: Cleaned overlapping text chunks.
    """
    text = extract_text_from_pdf(pdf_path)
    chunks = split_text_into_chunks_with_overlap(text, chunk_size, overlap)
    cleaned_chunks = clean_text_for_faiss(chunks)
    return cleaned_chunks


def prepare_pdf_for_faiss_titles(pdf_path, section_titles=None):
    """
    Reads a PDF, splits and cleans the text into chunks based on section titles, and returns chunks ready for FAISS.
    Args:
        pdf_path (str): Path to the PDF file.
        section_titles (List[str], optional): List of section titles to split on.
    Returns:
        List[str]: Cleaned section-based text chunks.
    """
    text = extract_text_from_pdf(pdf_path)
    chunks = semantic_chunk_by_titles(text, section_titles)
    cleaned_chunks = clean_text_for_faiss(chunks)
    return cleaned_chunks

# if __name__ == "__main__":
#     pdf_path = r"" # Replace with your PDF path
#     faiss_chunks = prepare_pdf_for_faiss_titles(pdf_path)
#     print(f"Prepared {len(faiss_chunks)} section-based semantic chunks for FAISS.")
#     for i, chunk in enumerate(faiss_chunks):
#         print(f"Chunk {i + 1}: {chunk}\n{'-' * 50}")