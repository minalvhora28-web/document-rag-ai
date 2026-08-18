# document-rag-ai

AI-powered document question answering application using RAG.

\# 📄 Document RAG AI



A Document-based RAG (Retrieval-Augmented Generation) application that allows users to upload a PDF and ask questions about its content.



The application supports both:



\- 📄 Normal text-based PDFs

\- 🖼️ Image-based or scanned PDFs using OCR



\## 🚀 Features



\- Upload PDF documents

\- Extract text from normal PDFs using PyPDF

\- Extract text from scanned/image-based PDFs using EasyOCR

\- Split documents into smaller chunks

\- Create embeddings using Sentence Transformers

\- Find relevant document content using cosine similarity

\- Generate answers using a local LLM with Ollama

\- No OpenAI API credits required



\## 🧠 How It Works



```text

Upload PDF

&#x20;   ↓

Text Extraction

&#x20;   ↓

OCR if required

&#x20;   ↓

Text Chunking

&#x20;   ↓

Create Embeddings

&#x20;   ↓

User asks a question

&#x20;   ↓

Similarity Search

&#x20;   ↓

Retrieve relevant context

&#x20;   ↓

Ollama LLM

&#x20;   ↓

AI-generated Answer

