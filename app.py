import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import fitz
import easyocr
import numpy as np
import ollama


st.set_page_config(
    page_title="Document RAG AI",
    page_icon="📄"
)

st.title("📄 Document RAG AI")
st.write("Upload a PDF and ask questions about it.")


uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)


if uploaded_file:

    st.success(f"Uploaded: {uploaded_file.name}")

    # Try normal PDF text extraction
    pdf_reader = PdfReader(uploaded_file)

    full_text = ""

    for page in pdf_reader.pages:
        text = page.extract_text()

        if text:
            full_text += text + "\n"


    # If no selectable text is found, use OCR
    if len(full_text.strip()) == 0:

        st.info("No selectable text found. Using OCR...")

        uploaded_file.seek(0)

        pdf_document = fitz.open(
            stream=uploaded_file.read(),
            filetype="pdf"
        )

        reader = easyocr.Reader(["en"])

        for page in pdf_document:

            pix = page.get_pixmap()

            image = np.frombuffer(
                pix.samples,
                dtype=np.uint8
            )

            image = image.reshape(
                pix.height,
                pix.width,
                pix.n
            )

            results = reader.readtext(image)

            for result in results:
                full_text += result[1] + "\n"


    st.write("Characters extracted:", len(full_text))


    # Split document into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(full_text)

    st.write(f"Total chunks: {len(chunks)}")


    # Create embeddings
    st.info("Creating embeddings...")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(chunks)

    st.success("Embeddings created successfully!")


    # Ask a question
    st.subheader("Ask a Question")

    question = st.text_input(
        "Ask something about your document:"
    )


    if question:

        # Convert question into embedding
        question_embedding = model.encode([question])

        # Compare question with document chunks
        similarities = cosine_similarity(
            question_embedding,
            embeddings
        )

        # Find the most relevant chunk
        best_match_index = np.argmax(similarities)

        best_chunk = chunks[best_match_index]


        # Generate answer using local Ollama model
        with st.spinner("Generating answer..."):

            response = ollama.chat(
                model="llama3.2:3b",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer the user's question using only "
                            "the provided document context. "
                            "If the answer is not present in the "
                            "context, say you could not find it "
                            "in the document."
                        )
                    },
                    {
                        "role": "user",
                        "content": f"""
Document context:

{best_chunk}

Question:

{question}
"""
                    }
                ]
            )

            answer = response["message"]["content"]


        # Show AI answer
        st.subheader("🤖 AI Answer")

        st.write(answer)


        # Show retrieved document context
        with st.expander("View retrieved document information"):

            st.write(best_chunk)