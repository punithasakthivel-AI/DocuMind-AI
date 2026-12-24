
import streamlit as st
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="DOCUMIND AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= LINKS =================

GITHUB_URL = "https://github.com/punithasakthivel-AI"
LINKEDIN_URL = "https://www.linkedin.com/in/punithasri-sakthivel-025186384/"

# ================= CUSTOM DESIGN =================

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: #FFFFFF;
}
/* AI Chat Answer Visibility */
[data-testid="stChatMessage"] {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] h3 {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] {
    background-color: #123D2A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

h1, h2, h3, h4, p, label {
    color: #FFFFFF;
}

.main-heading {
    color: #4ADE80;
    font-size: 38px;
    font-weight: 800;
}

.sub-heading {
    color: #CBD5E1;
    font-size: 16px;
}

.card {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 22px;
    margin: 8px 0;
}

.card h3 {
    color: #4ADE80;
}

.card p {
    color: #E2E8F0;
}

.metric-card {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}

.metric-title {
    color: #4ADE80;
    font-size: 14px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 25px;
    font-weight: bold;
}

.stButton > button {
    background-color: #4ADE80;
    color: #101827;
    font-weight: bold;
    border: none;
    border-radius: 9px;
    min-height: 42px;
}

.stButton > button:hover {
    background-color: #22C55E;
    color: #101827;
}

[data-testid="stFileUploader"] {
    background: #1E293B;
    border: 2px dashed #4ADE80;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background: #1E293B;
}

[data-testid="stFileUploader"] button {
    background: #4ADE80;
    color: #101827;
}

[data-testid="stFileUploader"] small {
    color: #CBD5E1 !important;
}

[data-testid="stChatInput"] textarea {
    background-color: #1E293B !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: 1px solid #4ADE80 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #CBD5E1 !important;
    opacity: 1 !important;
}

 {
    color: #4ADE80 !important;
}

hr {
    border-color: #334155;
}

</style>
""", unsafe_allow_html=True)


# ================= AI MODEL =================

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ================= PDF FUNCTIONS =================

def extract_text(pdf):
    reader = PdfReader(pdf)
    pages = []

    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": number,
                "text": text
            })

    return pages


def create_chunks(pages, chunk_size=500, overlap=100):
    chunks = []

    for page in pages:
        content = page["text"]
        start = 0

        while start < len(content):
            end = start + chunk_size

            chunk_text = content[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            start += chunk_size - overlap

    return chunks


def retrieve_answer(question, chunks, embeddings, model):
    question_embedding = model.encode([question])

    scores = cosine_similarity(
        question_embedding,
        embeddings
    )[0]

    best_index = int(np.argmax(scores))
    best_score = float(scores[best_index])

    if best_score < 0.35:
        return None, best_score

    return chunks[best_index], best_score


# ================= SESSION STATE =================

defaults = {
    "chunks": None,
    "embeddings": None,
    "document_name": None,
    "page_count": 0,
    "messages": [],
    "processed_file": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ================= SIDEBAR NAVIGATION =================

with st.sidebar:

    st.markdown("# 📚 DOCUMIND AI")
    st.caption("Smart Document Intelligence")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "🏠 Home",
            "📄 Document Upload",
            "💬 AI Chat",
            "📊 Document Analysis",
            "ℹ️ About the Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    if st.session_state.document_name:
        st.success("Document Ready")
        st.caption(st.session_state.document_name)
    else:
        st.info("No document uploaded")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Developed using Python & Streamlit")


# ================= HOME PAGE =================

if page == "🏠 Home":

    st.markdown(
        '<div class="main-heading">DOCUMIND AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-heading">'
        'Smart Document Intelligence | Ask questions. '
        'Discover information.</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("## Welcome to DocuMind AI 👋")

    st.write(
        "An intelligent document assistant that helps users "
        "extract information and find relevant answers "
        "from PDF documents."
    )

    st.markdown("""
    <div class="card">
        <h3>📚 Your Documents. Your Questions. Smart Answers.</h3>
        <p>
        Upload a PDF document, process its content and ask
        questions. DocuMind AI retrieves relevant information
        from the document and displays the source page.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## ✨ Key Features")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="card">
            <h3>📄 PDF Processing</h3>
            <p>Upload PDF documents and extract readable text.</p>
        </div>
        <div class="card">
            <h3>🔍 Smart Retrieval</h3>
            <p>Find relevant document sections using semantic similarity.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <h3>💬 AI Document Chat</h3>
            <p>Ask questions and retrieve relevant information.</p>
        </div>
        <div class="card">
            <h3>📌 Source References</h3>
            <p>View the page number of the retrieved information.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown("## 🔗 Connect With Me")

    link1, link2 = st.columns(2)

    with link1:
        st.link_button(
            "🐙 GitHub Profile",
            GITHUB_URL,
            use_container_width=True
        )

    with link2:
        st.link_button(
            "💼 LinkedIn Profile",
            LINKEDIN_URL,
            use_container_width=True
        )

    st.divider()

    st.info("Get started by selecting Document Upload from the sidebar.")


# ================= DOCUMENT UPLOAD PAGE =================

elif page == "📄 Document Upload":

    st.markdown('<div class="main-heading">DOCUMENT UPLOAD</div>',
                unsafe_allow_html=True)

    st.write("Upload your PDF document to begin.")

    st.markdown("""
    <div class="card">
        <h3>📂 Upload Your PDF</h3>
        <p>Select a PDF document from your computer.
        The system will extract text, divide it into chunks
        and create semantic embeddings.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        key="pdf_upload"
    )

    if uploaded_file:

        st.success("Selected: " + uploaded_file.name)

        if st.button("⚡ Process Document", use_container_width=True):

            with st.spinner("Processing your PDF..."):

                try:
                    uploaded_file.seek(0)
                    pages = extract_text(uploaded_file)

                    if not pages:
                        st.error("No readable text found in this PDF.")

                    else:
                        chunks = create_chunks(pages)

                        if not chunks:
                            st.error("No text chunks could be created.")

                        else:
                            model = load_model()

                            texts = [
                                item["text"] for item in chunks
                            ]

                            embeddings = model.encode(
                                texts,
                                show_progress_bar=False
                            )

                            st.session_state.chunks = chunks
                            st.session_state.embeddings = embeddings
                            st.session_state.document_name = uploaded_file.name
                            st.session_state.page_count = len(pages)
                            st.session_state.messages = []
                            st.session_state.processed_file = uploaded_file.name

                            st.success("Document processed successfully!")

                            st.balloons()

                except Exception as error:
                    st.error(f"Processing failed: {error}")

    if st.session_state.chunks is not None:

        st.divider()
        st.success("Your document is ready for questions.")

        a, b, c = st.columns(3)

        a.metric("Pages with Text", st.session_state.page_count)
        b.metric("Text Chunks", len(st.session_state.chunks))
        c.metric("Status", "Ready")


# ================= AI CHAT PAGE =================

elif page == "💬 AI Chat":

    st.markdown('<div class="main-heading">AI DOCUMENT CHAT</div>',
                unsafe_allow_html=True)

    st.write("Ask questions based on your uploaded document.")

    if st.session_state.chunks is None:

        st.warning("Please upload and process a PDF first.")

    else:

        st.success(
            f"Connected Document: {st.session_state.document_name}"
        )

        st.markdown("### Suggested Questions")

        suggestions = [
    "What is the attendance requirement for students?",
    "What are the library opening hours?",
    "What is the hostel gate closing time?"
     ]

        cols = st.columns(3)

        for i, suggestion in enumerate(suggestions):

            with cols[i]:

                if st.button(suggestion, key=f"question_{i}"):

                    st.session_state.messages.append({
                        "role": "user",
                        "content": suggestion
                    })

                    st.rerun()

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):
                st.write(message["content"])

        question = st.chat_input(
    "Type your question here...",
    key="document_question"
)

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):

                with st.spinner("Searching document..."):

                    model = load_model()

                    result, score = retrieve_answer(
                        question,
                        st.session_state.chunks,
                        st.session_state.embeddings,
                        model
                    )

                    if result is None:

                        answer = (
                            "I don't know. The document does not "
                            "provide enough relevant information."
                        )

                        st.warning(answer)

                    else:

                        answer = (
                            "Retrieved information:\n\n"
                            + result["text"]
                        )

                        st.markdown("### Answer")
                        st.write(result["text"])

                        st.info(
                            f"📌 Source: Page {result['page']}"
                        )

                        st.caption(
                            f"Similarity score: {score:.2f}"
                        )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })


# ================= DOCUMENT ANALYSIS PAGE =================

elif page == "📊 Document Analysis":

    st.markdown('<div class="main-heading">DOCUMENT ANALYSIS</div>',
                unsafe_allow_html=True)

    st.write("View information about your processed document.")

    if st.session_state.chunks is None:

        st.warning("No document available. Upload a PDF first.")

    else:

        st.markdown("## 📄 Document Overview")

        st.markdown(f"""
        <div class="card">
            <h3>📚 {st.session_state.document_name}</h3>
            <p>Document processing completed successfully.</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        col1.metric("Pages with Text", st.session_state.page_count)
        col2.metric("Total Chunks", len(st.session_state.chunks))
        col3.metric("Embedding Dimensions",
                    st.session_state.embeddings.shape[1])

        st.divider()

        st.markdown("## 📑 Extracted Content Preview")

        for index, chunk in enumerate(st.session_state.chunks[:5]):

            with st.expander(
                f"Chunk {index + 1} | Page {chunk['page']}"
            ):
                st.write(chunk["text"])

        st.caption("Showing the first five text chunks.")


# ================= ABOUT THE PROJECT PAGE =================

elif page == "ℹ️ About the Project":

    st.markdown('<div class="main-heading">ABOUT THE PROJECT</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h3>📚 DocuMind AI – Document Q&A Chatbot</h3>
        <p>
        DocuMind AI is a Python-based document question-answering
        application that uses Retrieval-Augmented Generation (RAG)
        concepts to retrieve relevant information from PDF files.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🎯 Project Objective")

    st.write(
        "The main objective is to help users find information "
        "from documents without manually searching every page."
    )

    st.markdown("## ⚙️ Technologies Used")

    technologies = [
        "Python",
        "Streamlit",
        "PyPDF",
        "Sentence Transformers",
        "Scikit-learn",
        "NumPy",
        "Semantic Search",
        "RAG Concepts"
    ]

    for tech in technologies:
        st.markdown(f"- {tech}")

    st.markdown("## 🔄 Project Workflow")

    st.markdown("""
    1. Upload a PDF document.
    2. Extract text from PDF pages.
    3. Divide text into smaller chunks.
    4. Generate semantic embeddings.
    5. Convert user questions into embeddings.
    6. Retrieve the most relevant text chunk.
    7. Display the retrieved information and source page.
    """)

    st.markdown("## 👩‍💻 Developer")

    st.markdown("""
    **Punithasri Sakthivel**

    B.Tech – Artificial Intelligence and Data Science
    """)

    st.markdown("## 🔗 Project Links")

    col1, col2 = st.columns(2)

    with col1:
        st.link_button("GitHub", GITHUB_URL, use_container_width=True)

    with col2:
        st.link_button("LinkedIn", LINKEDIN_URL, use_container_width=True)

    st.divider()

    st.caption(
        "DOCUMIND AI | Document Intelligence Project"
    )
