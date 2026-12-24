# 📚 DOCUMIND AI – AI Document Q&A Chatbot

### Smart Document Intelligence | Ask Questions. Discover Information.

## 📌 Project Overview

DocuMind AI is a Python-based document question-answering application developed using Streamlit. It allows users to upload PDF documents, process their content, and ask questions to retrieve relevant information.

The application uses semantic search and text embeddings to identify document sections related to user questions.

## 🎯 Project Objectives

- Simplify information retrieval from PDF documents.
- Reduce the time spent searching through lengthy documents.
- Provide relevant information based on uploaded documents.
- Display source page references for retrieved content.
- Create a simple and user-friendly document chat interface.

## ✨ Key Features

- **PDF Upload:** Upload PDF documents directly.
- **Text Extraction:** Extract readable text from PDF pages.
- **Text Chunking:** Divide document content into smaller sections.
- **Semantic Embeddings:** Convert text into numerical representations.
- **Smart Retrieval:** Find relevant content using cosine similarity.
- **AI Document Chat:** Ask questions about the uploaded document.
- **Source References:** Display the page number of retrieved information.
- **Document Analysis:** View document statistics and extracted content.

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| PyPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| Scikit-learn | Cosine similarity |
| NumPy | Numerical operations |

## 🔄 Project Workflow

1. Upload a PDF document.
2. Extract text from the document.
3. Divide the extracted text into smaller chunks.
4. Generate embeddings using Sentence Transformers.
5. Convert the user's question into an embedding.
6. Compare embeddings using cosine similarity.
7. Retrieve the most relevant text chunk.
8. Display the retrieved information with its source page.

## 📂 Project Structure

```text
DocuMind-AI/
│
├── app.py
├── requirements.txt
└── README.md
```

## 🚀 Installation and Execution

**Step 1: Clone the repository**

```bash
git clone https://github.com/YOUR-USERNAME/DocuMind-AI.git
```

**Step 2: Open the project folder**

```bash
cd DocuMind-AI
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Run the application**

```bash
streamlit run app.py
```

## 💡 How to Use

1. Launch the application.
2. Navigate to Document Upload.
3. Select a PDF document.
4. Click Process Document.
5. Open the AI Chat page.
6. Ask questions related to the uploaded document.
7. View the retrieved information and source page.

## 🧪 Example Questions

- What is the attendance requirement for students?
- What are the library opening hours?
- What is the hostel gate closing time?
- How many books can students borrow?
- What is the Wi-Fi network name?

## 🔮 Future Improvements

- Integration with a generative language model for natural-language answers.
- FAISS or Chroma vector database integration.
- Improved document retrieval accuracy.
- Support for multiple document formats.
- Chat history and improved document management.

## 👩‍💻 Developer

**Punithasri Sakthivel**

B.Tech – Artificial Intelligence and Data Science

## 🔗 Connect With Me

- GitHub: https://github.com/punithasakthivel-AI
- LinkedIn: https://www.linkedin.com/in/punithasri-sakthivel-025186384/

---

⭐ **DOCUMIND AI – Making Document Search Smarter and Simpler.**
