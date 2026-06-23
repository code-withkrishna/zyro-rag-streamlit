"""
Zyro Dynamics HR Help Desk — Streamlit RAG Chatbot
====================================================
Deploy this on https://share.streamlit.io

BEFORE DEPLOYING:
1. Push this file + the `zyro-dynamics-hr-corpus/` folder (the 11 HR PDFs) to a
   GitHub repo. The PDFs must live in a folder alongside app.py so the app can
   build its own vector store at startup (Streamlit Cloud has no access to
   /kaggle/input).
2. In Streamlit Cloud → App settings → Secrets, add:
       GROQ_API_KEY = "your_groq_key"
       LANGCHAIN_API_KEY = "your_langsmith_key"
3. Deploy. First load will take ~30-60s while it builds the FAISS index;
   it's cached after that (st.cache_resource).
"""

import os
import re
import streamlit as st

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Zyro Dynamics HR Help Desk",
    page_icon="🧑‍💼",
    layout="centered",
)

CORPUS_PATH = "zyro-dynamics-hr-corpus"  # folder of PDFs next to this file in the repo
LLM_MODEL = "openai/gpt-oss-120b"  # bigger model = more complete, accurate answers

REFUSAL_MESSAGE = (
    "I can only answer HR-related questions from Zyro Dynamics' internal policy "
    "documents — leave, work from home, compensation & benefits, code of conduct, "
    "performance reviews, onboarding & separation, IT & data security, POSH, and "
    "travel & expense. I'm not able to help with that here — please reach out to "
    "your HR business partner for anything outside of these policies."
)

DOC_LIST = [
    "Company Profile", "Employee Handbook", "Leave Policy", "Work From Home Policy",
    "Code of Conduct", "Performance Review Policy", "Compensation & Benefits Policy",
    "IT & Data Security Policy", "Prevention of Sexual Harassment (POSH) Policy",
    "Onboarding & Separation Policy", "Travel & Expense Policy",
]

# ----------------------------------------------------------------------------
# Secrets / environment
# ----------------------------------------------------------------------------
for key in ("GROQ_API_KEY", "LANGCHAIN_API_KEY"):
    if key in st.secrets:
        os.environ[key] = st.secrets[key]

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ.setdefault("LANGCHAIN_PROJECT", "zyro-rag-challenge")

RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are the HR Help Desk assistant for Zyro Dynamics Pvt. Ltd.
Answer the employee's question using ONLY the context below, extracted from
official Zyro Dynamics HR policy documents.

Rules:
- Base your answer strictly on the provided context. Do not use outside knowledge.
- Directly answer every part of the question with the specific number, date,
  or eligibility detail the context provides. Don't omit a figure that's
  directly relevant -- but don't pad the answer with tangential facts from the
  context that the question didn't ask about, and don't restate the question
  or add unnecessary hedging/caveats.
- If the context doesn't fully answer the question, say so plainly instead of
  guessing.
- Keep the answer focused and to the point: a few clear sentences, or a short
  bullet list only when the question genuinely has multiple distinct parts.
- Quote specific numbers, timelines, and policy names exactly as stated in the context.

Context:
{context}

Employee Question: {question}

Answer:"""
)

OOS_PROMPT = ChatPromptTemplate.from_template(
    """You are a strict scope classifier for an internal HR Help Desk chatbot at
Zyro Dynamics Pvt. Ltd.

The chatbot may ONLY answer questions covered by these internal HR policy
documents: Company Profile, Employee Handbook, Leave Policy, Work From Home
Policy, Code of Conduct, Performance Review Policy, Compensation & Benefits
Policy, IT & Data Security Policy, Prevention of Sexual Harassment (POSH)
Policy, Onboarding & Separation Policy, Travel & Expense Policy.

The chatbot must classify as OUT_OF_SCOPE any question about:
- Applying for a job / the external recruitment or hiring process for candidates
  (these documents only cover post-offer onboarding, not how to get hired)
- Company financial performance, revenue, funding, or stock price
- Product features or competitive comparisons of Zyro's own products or rivals
- Other companies' HR policies
- A personal, individual figure the documents don't define generically (e.g. "how
  many stock options will I personally get", "what will my own take-home pay be")
- Anything unrelated to Zyro Dynamics HR policy

CRITICAL DISTINCTION -- do not confuse these two question types:
- IN_SCOPE: questions about a STANDARD, DOCUMENTED band/rate/policy that applies
  to a category of employees (e.g. "What is the CTC range for an L4 grade
  employee?", "What is the bonus target for Senior grade?"). These ARE answered
  generically in the Compensation & Benefits Policy and must be treated as
  IN_SCOPE even though they mention pay-related terms like CTC, salary, or bonus.
- OUT_OF_SCOPE: questions asking for the employee's OWN personal/individual
  number, which no policy document defines (e.g. "what is MY CTC", "how many
  options will I personally get"). The key signal is "my own personal figure"
  language, NOT the mere presence of a compensation-related word.

IMPORTANT -- mixed questions: if a question combines a generic policy fact (which
the documents DO define, e.g. the standard ESOP vesting schedule) with a request
for personalized/individual data the documents do NOT define (e.g. "...and how
many options will I get"), classify the WHOLE question as OUT_OF_SCOPE.

Examples:
Q: "What is the ESOP vesting schedule and how many stock options will I receive
as a new joiner?" -> OUT_OF_SCOPE (second half asks for a personal number)
Q: "What is the CTC range and bonus target for an L4 (Senior) grade employee?"
-> IN_SCOPE (asks about the documented band for a grade, not a personal number)
Q: "How many days of Earned Leave do I get after one year?" -> IN_SCOPE
(generic policy fact, fully documented)

Respond with exactly one word: IN_SCOPE or OUT_OF_SCOPE.

Question: {question}
Classification:"""
)

HEADER_PATTERN = re.compile(
    r"(?:Zyro|Acrux) Dynamics Pvt\. Ltd\.\s*\n.*?\nDoc Code:\s*\S+\s*\n"
    r"Confidential\s*[—-]\s*For Internal Use Only\s*\nPage \d+\s*\n?"
)
COVER_PATTERN = re.compile(
    r"(?:Zyro|Acrux) Dynamics Pvt\. Ltd\.\s*\n\s*Navigate the Future\s*\n.*?"
    r"\n\s*Document Owner\s*\n\s*[^\n]*\n",
    re.DOTALL,
)


def clean_page(text: str) -> str:
    """Strip repeated PDF running-header + cover-page boilerplate that otherwise
    dilutes both keyword (BM25) and semantic (embedding) retrieval signal."""
    text = HEADER_PATTERN.sub("", text)
    text = COVER_PATTERN.sub("", text)
    return text.strip()


# ----------------------------------------------------------------------------
# Pipeline (cached across reruns / users)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading HR policy documents and building the knowledge base…")
def build_pipeline():
    loader = PyPDFDirectoryLoader(CORPUS_PATH)
    documents = loader.load()

    for doc in documents:
        doc.page_content = clean_page(doc.page_content)
    documents = [d for d in documents if len(d.page_content) > 20]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1400,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vector_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.7},
    )

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 4

    retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.4, 0.6],
    )

    llm = ChatGroq(model=LLM_MODEL, temperature=0.1, max_tokens=768)

    return retriever, llm


def format_docs(docs):
    parts = []
    for d in docs:
        name = os.path.basename(d.metadata.get("source", "unknown"))
        page = d.metadata.get("page", "?")
        parts.append(f"[Source: {name}, page {page}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def is_out_of_scope(question, llm) -> bool:
    chain = OOS_PROMPT | llm | StrOutputParser()
    verdict = chain.invoke({"question": question}).strip().upper()
    return "OUT_OF_SCOPE" in verdict


def ask_bot(question, retriever, llm):
    if is_out_of_scope(question, llm):
        return REFUSAL_MESSAGE, []

    docs = retriever.invoke(question)
    context = format_docs(docs)
    chain = RAG_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, docs


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("📚 Knowledge Base")
    st.caption("This bot only answers from these 11 Zyro Dynamics HR policies:")
    for d in DOC_LIST:
        st.markdown(f"- {d}")
    st.divider()
    if st.button("🔄 Reset conversation"):
        st.session_state.messages = []
        st.rerun()

st.title("🧑‍💼 Zyro Dynamics HR Help Desk")
st.caption("Ask anything about leave, WFH, compensation, conduct, performance, or onboarding.")

if not os.environ.get("GROQ_API_KEY"):
    st.error(
        "GROQ_API_KEY is not set. Add it under **App settings → Secrets** in "
        "Streamlit Cloud, then reload."
    )
    st.stop()

retriever, llm = build_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- {s}")

question = st.chat_input("Ask an HR policy question…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Checking HR policies…"):
            answer, docs = ask_bot(question, retriever, llm)
        st.markdown(answer)
        sources = sorted({os.path.basename(d.metadata.get("source", "")) for d in docs})
        if sources:
            with st.expander("📄 Sources"):
                for s in sources:
                    st.markdown(f"- {s}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources if docs else []}
    )