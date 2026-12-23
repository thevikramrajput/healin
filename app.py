from flask import Flask, render_template, jsonify, request, Response, stream_with_context
from dotenv import load_dotenv
from src.safety import safety_reply
import os
import traceback

load_dotenv()

app = Flask(__name__)

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "").strip()
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "").strip()
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "medical-chatbot").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash").strip()

_chain = None
_init_error = None


def missing_keys():
    missing = []
    if not PINECONE_API_KEY:
        missing.append("PINECONE_API_KEY")
    if not GOOGLE_API_KEY:
        missing.append("GOOGLE_API_KEY")
    return missing


def build_chain():
    """Build the RAG chain once, on first use. Raises RuntimeError with a readable
    message instead of taking the whole server down at import time."""
    global _chain, _init_error
    if _chain is not None:
        return _chain
    if _init_error:
        raise RuntimeError(_init_error)

    missing = missing_keys()
    if missing:
        _init_error = (
            "Healin is not configured yet: missing " + ", ".join(missing) +
            " on this Space. Add them under Settings > Variables and secrets, then restart."
        )
        raise RuntimeError(_init_error)

    try:
        os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
        os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

        from src.helper import get_google_embeddings
        from src.prompt import system_prompt
        from langchain_pinecone import PineconeVectorStore
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain.chains import create_retrieval_chain
        from langchain.chains.combine_documents import create_stuff_documents_chain
        from langchain_core.prompts import ChatPromptTemplate

        embeddings = get_google_embeddings()
        docsearch = PineconeVectorStore.from_existing_index(
            index_name=PINECONE_INDEX_NAME,
            embedding=embeddings,
        )
        retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})

        chat_model = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            temperature=0.3,
            google_api_key=GOOGLE_API_KEY,
            transport="rest",
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", "{input}"),
            ]
        )
        question_answer_chain = create_stuff_documents_chain(chat_model, prompt)
        _chain = create_retrieval_chain(retriever, question_answer_chain)
        return _chain
    except Exception as exc:
        _init_error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        raise RuntimeError(_init_error)


@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/health")
def health():
    missing = missing_keys()
    ready = _chain is not None
    return jsonify(
        {
            "status": "ok" if ready else ("unconfigured" if missing else "not_initialised"),
            "missing_keys": missing,
            "index": PINECONE_INDEX_NAME,
            "model": GEMINI_MODEL,
            "last_error": _init_error,
        }
    )


@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form.get("msg")
    if not msg:
        msg = request.args.get("msg") or ""
    msg = msg.strip()

    if not msg:
        return Response("Ask me a medical question.", mimetype="text/plain")

    # Treatment, dosing and urgent-symptom questions are redirected before they
    # ever reach the model: this demo must not answer them like a clinician.
    redirect = safety_reply(msg)
    if redirect:
        return Response(redirect, mimetype="text/plain")

    try:
        chain = build_chain()
    except RuntimeError as exc:
        return Response(str(exc), mimetype="text/plain", status=503)

    def generate():
        try:
            for chunk in chain.stream({"input": msg}):
                if "answer" in chunk:
                    yield chunk["answer"]
        except Exception as exc:
            traceback.print_exc()
            yield f"\n\n[Healin error: {type(exc).__name__}: {exc}]"

    return Response(stream_with_context(generate()), mimetype="text/plain")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    app.run(host="0.0.0.0", port=port, debug=False)
