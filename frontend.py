import requests
import streamlit as st

API_URL = st.sidebar.text_input("Backend API URL", "http://localhost:8000")

st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDF documents")
st.caption("Upload PDFs, ask questions, and receive answers with file and page sources.")

with st.sidebar:
    st.header("1. Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Upload and index PDFs", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please select at least one PDF.")
        else:
            files_payload = [
                ("files", (file.name, file.getvalue(), "application/pdf"))
                for file in uploaded_files
            ]
            try:
                response = requests.post(
                    f"{API_URL}/upload", files=files_payload, timeout=300
                )
                response.raise_for_status()
                result = response.json()
                st.success(result["message"])
                st.write(f"Pages with text: **{result['pages_with_text']}**")
                st.write(f"New chunks: **{result['chunks_added']}**")
                st.write(f"Total indexed chunks: **{result['total_chunks']}**")
            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")

    st.divider()
    st.header("2. Chat history")
    if st.button("Refresh history", use_container_width=True):
        st.session_state["refresh_history"] = True

    try:
        history_response = requests.get(f"{API_URL}/history", timeout=15)
        history_response.raise_for_status()
        history = history_response.json().get("history", [])
        if history:
            for index, item in enumerate(reversed(history), start=1):
                with st.expander(f"Question {index}: {item['question'][:55]}"):
                    st.write(item["answer"])
        else:
            st.caption("No questions asked yet.")
    except requests.RequestException:
        st.caption("History is unavailable until the backend is running.")

st.header("Ask a question")
question = st.chat_input("Example: What caused Chiller 2 to run overnight?")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the PDFs and preparing an answer..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=180,
                )
                response.raise_for_status()
                result = response.json()
                answer = result["answer"]
                st.markdown(answer)

                sources = result.get("sources", [])
                if sources:
                    st.markdown("**Retrieved sources**")
                    for source in sources:
                        st.write(
                            f"- {source['file_name']} — page {source['page_number']}"
                        )
            except requests.HTTPError as exc:
                detail = "The backend returned an error."
                try:
                    detail = exc.response.json().get("detail", detail)
                except Exception:
                    pass
                answer = f"Error: {detail}"
                st.error(answer)
            except requests.RequestException as exc:
                answer = f"Could not connect to the backend: {exc}"
                st.error(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
