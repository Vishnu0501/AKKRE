from langchain.llms import Ollama

llm = Ollama(model="mistral:7b")

def generate_answer(query: str, context: str) -> str:
    prompt = f"""
    You are an AI assistant.
    Context: {context}
    Question: {query}
    Answer clearly and concisely:
    """
    return llm(prompt)
