class AnswerGenerator:
    """
    Generates a final answer from retrieved chunks.
    This version is LLM-agnostic and uses a simple prompt template.
    """

    def __init__(self, llm_client=None):
        """
        llm_client can be:
        - OpenAI client
        - Gemini client
        - Local LLM wrapper
        - None (stub / fallback mode)
        """
        self.llm_client = llm_client

    def build_context(self, retrieved_chunks: list) -> str:
        """
        Combine retrieved chunks into a single context string.
        """
        context_blocks = []

        for idx, chunk in enumerate(retrieved_chunks, start=1):
            meta = chunk.get("metadata", {})
            section = meta.get("section", "Unknown Section")

            context_blocks.append(
                f"[Context {idx} | Section: {section}]\n{chunk['text']}"
            )

        return "\n\n".join(context_blocks)

    def generate_answer(self, query: str, retrieved_chunks: list) -> str:
        """
        Generate an answer using the provided context.
        """

        if not retrieved_chunks:
            return "No relevant information found in the documents."

        context = self.build_context(retrieved_chunks)

        # 🔹 Stub mode (no LLM connected yet)
        if self.llm_client is None:
            return (
                "Answer generation not connected to an LLM yet.\n\n"
                "Relevant context:\n\n"
                f"{context}"
            )

        # 🔹 LLM mode
        prompt = f"""
You are a helpful assistant answering questions based ONLY on the provided context.

Context:
{context}

Question:
{query}

Answer clearly and concisely.
"""

        response = self.llm_client.generate(prompt)
        return response
