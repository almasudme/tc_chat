import os
import openai
import re
from pypdf import PdfReader
from typing import List


class SimplePDFChatbot:
    def __init__(self, api_key: str):
        """Initialize the PDF chatbot with OpenAI API key"""
        self.client = openai.OpenAI(api_key=api_key)
        self.pdf_content = ""
        self.chunks = []

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        try:
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"

            # Clean up the text
            text = re.sub(r'\n+', '\n', text)  # Remove multiple newlines
            text = re.sub(r'\s+', ' ', text)  # Remove extra spaces

            self.pdf_content = text.strip()
            print(f"Extracted {len(self.pdf_content)} characters from PDF")
            return self.pdf_content

        except Exception as e:
            print(f"Error reading PDF: {e}")
            return ""

    def split_text_into_chunks(self, text: str, chunk_size: int = 1500, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        if not text:
            return []

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size

            # Try to break at sentence end
            if end < len(text):
                # Look for sentence endings near the chunk boundary
                sentence_end = max(
                    text.rfind('.', start, end),
                    text.rfind('!', start, end),
                    text.rfind('?', start, end)
                )
                if sentence_end > start:
                    end = sentence_end + 1

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start = end - overlap

        self.chunks = chunks
        print(f"Created {len(chunks)} text chunks")
        return chunks

    def find_relevant_chunks(self, question: str, max_chunks: int = 3) -> List[str]:
        """Find most relevant chunks based on keyword matching"""
        if not self.chunks:
            return []

        # Simple keyword-based relevance scoring
        question_words = set(question.lower().split())
        scored_chunks = []

        for i, chunk in enumerate(self.chunks):
            chunk_words = set(chunk.lower().split())
            # Calculate overlap score
            overlap = len(question_words.intersection(chunk_words))
            if overlap > 0:
                scored_chunks.append((overlap, i, chunk))

        # Sort by relevance score and return top chunks
        scored_chunks.sort(reverse=True, key=lambda x: x[0])
        return [chunk for _, _, chunk in scored_chunks[:max_chunks]]

    def ask_question(self, question: str, model: str = "gpt-3.5-turbo") -> str:
        """Ask a question about the PDF content"""
        if not self.pdf_content:
            return "No PDF content loaded. Please process a PDF file first."

        # Find relevant chunks
        relevant_chunks = self.find_relevant_chunks(question)

        if not relevant_chunks:
            # If no relevant chunks found, use first few chunks
            relevant_chunks = self.chunks[:2] if self.chunks else [self.pdf_content[:2000]]

        # Prepare context
        context = "\n\n".join(relevant_chunks)

        # Limit context size to avoid token limits
        if len(context) > 4000:
            context = context[:4000] + "..."

        # Create prompt
        prompt = f"""Based on the following content from a PDF document, please answer the question. 
If the answer cannot be found in the provided content, please say so clearly.

PDF Content:
{context}

Question: {question}

Answer:"""

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system",
                     "content": "You are a helpful assistant that answers questions based on provided PDF content. Be accurate and cite specific information when possible."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=800
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            return f"Error generating response: {e}"

    def process_pdf(self, pdf_path: str) -> bool:
        """Process PDF file and prepare it for questions"""
        print("Extracting text from PDF...")
        text = self.extract_text_from_pdf(pdf_path)

        if not text:
            return False

        print("Splitting text into chunks...")
        self.split_text_into_chunks(text)

        return True


def main():
    """Main chatbot interface"""
    print("=== Simple PDF Chatbot ===")
    print("This chatbot answers questions based on PDF content using OpenAI GPT models.")

    # Get API key
    api_key = os.environ.get("openai_api_key")
    #input("Enter your OpenAI API key: ").strip()

    if not api_key:
        print("API key is required!")
        return

    # Initialize chatbot
    try:
        chatbot = SimplePDFChatbot(api_key)
    except Exception as e:
        print(f"Error initializing chatbot: {e}")
        return

    # Get PDF file
    pdf_path = input("Enter the path to your PDF file: ").strip()

    if not os.path.exists(pdf_path):
        print("PDF file not found!")
        return

    # Process PDF
    print("\nProcessing PDF...")
    if not chatbot.process_pdf(pdf_path):
        print("Failed to process PDF!")
        return

    print("\nPDF processed successfully! Ask me anything about the document.")
    print("Type 'quit', 'exit', or 'bye' to end the conversation.\n")

    # Chat loop
    while True:
        question = input("You: ").strip()

        if question.lower() in ['quit', 'exit', 'bye', 'q']:
            print("Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        print("🤖 Thinking...")
        answer = chatbot.ask_question(question)
        print(f"Bot: {answer}\n")


if __name__ == "__main__":
    main()