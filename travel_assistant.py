import os
# from ollama import Client
import google.generativeai as genai
from mem0 import Memory
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

GEMINI_MODEL = "gemini-2.5-flash-lite"

# Configuration optimized to reduce mem0 JSON parsing issues
config = {
    "embedder": {
        "provider": "gemini",
        "config": {
            "model": "models/text-embedding-004",
        }
    },
    "vector_store": {
        "provider": "chroma",
        "config": {
            "collection_name": "travel_memories",
            "path": "./chroma_db"
        }
    },
    "llm": {
        "provider": "gemini",
        "config": {
            "model": GEMINI_MODEL,
            "temperature": 0,
        },
    },
    "version": "v1.1",
}

class PersonalTravelAssistant:
    def __init__(self):
        # Initialize Gemini client
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        self.client = genai.GenerativeModel(GEMINI_MODEL)
        try:
            self.memory = Memory.from_config(config)
            print("✅ Memory system initialized successfully")
        except Exception as e:
            print(f"⚠️  Warning: Memory system initialization failed - {e}")
            self.memory = None
        self.messages = [{"role": "system", "content": "You are a personal AI Assistant."}]

    def ask_question(self, question, user_id):
        try:
            # Fetch previous related memories
            previous_memories = self.search_memories(question, user_id=user_id)

            # Build the prompt
            system_message = "You are a personal travel AI assistant. Help users plan trips and provide travel recommendations based on their preferences and past interactions."

            if previous_memories:
                user_message = f"{question}\n\nContext from previous interactions: {', '.join(previous_memories)}"
            else:
                user_message = question

            # Generate response using Gemini API
            full_prompt = f"{system_message}\n\nUser: {user_message}"
            response = self.client.generate_content(full_prompt)

            # Extract answer from the response
            answer = response.text

            # Store memories using a simpler approach
            if self.memory is not None:
                try:
                    # Just store the essential conversation without complex metadata
                    simple_memory = [{"role": "user", "content": question}]
                    self.memory.add(question, user_id=user_id, metadata=None, infer=True)
                    print(f"✓ Memory stored successfully")
                except Exception as e:
                    # Suppress the "Error in new_retrieved_facts" messages specifically
                    if "new_retrieved_facts" not in str(e):
                        print(f"Warning: Could not store memory - {e}")
                    # Continue without memory storage
            
            return answer

        except Exception as e:
            print(f"Error generating response: {e}")
            return "I'm sorry, I encountered an error while processing your question. Please try again."

    def get_memories(self, user_id):
        if self.memory is None:
            return []
        try:
            memories = self.memory.get_all(user_id=user_id)
            return [m['memory'] for m in memories['results']]
        except Exception as e:
            print(f"Warning: Could not retrieve memories - {e}")
            return []

    def search_memories(self, query, user_id):
        if self.memory is None:
            return []
        try:
            memories = self.memory.search(query, user_id=user_id)
            return [m['memory'] for m in memories['results']]
        except Exception as e:
            # Suppress the "Error in new_retrieved_facts" messages specifically
            if "new_retrieved_facts" not in str(e):
                print(f"Warning: Could not search memories - {e}")
            return []

# Usage example
user_id = "traveler_123"
ai_assistant = PersonalTravelAssistant()

def main():
    while True:
        question = input("Question: ")
        if question.lower() in ['q', 'exit']:
            print("Exiting...")
            break

        answer = ai_assistant.ask_question(question, user_id=user_id)
        print(f"Answer: {answer}")
        memories = ai_assistant.get_memories(user_id=user_id)
        print("Memories:")
        for memory in memories:
            print(f"- {memory}")
        print("-----")

if __name__ == "__main__":
    main()