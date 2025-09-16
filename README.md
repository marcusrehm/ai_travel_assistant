# Travel Assistant AI

A personal travel assistant powered by Google Gemini and Mem0 for persistent memory.

## Versions Available

- **`travel_assistant.py`**: Original version with direct mem0 integration
- **`travel_assistant_langchain.py`**: **NEW** LangChain agent version with mem0 exposed as structured tools

## Getting Free API Keys

### Google Gemini API Key (FREE)
1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Click "Create API Key" to generate a new key
4. Copy the API key for use in your environment configuration

## Setup

### 1. Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Environment Configuration

1. Create a `.env` file in the project root:
   ```bash
   touch .env
   ```

2. Add your Gemini API key to the `.env` file:
   ```
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

   Replace `your_gemini_api_key_here` with the actual API key you got from Google AI Studio.

### 4. Run the Application

#### Original Version:
```bash
python travel_assistant.py
```

#### LangChain Version:
```bash
python travel_assistant_langchain.py
```

## Usage

1. Run the application with `python travel_assistant.py`
2. Start asking travel-related questions
3. The assistant will remember your preferences and previous conversations
4. Type 'q' or 'exit' to quit the application

### Example Questions
- "I'm planning a trip to Japan in spring. What should I pack? I have wife and kids."
- "What are the best budget-friendly destinations in Europe?"
- "Remember that I prefer vegetarian restaurants"
- "What did I ask about Japan earlier?"

## Technical Details

### Original Version
- **LLM**: Google Gemini 1.5 Flash
- **Memory System**: Mem0 with Chroma DB for vector storage
- **Embeddings**: Google text-embedding-004 model
- **Storage**: Local file-based storage (no external database required)

### LangChain Version
- **Framework**: LangChain ReAct Agent
- **LLM**: Custom Gemini LLM wrapper for LangChain
- **Tools**: Mem0 exposed as 4 structured tools:
  - `add_memory`: Store user information and preferences
  - `search_memory`: Find relevant past information
  - `get_all_memory`: Retrieve all stored memories for a user
  - `delete_memory`: Remove specific memories
- **Agent Type**: ReAct (Reasoning + Acting) pattern
- **Memory System**: Same mem0 + ChromaDB backend
- **Benefits**: Enhanced reasoning, better tool usage, extensible agent architecture

## Key Differences: Original vs LangChain Version

| Feature | Original | LangChain |
|---------|----------|-----------|
| Architecture | Direct API calls | Agent-based with tools |
| Memory Access | Direct method calls | Through structured tools |
| Reasoning | Simple context injection | ReAct reasoning pattern |
| Extensibility | Manual integration | Easy tool addition |
| Debugging | Basic print statements | Verbose agent execution |
| Error Handling | Try/catch blocks | Agent error handling |
| Tool Usage | Hardcoded logic | Dynamic tool selection |

The LangChain version provides better reasoning capabilities and makes it easier to extend with additional tools while maintaining the same underlying memory system.
