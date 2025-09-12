# AI Travel Assistant

A personal travel assistant powered by Google Gemini and Mem0 for persistent memory.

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

```bash
python travel_assistant.py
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

- **LLM**: Google Gemini 1.5 Flash
- **Memory System**: Mem0 with Chroma DB for vector storage
- **Embeddings**: Hugging Face sentence-transformers/all-MiniLM-L6-v2
- **Storage**: Local file-based storage (no external database required)
